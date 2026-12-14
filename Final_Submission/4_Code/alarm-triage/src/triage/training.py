"""Training the ML Scorer: the data, the candidate models, honest cross-validation, saving.

    X, y, types = load_training_table()
    oof = cross_val_proba("trees", X, y, types)   # every alarm scored by models that never saw it
    model = fit("trees", X, y); save(model)

Two candidates (docs/08_ml_design.md):
    trees   gradient-boosted trees, shallow and regularised; handles missing values itself
    logreg  logistic regression on median-filled, scaled features (+ "was missing" flags); baseline
Both are wrapped in probability calibration (Platt/sigmoid: few parameters, safe on small data),
because the merged probability is read against fixed band boundaries (config: P1 0.5, P2 0.14).

Labels come from results/split.csv (training split only), never from the feature table.
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from triage import config
from triage.datasplit import load_split
from triage.features import FEATURE_NAMES

MODEL_KINDS = ("trees", "logreg")
MODEL_PATH = config.ML_DIR / "model.joblib"


def load_training_table() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features (X), labels (y: True = real alarm) and alarm types of the training split."""
    X = pd.read_csv(config.ML_DIR / "features_train.csv").set_index("name")
    if list(X.columns) != list(FEATURE_NAMES):
        raise ValueError("feature table is out of date: run scripts/build_features.py")
    split = load_split().set_index("name")
    if not (split.loc[X.index, "split"] == "train").all():
        raise ValueError("the feature table must contain training records only")
    return X, split.loc[X.index, "is_true_alarm"].astype(bool), split.loc[X.index, "alarm_type"]


def make_model(kind: str, seed: int = config.RANDOM_SEED):
    """A fresh, unfitted, calibrated model of the given kind."""
    if kind == "trees":
        base = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=15,
            l2_regularization=1.0, random_state=seed)
    elif kind == "logreg":
        base = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=0.3, max_iter=2000))
    else:
        raise ValueError(f"model kind must be one of {MODEL_KINDS}, got {kind!r}")
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def stratified_folds(types: pd.Series, y: pd.Series, n_splits: int = 5, n_repeats: int = 10,
                     seed: int = config.RANDOM_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Repeated k-fold splits that keep the alarm type x label mix in every fold."""
    strata = types.astype(str) + "|" + y.astype(str)
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    with warnings.catch_warnings():
        # Expected: only 4 real V-Fib alarms, so one of the 5 folds gets none of them.
        warnings.filterwarnings("ignore", message="The least populated class")
        return list(folds.split(np.zeros(len(strata)), strata))


def cross_val_proba(kind: str, X: pd.DataFrame, y: pd.Series, types: pd.Series,
                    n_splits: int = 5, n_repeats: int = 10, seed: int = config.RANDOM_SEED) -> pd.Series:
    """Out-of-fold P(real) per alarm, averaged over repeats. Folds keep the type x label mix."""
    total, count = np.zeros(len(X)), np.zeros(len(X))
    for i, (train_idx, test_idx) in enumerate(stratified_folds(types, y, n_splits, n_repeats, seed)):
        model = make_model(kind, seed + i).fit(X.iloc[train_idx], y.iloc[train_idx])
        total[test_idx] += model.predict_proba(X.iloc[test_idx])[:, 1]
        count[test_idx] += 1
    return pd.Series(total / count, index=X.index, name=f"p_real_{kind}")


def fit(kind: str, X: pd.DataFrame, y: pd.Series):
    """The final model, trained on the whole training split."""
    return make_model(kind).fit(X, y)


def save(model, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(FEATURE_NAMES)}, path)


def load(path: Path = MODEL_PATH):
    """The saved model; refuses one trained on a different feature list."""
    bundle = joblib.load(path)
    if bundle["features"] != list(FEATURE_NAMES):
        raise ValueError("saved model was trained on different features: retrain with scripts/train_ml.py")
    return bundle["model"]
