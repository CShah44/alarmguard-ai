"""Compare the candidate ML models with repeated cross-validation, then train and save the final one.

    python scripts/build_features.py      # once (or after changing features.py)
    python scripts/train_ml.py            # report + results/ml/oof_train.csv + results/ml/model.joblib

The report is out-of-fold only (each alarm scored by models that never saw it), on the training split:
  AUC        how well P(real) ranks real above false alarms (0.5 = chance, 1 = perfect)
  Brier      mean squared error of the probability (lower = better; includes calibration)
  ML alone   score if the model decided on its own, demoting below P(real) = 1/6 (the cost-optimal
             cut when a miss costs 5x a false alarm) - for comparison only; the pipeline merges
             the model with the rules (scripts/tune_ml.py, next)
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from triage import config, training
from triage.evaluation import evaluate

COST_OPTIMAL_CUT = 1 / (1 + config.CHALLENGE_FN_WEIGHT)


def report(p: pd.Series, y: pd.Series, types: pd.Series) -> pd.DataFrame:
    rows = {}
    for t in [*config.ALARM_TYPES, "OVERALL"]:
        m = (types == t) if t != "OVERALL" else pd.Series(True, index=y.index)
        rows[t] = {"n": int(m.sum()), "real": int(y[m].sum()),
                   "AUC": roc_auc_score(y[m], p[m]) if y[m].nunique() == 2 else np.nan,
                   "Brier": brier_score_loss(y[m], p[m]), "mean_p": p[m].mean(), "real_share": y[m].mean()}
    alone = evaluate(pd.DataFrame({"alarm_type": types, "is_true_alarm": y,
                                   "priority": np.where(p < COST_OPTIMAL_CUT, "P3", "P1")}))
    out = pd.DataFrame(rows).T
    return out.join(alone[["challenge_score", "sensitivity", "false_alarm_reduction"]]
                    .add_prefix("alone_"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=10, help="cross-validation repeats")
    args = parser.parse_args()

    X, y, types = training.load_training_table()
    oof = {}
    for kind in training.MODEL_KINDS:
        started = time.perf_counter()
        oof[kind] = training.cross_val_proba(kind, X, y, types, n_repeats=args.repeats)
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
            print(f"\n=== {kind}  ({args.repeats} x 5-fold, {time.perf_counter() - started:.0f} s) ===")
            print(report(oof[kind], y, types).to_string())

    best = min(oof, key=lambda k: brier_score_loss(y, oof[k]))
    print(f"\nchosen: {best} (lowest overall Brier score)")
    out = config.ML_DIR / "oof_train.csv"
    pd.DataFrame({"alarm_type": types, **{f"p_real_{k}": v for k, v in oof.items()}}).to_csv(out)
    training.save(training.fit(best, X, y))
    print(f"saved out-of-fold predictions to {out}\nsaved final {best} model to {training.MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
