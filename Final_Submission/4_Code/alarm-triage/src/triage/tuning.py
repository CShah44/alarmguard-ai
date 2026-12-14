"""Tuning the Weighted Merge: one rule weight w per alarm type, from out-of-fold ML predictions.

    confidence = w * rule_confidence + (1 - w) * ml_probability      (merge.weighted)

Input: one row per training alarm with columns
    alarm_type, safety_status, rule_confidence (NaN if locked), p_real (out-of-fold), is_true_alarm
The decisions are simulated with the pipeline's own merge.weighted and combiner.priority_for, so
what is tuned here is exactly what the pipeline will do.

Two modes (config.ML_MAY_ADD_DEMOTIONS):
    add demotions   w anywhere in [0, 1]: the ML can also move alarms the rules kept
    veto only       w >= 0.5: a rule "keep" (1.0) always stays >= 0.5, so the ML can only keep
                    alarms the rules would demote (the safe mode)
For each type, w is the value with the best Challenge score among those that keep EVERY real alarm
at P1 (config.ML_MIN_SENSITIVITY); ties go to the lowest w (the most say for the ML, e.g. the
strongest veto that costs nothing). Never-demoted types keep w = 1 (no ML influence). A group
without real alarms also keeps w = 1: there is no evidence that demoting more is safe.

nested_estimate() gives the honest number: weights chosen on 4/5 of the alarms, scored on the rest.
"""

import numpy as np
import pandas as pd

from triage import config
from triage.combiner import priority_for
from triage.evaluation import challenge_score, count, evaluate, is_kept, sensitivity
from triage.merge import weighted
from triage.schema import SafetyStatus
from triage.training import stratified_folds

WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)
COLUMNS = ("alarm_type", "safety_status", "rule_confidence", "p_real", "is_true_alarm")


def priorities(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """The priority each alarm would get with these weights (locked alarms skip the ML: P1)."""
    def one(row) -> str:
        status = SafetyStatus(row.safety_status)
        if status is SafetyStatus.LOCKED:
            return config.FAIL_SAFE_PRIORITY
        w = weights[row.alarm_type]
        if row.rule_confidence < config.P1_MIN_CONFIDENCE or not getattr(row, "ml_may_demote", True):
            w = max(w, config.VETO_ONLY_MIN_WEIGHT)          # as merge.effective_weight
        conf = weighted(row.rule_confidence, row.p_real, w)
        return priority_for(conf, status).value
    return df.apply(one, axis=1)


def weight_grid(may_add_demotions: bool) -> np.ndarray:
    return WEIGHT_GRID if may_add_demotions else WEIGHT_GRID[WEIGHT_GRID >= config.VETO_ONLY_MIN_WEIGHT]


def best_weight(group: pd.DataFrame, may_add_demotions: bool = config.ML_MAY_ADD_DEMOTIONS) -> float:
    """The w for one alarm type (see module docstring)."""
    t = group.alarm_type.iloc[0]
    if t not in config.ML_DEMOTE_TYPES or not group.is_true_alarm.any():
        return config.RULE_WEIGHT[t] if t not in config.ML_DEMOTE_TYPES else config.VETO_ONLY_MIN_WEIGHT
    best_w, best_score = 1.0, -1.0
    for w in weight_grid(may_add_demotions):                 # ascending: ties keep the lowest w
        kept = priorities(group, {t: w}).map(is_kept)
        c = count(group.is_true_alarm, kept)
        if sensitivity(c) >= config.ML_MIN_SENSITIVITY and challenge_score(c) > best_score:
            best_w, best_score = float(w), challenge_score(c)
    return best_w


def tune(df: pd.DataFrame, may_add_demotions: bool = config.ML_MAY_ADD_DEMOTIONS) -> dict[str, float]:
    """One weight per alarm type."""
    _check(df)
    weights = dict(config.RULE_WEIGHT)
    for t, group in df.groupby("alarm_type"):
        weights[t] = best_weight(group, may_add_demotions)
    return weights


def nested_estimate(df: pd.DataFrame, may_add_demotions: bool = config.ML_MAY_ADD_DEMOTIONS,
                    n_splits: int = 5, n_repeats: int = 10,
                    seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Honest score: tune on the other folds, score the held-out fold; repeated.

    Returns (per-repeat scores: one row per repeat x alarm type incl. OVERALL,
             chosen weights: one row per outer fold).
    """
    _check(df)
    reports, chosen = [], []
    predicted = pd.Series(index=df.index, dtype=object)
    folds = stratified_folds(df.alarm_type, df.is_true_alarm, n_splits, n_repeats, seed)
    for i, (inner, outer) in enumerate(folds):
        weights = tune(df.iloc[inner], may_add_demotions)
        chosen.append(weights)
        predicted.iloc[outer] = priorities(df.iloc[outer], weights).values
        if (i + 1) % n_splits == 0:                          # one full pass over every alarm
            rep = evaluate(df.assign(priority=predicted)[["alarm_type", "is_true_alarm", "priority"]])
            reports.append(rep.assign(repeat=i // n_splits))
    return pd.concat(reports), pd.DataFrame(chosen)


def _check(df: pd.DataFrame) -> None:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"tuning table is missing columns: {missing}")
