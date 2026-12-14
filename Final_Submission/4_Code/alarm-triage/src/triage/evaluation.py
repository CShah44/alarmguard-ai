"""Scoring: how well the system's priorities match the true/false labels.

An alarm counts as KEPT if it ends at P1 and DEMOTED if it ends at P2 or P3 (config.DEMOTED_PRIORITIES).

    TP = real alarm, kept         FN = real alarm, demoted     <- dangerous miss
    FP = false alarm, kept        TN = false alarm, demoted    <- noise removed

Metrics, computed per alarm type and overall:
    challenge_score        (TP + TN) / (TP + TN + FP + 5*FN)   official PhysioNet 2015 metric
    sensitivity            TP / (TP + FN)    share of real alarms kept at P1      (safety)
    false_alarm_reduction  TN / (TN + FP)    share of false alarms demoted        (benefit)

Each type is also checked against its minimum sensitivity target (config.MIN_SENSITIVITY).
"""

from dataclasses import dataclass

import pandas as pd

from triage import config

REQUIRED_COLUMNS = ("alarm_type", "is_true_alarm", "priority")
OVERALL = "OVERALL"


@dataclass(frozen=True)
class Counts:
    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def n(self) -> int:
        return self.tp + self.tn + self.fp + self.fn


def is_kept(priority: str) -> bool:
    """True if the alarm stays at top priority (not demoted)."""
    p = str(priority)
    if p not in config.PRIORITY_LEVELS:
        raise ValueError(f"unknown priority {p!r}")
    return p not in config.DEMOTED_PRIORITIES


def count(is_true: pd.Series, kept: pd.Series) -> Counts:
    is_true, kept = is_true.astype(bool), kept.astype(bool)
    return Counts(
        tp=int((is_true & kept).sum()),
        tn=int((~is_true & ~kept).sum()),
        fp=int((~is_true & kept).sum()),
        fn=int((is_true & ~kept).sum()),
    )


def challenge_score(c: Counts) -> float:
    denominator = c.tp + c.tn + c.fp + config.CHALLENGE_FN_WEIGHT * c.fn
    return (c.tp + c.tn) / denominator if denominator else float("nan")


def sensitivity(c: Counts) -> float:
    """NaN when the group has no real alarms."""
    return c.tp / (c.tp + c.fn) if (c.tp + c.fn) else float("nan")


def false_alarm_reduction(c: Counts) -> float:
    """NaN when the group has no false alarms."""
    return c.tn / (c.tn + c.fp) if (c.tn + c.fp) else float("nan")


def _row(c: Counts, target: float | None) -> dict:
    sens = sensitivity(c)
    meets = None if target is None or pd.isna(sens) else bool(sens >= target)
    return {
        "n": c.n, "TP": c.tp, "TN": c.tn, "FP": c.fp, "FN": c.fn,
        "challenge_score": challenge_score(c),
        "sensitivity": sens,
        "false_alarm_reduction": false_alarm_reduction(c),
        "min_sensitivity": target,
        "meets_target": meets,
    }


def evaluate(predictions: pd.DataFrame) -> pd.DataFrame:
    """Score predictions. Needs columns alarm_type, is_true_alarm, priority (P1/P2/P3).

    Returns one row per alarm type plus an OVERALL row.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in predictions.columns]
    if missing:
        raise ValueError(f"predictions are missing columns: {missing}")
    df = predictions.copy()
    df["kept"] = df["priority"].map(is_kept)

    rows = {}
    for alarm_type in config.ALARM_TYPES:
        group = df[df["alarm_type"] == alarm_type]
        if len(group):
            rows[alarm_type] = _row(count(group["is_true_alarm"], group["kept"]),
                                    config.MIN_SENSITIVITY[alarm_type])
    rows[OVERALL] = _row(count(df["is_true_alarm"], df["kept"]), target=None)
    return pd.DataFrame.from_dict(rows, orient="index")


def all_targets_met(report: pd.DataFrame) -> bool:
    """True if every alarm type reaches its minimum sensitivity."""
    per_type = report.drop(index=OVERALL, errors="ignore")["meets_target"]
    return bool(per_type.dropna().all())
