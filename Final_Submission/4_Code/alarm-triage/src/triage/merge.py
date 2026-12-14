"""Module 5 - Weighted Merge: combine rule and ML confidence using per-type weights.

STATUS: implemented (simple and fully specified by the design).

    confidence = w * rule_confidence + (1 - w) * ml_probability

w comes from config.RULE_WEIGHT for the alarm type (0.5: the rules decide the side of 0.5, the ML
the position on it). If ML is disabled or gave no probability, w = 1.0 and the result is the rule
confidence alone (rules-only mode). Locked alarms get a score too (locked()), for display and
ranking only: their priority is P1 whatever the score.
"""

from triage import config
from triage.schema import Alarm, MergedScore, MLScore, RuleVerdict


def weighted(rule_confidence: float, ml_probability: float, w: float) -> float:
    """The merge formula itself (also used by tuning.py, so tuning simulates exactly this)."""
    return w * rule_confidence + (1.0 - w) * ml_probability


def combine(alarm: Alarm, rule: RuleVerdict, ml: MLScore) -> MergedScore:
    """Merge the rule verdict and the ML score into one confidence."""
    if not config.USE_ML or ml.probability is None:
        return MergedScore(confidence=rule.confidence, rule_weight=1.0, used_ml=False)
    w = effective_weight(alarm.alarm_type, rule.confidence, rule.ml_may_demote)
    return MergedScore(confidence=weighted(rule.confidence, ml.probability, w), rule_weight=w, used_ml=True)


def effective_weight(alarm_type: str, rule_confidence: float = config.RULE_KEEP_CONFIDENCE,
                     ml_may_demote: bool = True) -> float:
    """The w actually used (also by tuning.py, so tuning simulates exactly this).

    config.RULE_WEIGHT applies to alarms the rules KEEP (below 0.5 there = "medium" mode: the ML may
    move a kept alarm to P2). Alarms the rules call false always use VETO_ONLY_MIN_WEIGHT, so their
    P2/P3 split stays "P3 only if the ML alone would also demote" (P(real) < config.ML_AGREES_FALSE_BELOW). A rule that found
    evidence the alarm is real raises w to that minimum too, so the ML cannot pull it below P1.
    """
    w = config.RULE_WEIGHT[alarm_type]
    if rule_confidence < config.P1_MIN_CONFIDENCE or not ml_may_demote:
        return max(w, config.VETO_ONLY_MIN_WEIGHT)
    return w


def locked(alarm: Alarm, ml: MLScore) -> MergedScore | None:
    """Display score of a locked alarm: treated as a rule "keep". None without an ML probability."""
    if not config.USE_ML or ml.probability is None:
        return None
    w = config.RULE_WEIGHT[alarm.alarm_type]
    return MergedScore(confidence=weighted(config.RULE_KEEP_CONFIDENCE, ml.probability, w),
                       rule_weight=w, used_ml=True)
