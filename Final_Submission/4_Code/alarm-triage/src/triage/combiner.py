"""Modules 6+7 - Active-Alarms State and Combiner: final P1/P2/P3 priority and plain-language reason.

STATUS: implemented (plan step 9). The only place a final priority is decided.

    LOCKED                  -> P1, with the Safety Floor's reason (score shown, never used)
    evaluated, triage score -> P1 if >= P1_MIN_CONFIDENCE (the rules keep it),
                               P2 if >= P2_MIN_CONFIDENCE (rules say false, the ML is not convinced),
                               P3 otherwise               (rules say false and the ML agrees)
    Flagged protected alarms use the same bands, but never go below PROTECTED_LOWEST_PRIORITY (P2).

Nothing is ever silenced: a demoted alarm stays in the list, lower down, with the reason.
The State ranks every active alarm in the unit for the nurse's view.
"""

from triage import config
from triage.schema import (
    Alarm, Decision, Lean, MergedScore, Priority, RuleVerdict, SafetyDecision, SafetyStatus,
)

TOP = Priority(config.FAIL_SAFE_PRIORITY)
_PRIORITY_ORDER = {Priority.P1: 0, Priority.P2: 1, Priority.P3: 2}


# ---------------------------------------------------------------------------
# 6 Active-Alarms State
# ---------------------------------------------------------------------------
class ActiveAlarmsState:
    """Every currently active alarm in the unit, keyed by alarm_id."""

    def __init__(self) -> None:
        self._decisions: dict[str, Decision] = {}

    def add(self, decision: Decision) -> None:
        self._decisions[decision.alarm_id] = decision

    def remove(self, alarm_id: str) -> None:
        """Called when an alarm is acknowledged or resolved."""
        self._decisions.pop(alarm_id, None)

    def __len__(self) -> int:
        return len(self._decisions)

    def ranked(self) -> list[Decision]:
        """Most urgent first: by priority; within it, protected (life-threatening) types first, then
        higher confidence that the alarm is real, then the oldest first."""
        return sorted(
            self._decisions.values(),
            key=lambda d: (
                _PRIORITY_ORDER[d.priority],
                d.alarm_type not in config.PROTECTED_ALARM_TYPES,
                -(d.confidence if d.confidence is not None else 1.0),
                d.decided_at,
            ),
        )


# ---------------------------------------------------------------------------
# 7 Combiner
# ---------------------------------------------------------------------------
def priority_for(confidence: float, status: SafetyStatus) -> Priority:
    """Map a triage score to a priority band (locked alarms are always top priority)."""
    if status is SafetyStatus.LOCKED:
        return TOP
    if confidence >= config.P1_MIN_CONFIDENCE:
        return Priority.P1
    if confidence >= config.P2_MIN_CONFIDENCE:
        return Priority.P2
    if status is SafetyStatus.EVALUATE_FLAGGED:          # only protected types are ever flagged
        return Priority(config.PROTECTED_LOWEST_PRIORITY)
    return Priority.P3


def decide(
    alarm: Alarm,
    safety: SafetyDecision,
    merged: MergedScore | None,
    rule: RuleVerdict | None,
    state: ActiveAlarmsState,
) -> Decision:
    """Produce the final priority and reason for one alarm, and record it in the state.

    For LOCKED alarms `rule` is None and `merged` is only a display score (or None).
    """
    if safety.locked:
        priority, reason = TOP, safety.reason
        confidence = merged.confidence if merged is not None else None
    else:
        if merged is None or rule is None:
            raise ValueError("an evaluated alarm needs a merged score and a rule verdict")
        confidence = merged.confidence
        priority = priority_for(confidence, safety.status)
        reason = _reason(priority, safety, rule, merged)
    decision = Decision(
        alarm_id=alarm.alarm_id,
        alarm_type=alarm.alarm_type,
        priority=priority,
        reason=reason,
        confidence=confidence,
        safety_status=safety.status,
        bed_id=alarm.bed_id,
    )
    state.add(decision)
    return decision


def _reason(priority: Priority, safety: SafetyDecision, rule: RuleVerdict, merged: MergedScore) -> str:
    """One plain-language sentence for the nurse: what we decided and the evidence."""
    score = f" (triage score {merged.confidence:.3f})" if merged.used_ml else ""
    if priority is TOP:
        if rule.lean is Lean.FALSE_LEANING:   # rules said false, but the ML strongly disagrees
            return f"Kept at top priority: the rules point to a false alarm, but the ML model rates it likely real{score}"
        why = "; ".join(c.detail for c in rule.failed_checks) or "no evidence of a false alarm"
        prefix = "Not enough evidence to judge" if rule.lean is Lean.INSUFFICIENT else "Kept at top priority"
        return f"{prefix}: {why}"
    if rule.lean is not Lean.FALSE_LEANING:   # the rules kept it; the ML ("medium" mode) moved it to P2
        return (f"Moved to {priority.value} ({priority.description.lower()}): the rules found no false alarm, "
                f"but the ML model rates it likely false, so it vibrates instead of ringing{score}")
    evidence = "; ".join(c.detail for c in rule.checks if c.passed)
    protected = " (protected type: passed every artifact check)" if safety.flagged else ""
    if safety.flagged and merged.confidence < config.P2_MIN_CONFIDENCE:
        verdict = "likely false alarm, but a protected type never goes below P2, so it still vibrates"
    elif not merged.used_ml:
        verdict = "likely false alarm"
    elif priority is Priority.P2:
        verdict = "likely false alarm, but the ML model is not convinced, so check soon"
    else:
        verdict = "likely false alarm; the rules and the ML model agree"
    return (f"Moved to {priority.value} ({priority.description.lower()}): {verdict}{protected}"
            f" - {evidence}{score}")
