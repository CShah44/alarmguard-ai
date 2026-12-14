"""Module 2 - Safety Floor: decide whether an alarm may be evaluated or is locked at top priority.

STATUS: implemented (plan step 8).

    not protected                                   -> EVALUATE
    protected (Asystole, V-Fib/Flutter):
        strong artifact evidence                    -> EVALUATE_FLAGGED (evaluated like any alarm, but
                                                       never below P2: config.PROTECTED_LOWEST_PRIORITY)
        anything less, or any error                 -> LOCKED (top priority, evaluation skipped)

"Strong artifact evidence" = every check of that type's own rule passes (rules.checks; the
evidence is in docs/07_rule_design.md). There is no softer path: one failed check locks the alarm.
"""

from triage import rules
from triage.schema import Alarm, SafetyDecision, SafetyStatus, SQIResult


def check(alarm: Alarm, sqi: SQIResult) -> SafetyDecision:
    """Apply the Safety Floor to one alarm. Never raises: any error locks the alarm."""
    if not alarm.is_protected:
        return SafetyDecision(SafetyStatus.EVALUATE, "not a protected alarm type")
    try:
        evidence = rules.checks(alarm.alarm_type, sqi)
    except Exception as exc:  # fail closed: a protected alarm we cannot check stays locked
        return SafetyDecision(
            SafetyStatus.LOCKED,
            f"{_protected(alarm)}; the artifact check failed ({type(exc).__name__}), so it stays at top priority",
        )
    if rules.passes(evidence):
        return SafetyDecision(
            SafetyStatus.EVALUATE_FLAGGED,
            f"{_protected(alarm)}, but there is strong evidence of an artifact: "
            + "; ".join(c.detail for c in evidence),
            evidence,
        )
    missing = "; ".join(c.detail for c in evidence if not c.passed)
    return SafetyDecision(
        SafetyStatus.LOCKED,
        f"{_protected(alarm)} and stays at top priority: {missing}",
        evidence,
    )


def _protected(alarm: Alarm) -> str:
    return f"{alarm.alarm_type.replace('_', ' ')} is a protected alarm type"
