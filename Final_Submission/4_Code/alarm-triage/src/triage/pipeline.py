"""Runs one alarm through modules 1-7 in order; any error resolves to top priority (fail-safe).

STATUS: implemented (wiring). The modules it calls may still be stubs.

    Alarm -> 1 sqi.assess -> 2 safety_floor.check
          -> LOCKED:   4 ml.score (display score only) -> 7 combiner.decide (top priority, rules skipped)
          -> otherwise 3 rules.evaluate + 4 ml.score -> 5 merge.combine -> 7 combiner.decide
    Every stage is written to the Audit Log (8), between a "received" event (what arrived) and a
    "decision" event (what the nurse sees, with the processing time). Each received alarm ends in
    exactly one decision or error event, so the log shows that no alarm was dropped.
    The true/false label is never logged.

triage() never raises. If anything fails, the alarm gets a fail-safe P1 decision and the error is
logged, so a bug can delay a ranking but can never demote an alarm.
"""

import time
from dataclasses import asdict

from triage import combiner, merge, ml, rules, safety_floor, sqi
from triage import config
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState
from triage.schema import Alarm, Decision, Priority


def triage(alarm: Alarm, state: ActiveAlarmsState, audit: AuditLog) -> Decision:
    """Decide the priority of one alarm. Never raises."""
    started = time.perf_counter()
    try:
        audit.log(alarm.alarm_id, "received", _received(alarm))

        sqi_result = sqi.assess(alarm)
        audit.log(alarm.alarm_id, "sqi", asdict(sqi_result))

        safety = safety_floor.check(alarm, sqi_result)
        audit.log(alarm.alarm_id, "safety_floor", asdict(safety))

        if safety.locked:   # rules skipped; the ML only gives a display score (priority stays P1)
            ml_score = ml.score(alarm, sqi_result)
            audit.log(alarm.alarm_id, "ml", asdict(ml_score))
            decision = combiner.decide(alarm, safety, merged=merge.locked(alarm, ml_score), rule=None, state=state)
        else:
            rule = rules.evaluate(alarm, sqi_result)
            audit.log(alarm.alarm_id, "rules", asdict(rule))
            ml_score = ml.score(alarm, sqi_result)
            audit.log(alarm.alarm_id, "ml", asdict(ml_score))
            merged = merge.combine(alarm, rule, ml_score)
            audit.log(alarm.alarm_id, "merge", asdict(merged))
            decision = combiner.decide(alarm, safety, merged=merged, rule=rule, state=state)

        audit.log(alarm.alarm_id, "decision", asdict(decision) | {"elapsed_ms": _elapsed_ms(started)})
        return decision

    except Exception as exc:  # fail-safe: any error -> top priority
        decision = Decision(
            alarm_id=alarm.alarm_id,
            alarm_type=alarm.alarm_type,
            priority=Priority(config.FAIL_SAFE_PRIORITY),
            reason="Kept at top priority: the triage system hit an error on this alarm",
            fail_safe=True,
            bed_id=alarm.bed_id,
        )
        try:
            state.add(decision)
            audit.log(alarm.alarm_id, "error",
                      {"error": repr(exc), "decision": asdict(decision), "elapsed_ms": _elapsed_ms(started)})
        except Exception:
            pass  # even if recording fails, the safe decision is still returned
        return decision


def _received(alarm: Alarm) -> dict:
    """What arrived from Layer 2 (never the label)."""
    return {
        "alarm_type": alarm.alarm_type,
        "bed_id": alarm.bed_id,
        "fired_at": alarm.fired_at,
        "channels": alarm.channels,
        "seconds_of_signal": len(next(iter(alarm.signals.values()))) / alarm.fs,
    }


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
