"""Combiner: triage score -> P1/P2/P3 bands, nurse-facing reasons, and the ranked view."""

import numpy as np
import pytest

from triage import config
from triage.combiner import ActiveAlarmsState, decide, priority_for
from triage.schema import (
    Alarm, Decision, Lean, MergedScore, Priority, RuleCheck, RuleVerdict, SafetyDecision, SafetyStatus,
)

P2_MIN = config.P2_MIN_CONFIDENCE
PULSE_OK = RuleCheck("regular_pulse", True, "regular pulse on PLETH at 75 bpm")
PULSE_BAD = RuleCheck("regular_pulse", False, "no regular pulse: pulse is irregular")


def alarm(alarm_type="Bradycardia", alarm_id="x"):
    return Alarm(alarm_id, alarm_type, {"II": np.zeros(10)})


def run(alarm_type, status, confidence, rule, ml=False, state=None):
    safety = SafetyDecision(status, "r", (PULSE_OK,) if status is SafetyStatus.EVALUATE_FLAGGED else ())
    merged = MergedScore(confidence, 1.0 if not ml else 0.5, ml)
    return decide(alarm(alarm_type), safety, merged, rule, ActiveAlarmsState() if state is None else state)


FALSE_VERDICT = RuleVerdict(Lean.FALSE_LEANING, config.RULE_DEMOTE_CONFIDENCE, (PULSE_OK,))
REAL_VERDICT = RuleVerdict(Lean.TRUE_LEANING, 1.0, (PULSE_BAD,))


# --- 9a priority mapping --------------------------------------------------------------
@pytest.mark.parametrize("confidence,expected", [
    (1.0, "P1"), (config.P1_MIN_CONFIDENCE, "P1"),
    (0.3, "P2"), (P2_MIN, "P2"),
    (P2_MIN - 0.001, "P3"), (0.0, "P3"),
])
@pytest.mark.parametrize("status", [SafetyStatus.EVALUATE])
def test_score_bands(confidence, expected, status):
    assert priority_for(confidence, status) == expected


def test_p3_cut_is_where_the_ml_alone_would_demote():
    """With w = 0.5 and a rule demotion, the P2/P3 line sits exactly at ML P(real) = ML_AGREES_FALSE_BELOW."""
    from triage.merge import weighted
    at_cut = weighted(config.RULE_DEMOTE_CONFIDENCE, config.ML_AGREES_FALSE_BELOW, 0.5)
    assert at_cut == pytest.approx(P2_MIN)


@pytest.mark.parametrize("confidence", [0.0, 0.01, P2_MIN - 0.001, P2_MIN, 0.3])
def test_protected_types_never_go_below_p2(confidence):
    """A flagged (protected) alarm: same bands, but the lowest it can reach is P2."""
    p = priority_for(confidence, SafetyStatus.EVALUATE_FLAGGED)
    assert p is Priority.P2 and config.PROTECTED_LOWEST_PRIORITY == "P2"


def test_decision_contract_refuses_a_protected_alarm_at_p3():
    with pytest.raises(ValueError, match="never be P3"):
        Decision("x", "Asystole", Priority.P3, reason="r", confidence=0.0,
                 safety_status=SafetyStatus.EVALUATE_FLAGGED)


@pytest.mark.parametrize("confidence", [0.0, 0.3, 1.0])
def test_locked_is_always_top(confidence):
    assert priority_for(confidence, SafetyStatus.LOCKED) is Priority.P1


@pytest.mark.parametrize("status", [SafetyStatus.EVALUATE, SafetyStatus.EVALUATE_FLAGGED])
def test_mapping_never_breaks_the_decision_contract(status):
    """Every priority the mapping can give is one the Decision contract accepts."""
    alarm_type = "Asystole" if status is SafetyStatus.EVALUATE_FLAGGED else "Bradycardia"
    for c in np.linspace(0, 1, 201):
        Decision("x", alarm_type, priority_for(c, status), reason="r", confidence=c, safety_status=status)


# --- decide() and the reason ---------------------------------------------------------------
def test_locked_alarm_keeps_the_safety_reason():
    safety = SafetyDecision(SafetyStatus.LOCKED, "Asystole is a protected alarm type and stays at top priority")
    d = decide(alarm("Asystole"), safety, None, None, ActiveAlarmsState())
    assert d.priority is Priority.P1 and d.confidence is None and d.reason == safety.reason


def test_locked_alarm_shows_its_score_but_stays_p1():
    safety = SafetyDecision(SafetyStatus.LOCKED, "locked")
    d = decide(alarm("Asystole"), safety, MergedScore(0.6, 0.5, True), None, ActiveAlarmsState())
    assert d.priority is Priority.P1 and d.confidence == 0.6


def test_locked_score_below_p1_band_is_rejected():
    with pytest.raises(ValueError, match="locked"):
        Decision("x", "Asystole", Priority.P1, reason="r", confidence=0.3, safety_status=SafetyStatus.LOCKED)


def test_evaluated_alarm_without_scores_is_an_error():
    with pytest.raises(ValueError):
        decide(alarm(), SafetyDecision(SafetyStatus.EVALUATE, "r"), None, None, ActiveAlarmsState())


def test_demoted_reason_names_the_evidence():
    d = run("Bradycardia", SafetyStatus.EVALUATE, 0.02, FALSE_VERDICT)
    assert d.priority is Priority.P3
    assert d.reason.startswith("Moved to P3 (routine") and "regular pulse on PLETH at 75 bpm" in d.reason


def test_flagged_demotion_says_it_passed_every_artifact_check():
    d = run("Asystole", SafetyStatus.EVALUATE_FLAGGED, 0.02, FALSE_VERDICT)
    assert d.priority is Priority.P2 and "passed every artifact check" in d.reason
    assert "never goes below P2" in d.reason


def test_p2_reason_says_the_ml_is_not_convinced():
    d = run("Asystole", SafetyStatus.EVALUATE_FLAGGED, 0.30, FALSE_VERDICT, ml=True)
    assert d.priority is Priority.P2 and "not convinced" in d.reason and "triage score 0.300" in d.reason


def test_p3_reason_says_rules_and_ml_agree():
    d = run("Ventricular_Tachycardia", SafetyStatus.EVALUATE, 0.07, FALSE_VERDICT, ml=True)
    assert d.priority is Priority.P3 and "agree" in d.reason


def test_kept_reason_names_what_failed():
    d = run("Bradycardia", SafetyStatus.EVALUATE, 1.0, REAL_VERDICT)
    assert d.priority is Priority.P1 and d.reason == "Kept at top priority: no regular pulse: pulse is irregular"


def test_insufficient_evidence_is_said_plainly():
    rule = RuleVerdict(Lean.INSUFFICIENT, 1.0, (RuleCheck("regular_pulse", False, "no usable pulse channel"),))
    d = run("Bradycardia", SafetyStatus.EVALUATE, 1.0, rule)
    assert d.reason.startswith("Not enough evidence to judge")


def test_ml_veto_is_explained():
    d = run("Asystole", SafetyStatus.EVALUATE_FLAGGED, 0.505, FALSE_VERDICT, ml=True)
    assert d.priority is Priority.P1 and "ML model rates it likely real" in d.reason


def test_decision_is_recorded_in_the_state():
    state = ActiveAlarmsState()
    run("Bradycardia", SafetyStatus.EVALUATE, 1.0, REAL_VERDICT, state=state)
    assert len(state) == 1


# --- 9c ranking ---------------------------------------------------------------------------------
def make(alarm_id, alarm_type, priority, confidence, at, status=SafetyStatus.EVALUATE):
    if alarm_type in config.PROTECTED_ALARM_TYPES and status is SafetyStatus.EVALUATE:
        status = SafetyStatus.LOCKED
    if status is SafetyStatus.LOCKED:
        confidence = None
    return Decision(alarm_id, alarm_type, Priority(priority), reason="r", confidence=confidence,
                    safety_status=status, decided_at=at)


def test_ranking_order():
    state = ActiveAlarmsState()
    for d in [
        make("p3", "Bradycardia", "P3", 0.02, "t1"),
        make("p2", "Bradycardia", "P2", 0.3, "t1"),
        make("vt_old", "Ventricular_Tachycardia", "P1", 1.0, "t1"),
        make("vt_new", "Ventricular_Tachycardia", "P1", 1.0, "t2"),
        make("brady_lower", "Bradycardia", "P1", 0.7, "t0"),
        make("asystole", "Asystole", "P1", None, "t3"),
    ]:
        state.add(d)
    assert [d.alarm_id for d in state.ranked()] == ["asystole", "vt_old", "vt_new", "brady_lower", "p2", "p3"]


def test_same_alarm_is_replaced_and_can_be_removed():
    state = ActiveAlarmsState()
    state.add(make("a", "Bradycardia", "P1", 1.0, "t1"))
    state.add(make("a", "Bradycardia", "P3", 0.02, "t2"))
    assert len(state) == 1 and state.ranked()[0].priority is Priority.P3
    state.remove("a")
    state.remove("not-there")              # removing twice is harmless
    assert len(state) == 0



def test_ml_demotion_of_a_kept_alarm_is_explained():
    d = run("Ventricular_Tachycardia", SafetyStatus.EVALUATE, 0.42, REAL_VERDICT, ml=True)
    assert d.priority is Priority.P2 and "rules found no false alarm, but the ML model rates it likely false" in d.reason
