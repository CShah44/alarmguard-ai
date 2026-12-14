"""Safety Floor: protected alarms are released for evaluation only on full artifact evidence."""

import numpy as np
import pytest

from builders import ecg_lead, noisy_ecg, pulse_channel, sqi_with
from triage import config, rules, safety_floor
from triage.schema import Alarm, RuleCheck, SafetyDecision, SafetyStatus


def floor(alarm_type, evidence) -> SafetyDecision:
    return safety_floor.check(Alarm("x", alarm_type, {"II": np.zeros(10)}), evidence)


REGULAR = sqi_with(ecg_lead("II"), pulse=pulse_channel(rate=75.0))
IRREGULAR = sqi_with(noisy_ecg("II"), pulse=pulse_channel(cv=0.4))


@pytest.mark.parametrize("alarm_type", sorted(set(config.ALARM_TYPES) - config.PROTECTED_ALARM_TYPES))
def test_unprotected_types_are_evaluated(alarm_type):
    d = floor(alarm_type, IRREGULAR)
    assert d.status is SafetyStatus.EVALUATE and d.evidence == ()


@pytest.mark.parametrize("alarm_type", sorted(config.PROTECTED_ALARM_TYPES))
def test_protected_with_full_artifact_evidence_is_flagged(alarm_type):
    d = floor(alarm_type, REGULAR)
    assert d.status is SafetyStatus.EVALUATE_FLAGGED
    assert d.evidence and all(c.passed for c in d.evidence)
    assert "strong evidence of an artifact" in d.reason


@pytest.mark.parametrize("alarm_type", sorted(config.PROTECTED_ALARM_TYPES))
def test_protected_without_evidence_is_locked_with_the_reason(alarm_type):
    d = floor(alarm_type, IRREGULAR)
    assert d.locked and "pulse is irregular" in d.reason


def test_one_failed_check_is_enough_to_lock():
    """V-Fib with a regular pulse but no clean, regular ECG lead: one of two checks fails."""
    d = floor("Ventricular_Flutter_Fib", sqi_with(ecg_lead("II", gap=2.6), pulse=pulse_channel(rate=75.0)))
    first_path = [c for c in d.evidence if c.name in ("regular_pulse", "clean_regular_lead")]
    assert d.locked and [c.passed for c in first_path] == [True, False]


def test_no_pulse_channel_and_no_steady_ecg_locks():
    assert floor("Asystole", sqi_with(noisy_ecg("II"))).locked


@pytest.mark.parametrize("evidence", [REGULAR, IRREGULAR, sqi_with(ecg_lead("II")), sqi_with(noisy_ecg("II"))])
@pytest.mark.parametrize("alarm_type", sorted(config.PROTECTED_ALARM_TYPES))
def test_flagged_exactly_when_the_rule_passes(alarm_type, evidence):
    flagged = floor(alarm_type, evidence).flagged
    assert flagged == rules.passes(rules.checks(alarm_type, evidence))


def test_error_in_the_check_locks_and_does_not_raise(monkeypatch):
    monkeypatch.setattr(rules, "checks", lambda *a: 1 / 0)
    d = floor("Asystole", REGULAR)
    assert d.locked and "ZeroDivisionError" in d.reason


# --- contract backstops ------------------------------------------------------------------
@pytest.mark.parametrize("evidence", [(), (RuleCheck("a", True, ""), RuleCheck("b", False, ""))])
def test_flagged_needs_full_evidence(evidence):
    with pytest.raises(ValueError):
        SafetyDecision(SafetyStatus.EVALUATE_FLAGGED, "r", evidence)


def test_safety_decision_needs_a_reason():
    with pytest.raises(ValueError):
        SafetyDecision(SafetyStatus.LOCKED, "")
