"""The data contracts reject invalid values."""

import numpy as np
import pytest

from triage.loader import load_record
from triage.schema import Alarm, Decision, Lean, Priority, RuleVerdict, SafetyStatus


def test_priority_prints_as_plain_text():
    assert f"{Priority.P1}" == "P1"


def test_rejects_data_after_the_alarm_moment():
    r = load_record("a103l")
    with pytest.raises(ValueError, match="after the alarm moment"):
        Alarm("a103l", "Asystole", {c: r.signals[c].to_numpy() for c in r.channel_names})


@pytest.mark.parametrize("signals", [
    {"II": np.zeros(100), "PLETH": np.zeros(50)},   # unequal lengths
    {"II": np.array([])},                           # empty
    {"EEG": np.zeros(100)},                         # unknown channel
])
def test_rejects_malformed_signals(signals):
    with pytest.raises(ValueError):
        Alarm("x", "Asystole", signals)


def test_rejects_unknown_alarm_type():
    with pytest.raises(ValueError):
        Alarm("x", "Apnea", {"II": np.zeros(100)})


def test_signals_are_read_only(tachy_alarm):
    with pytest.raises(ValueError):
        next(iter(tachy_alarm.signals.values()))[0] = 999.0


def test_nan_is_allowed():
    Alarm("x", "Tachycardia", {"II": np.array([0.1, np.nan, 0.2])})


@pytest.mark.parametrize("lean,conf", [(Lean.TRUE_LEANING, 0.05), (Lean.FALSE_LEANING, 0.95)])
def test_verdict_lean_must_match_confidence(lean, conf):
    with pytest.raises(ValueError):
        RuleVerdict(lean, confidence=conf)


def test_rejects_out_of_range_confidence():
    with pytest.raises(ValueError):
        RuleVerdict(Lean.INSUFFICIENT, confidence=1.5)


@pytest.mark.parametrize("kwargs", [
    dict(priority=Priority.P2, safety_status=SafetyStatus.LOCKED),                      # locked below P1
    dict(priority=Priority.P3, fail_safe=True),                                          # fail-safe below P1
    dict(priority=Priority.P1, safety_status=SafetyStatus.LOCKED, confidence=0.3),          # locked score below P1
    dict(priority=Priority.P1, confidence=0.9),                                          # protected, plain evaluate
])
def test_decision_safety_rules(kwargs):
    with pytest.raises(ValueError):
        Decision("x", "Asystole", reason="r", **kwargs)


def test_evaluated_decision_needs_a_confidence():
    with pytest.raises(ValueError, match="confidence"):
        Decision("x", "Bradycardia", Priority.P3, reason="r")


def test_decision_needs_a_reason():
    with pytest.raises(ValueError):
        Decision("x", "Tachycardia", Priority.P2, reason="", confidence=0.3)


def test_valid_decisions_are_accepted():
    Decision("x", "Asystole", Priority.P1, reason="r", safety_status=SafetyStatus.LOCKED)
    Decision("x", "Asystole", Priority.P2, reason="r", confidence=0.01, safety_status=SafetyStatus.EVALUATE_FLAGGED)
    Decision("x", "Bradycardia", Priority.P3, reason="r", confidence=0.1)
