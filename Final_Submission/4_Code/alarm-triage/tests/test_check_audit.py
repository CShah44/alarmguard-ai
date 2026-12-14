"""The audit checker (scripts/check_audit.py) catches a dropped, unsafe or leaky log."""

import importlib.util

from triage import config

_spec = importlib.util.spec_from_file_location("check_audit", config.PROJECT_ROOT / "scripts" / "check_audit.py")
check_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_audit)


def events(*stages, lean="true_leaning", **decision):
    details = {"safety_status": "evaluate", "priority": "P1", "alarm_type": "Bradycardia",
               "confidence": 1.0, "reason": "r"} | decision
    other = {"rules": {"lean": lean}}
    return [{"stage": s, "details": details if s == "decision" else other.get(s, {})} for s in stages]


def test_complete_evaluated_alarm_passes():
    assert check_audit.problems_for("x", events(*check_audit.EVALUATED)) == []


def test_alarm_that_was_never_decided_is_reported():
    assert check_audit.problems_for("x", events("received", "sqi")) != []


def test_locked_alarm_below_p1_is_reported():
    bad = events(*check_audit.LOCKED, safety_status="locked", priority="P3", alarm_type="Asystole")
    assert check_audit.problems_for("x", bad) != []


def test_protected_alarm_demoted_without_full_evidence_is_reported():
    bad = events(*check_audit.EVALUATED, lean="false_leaning", priority="P3", alarm_type="Asystole", confidence=0.05)
    assert check_audit.problems_for("x", bad) != []


def test_demotion_the_rules_did_not_make_is_reported_unless_an_allowed_ml_demotion():
    bad = events(*check_audit.EVALUATED, lean="true_leaning", priority="P2", confidence=0.3, alarm_type="Tachycardia")
    assert check_audit.problems_for("x", bad) != []
    ok = events(*check_audit.EVALUATED, lean="true_leaning", priority="P2", confidence=0.4,
                alarm_type="Ventricular_Tachycardia")
    assert check_audit.problems_for("x", ok) == []
    to_p3 = events(*check_audit.EVALUATED, lean="true_leaning", priority="P3", confidence=0.05,
                   alarm_type="Ventricular_Tachycardia")
    assert check_audit.problems_for("x", to_p3) != []


def test_protected_alarm_at_p3_is_reported_even_when_flagged():
    bad = events(*check_audit.EVALUATED, lean="false_leaning", priority="P3", alarm_type="Asystole",
                 safety_status="evaluate_flagged", confidence=0.05)
    assert any("at P3" in p for p in check_audit.problems_for("x", bad))


def test_proper_demotion_passes():
    ok = events(*check_audit.EVALUATED, lean="false_leaning", priority="P2", confidence=0.30)
    assert check_audit.problems_for("x", ok) == []
