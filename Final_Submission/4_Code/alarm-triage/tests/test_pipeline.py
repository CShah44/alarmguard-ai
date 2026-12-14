"""The pipeline runs end to end and fails safe."""

import json

import pytest

from triage import combiner, config, pipeline, sqi
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState
from triage.loader import list_all_records, load_alarm
from triage.schema import Decision, Priority, SafetyStatus


def test_normal_path_runs_every_stage(tachy_alarm, state, audit):
    d = pipeline.triage(tachy_alarm, state, audit)
    assert d.safety_status is SafetyStatus.EVALUATE
    assert [e.stage for e in audit.events] == ["received", "sqi", "safety_floor", "rules", "ml", "merge", "decision"]
    assert len(state) == 1


def test_protected_alarm_without_artifact_evidence_is_locked_at_p1(real_asystole_alarm, state, audit):
    d = pipeline.triage(real_asystole_alarm, state, audit)
    assert d.safety_status is SafetyStatus.LOCKED
    assert d.priority is Priority.P1
    assert [e.stage for e in audit.events] == ["received", "sqi", "safety_floor", "ml", "decision"]


def test_protected_alarm_with_artifact_evidence_is_flagged_and_evaluated(asystole_alarm, state, audit):
    d = pipeline.triage(asystole_alarm, state, audit)
    assert d.safety_status is SafetyStatus.EVALUATE_FLAGGED
    assert [e.stage for e in audit.events] == ["received", "sqi", "safety_floor", "rules", "ml", "merge", "decision"]


def test_module_crash_gives_fail_safe_p1(tachy_alarm, state, audit, monkeypatch):
    monkeypatch.setattr(sqi, "assess", lambda alarm: 1 / 0)
    d = pipeline.triage(tachy_alarm, state, audit)
    assert d.priority is Priority.P1 and d.fail_safe
    assert audit.events[-1].stage == "error"


def test_attempt_to_demote_locked_alarm_falls_back_to_p1(asystole_alarm, state, audit, monkeypatch):
    bad = lambda *a, **k: Decision("x", "Asystole", Priority.P3, reason="r", safety_status=SafetyStatus.LOCKED)
    monkeypatch.setattr(combiner, "decide", bad)
    d = pipeline.triage(asystole_alarm, state, audit)
    assert d.priority is Priority.P1 and d.fail_safe


def test_never_raises_even_if_audit_log_fails(tachy_alarm, state, monkeypatch):
    broken = AuditLog(None)
    monkeypatch.setattr(broken, "log", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(sqi, "assess", lambda alarm: 1 / 0)
    d = pipeline.triage(tachy_alarm, state, broken)
    assert d.priority is Priority.P1 and d.fail_safe


def test_audit_file_is_valid_json_lines(tachy_alarm, real_asystole_alarm, tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    pipeline.triage(tachy_alarm, ActiveAlarmsState(), log)
    pipeline.triage(real_asystole_alarm, ActiveAlarmsState(), log)
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    assert len(lines) == 12 and all(json.loads(line) for line in lines)


def test_audit_never_contains_the_label(tachy_alarm, asystole_alarm, audit, state):
    for alarm in (tachy_alarm, asystole_alarm):
        pipeline.triage(alarm, state, audit)
    assert "is_true_alarm" not in json.dumps([e.details for e in audit.events], default=str)


def test_every_received_alarm_ends_in_one_decision(tachy_alarm, asystole_alarm, audit, state, monkeypatch):
    pipeline.triage(tachy_alarm, state, audit)
    monkeypatch.setattr(sqi, "assess", lambda alarm: 1 / 0)
    pipeline.triage(asystole_alarm, state, audit)                      # error path
    for alarm_id in ("t106s", "a103l"):
        stages = [e.stage for e in audit.events if e.alarm_id == alarm_id]
        assert stages[0] == "received" and stages[-1] in ("decision", "error")
        assert sum(st in ("decision", "error") for st in stages) == 1
    assert all("elapsed_ms" in e.details for e in audit.events if e.stage in ("decision", "error"))


@pytest.mark.slow
def test_safety_contract_holds_on_every_record():
    """All 750 records: no errors, locked alarms at P1, Tachycardia never demoted, a protected alarm
    leaves P1 only when flagged (full artifact evidence), and nothing the rules keep falls below P1.
    Reads no labels (the test set's true/false answers stay unseen)."""
    state, audit = ActiveAlarmsState(), AuditLog(None)
    for name in list_all_records():
        d = pipeline.triage(load_alarm(name), state, audit)
        assert not d.fail_safe, f"{name}: unexpected error"
        if d.safety_status is SafetyStatus.LOCKED or d.alarm_type in config.NEVER_DEMOTED_TYPES:
            assert d.priority is Priority.P1, name
        if d.alarm_type in config.PROTECTED_ALARM_TYPES and d.priority is not Priority.P1:
            assert d.safety_status is SafetyStatus.EVALUATE_FLAGGED, name
            assert d.priority is not Priority.P3, f"{name}: protected alarm at P3"
        if d.priority is not Priority.P1:
            assert d.reason.startswith("Moved to"), f"{name}: below P1 without a rule demotion"
