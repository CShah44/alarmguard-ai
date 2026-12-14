"""Guards for rules the code alone cannot enforce.

1. Only loader.load_alarm() may build Alarm objects (it is the no-peeking guarantee).
2. No module may use the ground-truth label to decide.
"""

import dataclasses
import re
from pathlib import Path

from triage import pipeline
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState

PROJECT = Path(__file__).resolve().parents[1]
ALLOWED = {PROJECT / "src" / "triage" / "loader.py"}


def test_only_load_alarm_builds_alarms():
    offenders = []
    for folder in ("src", "scripts", "app"):
        for path in (PROJECT / folder).rglob("*.py"):
            if path in ALLOWED:
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if re.search(r"(?<![\w.])Alarm\(", code):
                    offenders.append(f"{path.relative_to(PROJECT)}:{n}: {line.strip()}")
    assert not offenders, "build alarms with loader.load_alarm() only:\n" + "\n".join(offenders)


def _decide(alarm):
    d = pipeline.triage(alarm, ActiveAlarmsState(), AuditLog(None))
    return d.priority, d.reason, d.confidence, d.safety_status, d.fail_safe


def test_label_does_not_change_the_decision(tachy_alarm, asystole_alarm, real_asystole_alarm):
    for alarm in (tachy_alarm, asystole_alarm, real_asystole_alarm):
        results = {
            _decide(dataclasses.replace(alarm, is_true_alarm=label)) for label in (True, False, None)
        }
        assert len(results) == 1, f"{alarm.alarm_id}: decision depends on the ground-truth label"
