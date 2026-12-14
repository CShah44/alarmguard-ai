"""Module 8 - Audit Log: append-only record of every stage's decision (JSON Lines).

STATUS: implemented.

Each call to log() appends one JSON object per line. Nothing is ever overwritten. Pass path=None to
keep events in memory only (used by tests and dry runs).
"""

import json
from dataclasses import asdict
from pathlib import Path

from triage.schema import AuditEvent


class AuditLog:
    def __init__(self, path: Path | str | None) -> None:
        self.path = Path(path) if path is not None else None
        self.events: list[AuditEvent] = []          # also kept in memory for inspection
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, alarm_id: str, stage: str, details: dict) -> None:
        event = AuditEvent(alarm_id=alarm_id, stage=stage, details=details)
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(event), default=str) + "\n")
