"""Check an audit log: every alarm received was decided exactly once, safely, and without its label.

    python scripts/check_audit.py results/audit/train/rules.jsonl

Checks, per alarm:
    - the first event is "received" and exactly one "decision" or "error" event ends it
    - the stages ran in one of the allowed orders (locked alarms skip evaluation)
    - the true/false label never appears anywhere in the log
    - locked alarms are P1; a protected alarm below P1 was flagged (full artifact evidence) and is
      never P3;
      nothing goes below P1 unless the rules called it false, or the ML moved a Bradycardia/VT
      alarm to P2 ("medium" mode) without a rule having found evidence that it is real
Prints a summary (priorities, processing time) and exits with 1 if any check fails.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from triage import config

EVALUATED = ["received", "sqi", "safety_floor", "rules", "ml", "merge", "decision"]
LOCKED = ["received", "sqi", "safety_floor", "ml", "decision"]


def problems_for(alarm_id: str, events: list[dict]) -> list[str]:
    stages = [e["stage"] for e in events]
    if stages[-1] not in ("decision", "error"):
        return [f"{alarm_id}: received but never decided {stages}"]
    if stages[-1] == "error":
        ok_order = stages[0] == "received" and stages.count("error") == 1
        return [] if ok_order else [f"{alarm_id}: bad error path {stages}"]
    if stages not in (EVALUATED, LOCKED):
        return [f"{alarm_id}: unexpected stages {stages}"]
    d = events[-1]["details"]
    out = []
    if d["safety_status"] == "locked" and d["priority"] != config.FAIL_SAFE_PRIORITY:
        out.append(f"{alarm_id}: locked but {d['priority']}")
    if d["priority"] != config.FAIL_SAFE_PRIORITY:
        if d["alarm_type"] in config.PROTECTED_ALARM_TYPES and d["safety_status"] != "evaluate_flagged":
            out.append(f"{alarm_id}: protected alarm below P1 without full artifact evidence")
        if d["alarm_type"] in config.PROTECTED_ALARM_TYPES and d["priority"] == "P3":
            out.append(f"{alarm_id}: protected alarm at P3 (lowest allowed: {config.PROTECTED_LOWEST_PRIORITY})")
        rules = next((e["details"] for e in events if e["stage"] == "rules"), {})
        ml_demotion = (config.ML_MAY_ADD_DEMOTIONS and d["alarm_type"] in config.ML_DEMOTE_TYPES
                       and rules.get("ml_may_demote", True) and d["priority"] == "P2")
        if rules.get("lean") != "false_leaning" and not ml_demotion:
            out.append(f"{alarm_id}: below P1 although the rules did not call it false (and no allowed ML demotion)")
    if not d["reason"]:
        out.append(f"{alarm_id}: decision without a reason")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path)
    args = parser.parse_args()

    text = args.log.read_text(encoding="utf-8")
    by_alarm: dict[str, list[dict]] = defaultdict(list)
    for line in text.splitlines():
        event = json.loads(line)
        by_alarm[event["alarm_id"]].append(event)

    problems = ["the true/false label appears in the log"] if "is_true_alarm" in text else []
    for alarm_id, events in by_alarm.items():
        problems += problems_for(alarm_id, events)

    finals = [events[-1] for events in by_alarm.values() if events[-1]["stage"] in ("decision", "error")]
    decided = [e["details"] for e in finals if e["stage"] == "decision"]
    elapsed = np.array([e["details"]["elapsed_ms"] for e in finals])
    priorities = defaultdict(int)
    for d in decided:
        priorities[d["priority"]] += 1

    received = sum(events[0]["stage"] == "received" for events in by_alarm.values())
    print(f"{args.log}: {received} alarms received, {len(decided)} decided, "
          f"{len(finals) - len(decided)} fail-safe errors")
    print("priorities:", dict(sorted(priorities.items())),
          "| safety:", {s: sum(d["safety_status"] == s for d in decided)
                         for s in ("evaluate", "evaluate_flagged", "locked")})
    print(f"processing time per alarm: median {np.median(elapsed):.0f} ms, "
          f"95th percentile {np.percentile(elapsed, 95):.0f} ms, max {elapsed.max():.0f} ms")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems[:20]:
            print("  " + p)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
