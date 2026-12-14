"""Run every alarm of a split through the full pipeline; save the decisions and the audit log.

    python scripts/run_pipeline.py                         # training split, run name "pipeline"
    python scripts/run_pipeline.py --rules-only            # ML switched off for this run, name "rules"
    python scripts/run_pipeline.py --name try2             # another run, kept side by side
    python scripts/run_pipeline.py --split test --allow-test   # final results only

Writes (an existing run of the same name and split is replaced):
    results/predictions/<split>/<name>.csv   one row per alarm: priority, confidence, reason, ...
    results/audit/<split>/<name>.jsonl       every stage of every alarm (scripts/check_audit.py)
Then score it with:
    python scripts/evaluate.py --predictions results/predictions/<split>/<name>.csv --split <split>

Labels are never read here: the pipeline sees only what Layer 2 would send.
"""

import argparse
import sys
import time

import pandas as pd

from triage import config, pipeline
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState
from triage.datasplit import records
from triage.loader import load_alarm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--allow-test", action="store_true", help="required to run on the locked test set")
    parser.add_argument("--rules-only", action="store_true", help="switch the ML Scorer off for this run")
    parser.add_argument("--name", help='run name for the output files (default "pipeline", or "rules")')
    args = parser.parse_args()
    if args.rules_only:
        config.USE_ML = False                            # this run only; config.py is unchanged
    args.name = args.name or ("rules" if args.rules_only else "pipeline")

    names = records(args.split, allow_test=args.allow_test)
    predictions_path = config.PREDICTIONS_DIR / args.split / f"{args.name}.csv"
    audit_path = config.AUDIT_DIR / args.split / f"{args.name}.jsonl"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.unlink(missing_ok=True)                   # a fresh log for this run (AuditLog appends)
    audit, state = AuditLog(audit_path), ActiveAlarmsState()

    started, rows = time.perf_counter(), []
    for i, name in enumerate(names, 1):
        d = pipeline.triage(load_alarm(name), state, audit)
        rule = next((e.details for e in reversed(audit.events) if e.alarm_id == name and e.stage == "rules"), {})
        rows.append({
            "name": name, "alarm_type": d.alarm_type, "priority": str(d.priority),
            "confidence": d.confidence, "safety_status": str(d.safety_status),
            "fail_safe": d.fail_safe, "ml_may_demote": rule.get("ml_may_demote", True), "reason": d.reason,
        })
        if i % 100 == 0:
            print(f"  {i}/{len(names)}")
    df = pd.DataFrame(rows)
    df.to_csv(predictions_path, index=False)

    print(f"{len(df)} alarms of the {args.split} split in {time.perf_counter() - started:.0f} s")
    print("priorities:", df.priority.value_counts().sort_index().to_dict(),
          "| fail-safe:", int(df.fail_safe.sum()))
    print(f"saved {predictions_path}\n      {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
