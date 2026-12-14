"""Score predictions: Challenge score, sensitivity and false-alarm reduction, per alarm type.

Score a predictions file (CSV with columns: name, priority):
    python scripts/evaluate.py --predictions results/my_run.csv
Score a built-in baseline:
    python scripts/evaluate.py --baseline all-p1        # "no triage system": every alarm kept
Use the locked test set (final results only):
    python scripts/evaluate.py --predictions ... --split test --allow-test

Labels come from results/split.csv, never from the predictions file. The report is printed and
saved to results/metrics/<name>_<split>.csv.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from triage import config
from triage.datasplit import load_split, records
from triage.evaluation import all_targets_met, evaluate

BASELINES = {
    "all-p1": "P1",   # no system: every alarm stays at top priority
    "all-p3": "P3",   # silence everything (for comparison only - unsafe)
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path, help="CSV with columns: name, priority")
    source.add_argument("--baseline", choices=sorted(BASELINES), help="score a built-in baseline")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--allow-test", action="store_true", help="required to score the locked test set")
    args = parser.parse_args()

    names = records(args.split, allow_test=args.allow_test)
    labels = load_split().set_index("name").loc[names, ["alarm_type", "is_true_alarm"]]

    if args.baseline:
        labels["priority"] = BASELINES[args.baseline]
        run_name = f"baseline_{args.baseline}"
    else:
        preds = pd.read_csv(args.predictions).set_index("name")
        missing = set(names) - set(preds.index)
        if missing:
            print(f"predictions are missing {len(missing)} records of the {args.split} split")
            return 1
        labels["priority"] = preds.loc[names, "priority"]
        run_name = args.predictions.stem

    report = evaluate(labels.reset_index())
    out = config.METRICS_DIR / f"{run_name}_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(f"{run_name} on {args.split} ({len(names)} records)\n")
        print(report.to_string())
    print(f"\nAll per-type sensitivity targets met: {all_targets_met(report)}")
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
