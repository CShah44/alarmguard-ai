"""Compute the ML features of every alarm in a split once, and save them as a table.

    python scripts/build_features.py            # training split -> results/ml/features_train.csv

One row per alarm: the record name and the features (triage.features.FEATURE_NAMES). No labels:
training reads those from results/split.csv, like scripts/evaluate.py. The test split is not
needed here (at run time the ML Scorer computes features itself).
"""

import argparse
import sys
import time

import pandas as pd

from triage import config, features, sqi
from triage.datasplit import records
from triage.loader import load_alarm


def build(names: list[str]) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(names, 1):
        alarm = load_alarm(name)
        rows.append({"name": name, **features.extract(alarm, sqi.assess(alarm))})
        if i % 100 == 0:
            print(f"  {i}/{len(names)}")
    return pd.DataFrame(rows, columns=["name", *features.FEATURE_NAMES])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train"], default="train")
    args = parser.parse_args()
    started = time.perf_counter()
    table = build(records(args.split))
    out = config.ML_DIR / f"features_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{len(table)} alarms x {len(features.FEATURE_NAMES)} features in "
          f"{time.perf_counter() - started:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
