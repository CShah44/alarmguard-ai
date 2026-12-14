"""Create the stratified train/test split and save it to results/split.csv.

Run once:      python scripts/split.py
Re-create:     python scripts/split.py --force     (only if you really mean to change the split)

The split is reproducible (fixed seed in config.py), and the script refuses to overwrite an existing
split by accident, because changing the test set after looking at results would make them dishonest.
"""

import argparse
import sys

from triage import config
from triage.datasplit import make_split, save_split, summary
from triage.loader import build_metadata_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()

    if config.SPLIT_PATH.exists() and not args.force:
        print(f"{config.SPLIT_PATH} already exists - the split is locked. Use --force to re-create it.")
        return 1

    split = make_split(build_metadata_table())
    save_split(split)

    print(f"Saved {len(split)} records to {config.SPLIT_PATH}")
    print(f"(test fraction {config.TEST_FRACTION}, seed {config.RANDOM_SEED})\n")
    print(summary(split).to_string())
    totals = split["split"].value_counts()
    print(f"\ntrain: {totals['train']}   test: {totals['test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
