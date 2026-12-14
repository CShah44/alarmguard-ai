"""Plot true vs false alarms for each alarm type (training set only).

    python scripts/explore.py            # 2 true + 2 false per type
    python scripts/explore.py --per 3    # 3 + 3

Saves one figure per alarm type to results/figures/explore_<type>.png. Records are picked at random
with the fixed seed, so the same examples come out every time. The test set is never used.
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")   # write files, no window
import matplotlib.pyplot as plt

from triage import config
from triage.datasplit import load_split, records
from triage.loader import load_alarm
from triage.plotting import alarm_grid


def pick(train, alarm_type: str, is_true: bool, k: int) -> list[str]:
    group = train[(train["alarm_type"] == alarm_type) & (train["is_true_alarm"] == is_true)]
    return group.sample(n=min(k, len(group)), random_state=config.RANDOM_SEED)["name"].tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per", type=int, default=2, help="examples per group (true / false)")
    parser.add_argument("--window", type=float, default=20.0, help="seconds before the alarm to show")
    args = parser.parse_args()

    split = load_split()
    train = split[split["name"].isin(records("train"))]
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for alarm_type in config.ALARM_TYPES:
        names = pick(train, alarm_type, True, args.per) + pick(train, alarm_type, False, args.per)
        alarms = [load_alarm(n) for n in names]
        titles = [f"{a.alarm_id}  -  {'TRUE' if a.is_true_alarm else 'FALSE'} alarm" for a in alarms]
        fig = alarm_grid(alarms, titles, args.window,
                         suptitle=f"{alarm_type.replace('_', ' ')}: true (left) vs false (right)")
        out = config.FIGURES_DIR / f"explore_{alarm_type}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"saved {out.name}: {', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
