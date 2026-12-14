"""Figure: every training alarm on the 0-1 triage score, over the P1/P2/P3 bands.

    python scripts/plot_scores.py     # -> results/figures/score_bands_train.png (+ the counts table)
    python scripts/plot_scores.py --predictions results/predictions/test/pipeline_postexam.csv \
        --split test --allow-test     # -> results/figures/score_bands_test.png (a saved run's decisions)

Uses OUT-OF-FOLD ML probabilities (results/ml/oof_train.csv: each alarm scored by a model that
never saw it) and the rules-only run (results/predictions/train/rules.csv), merged exactly as the
pipeline does (merge.weighted, combiner.priority_for). Triangles are real alarms, circles false.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from triage import config
from triage.combiner import priority_for
from triage.datasplit import load_split, records
from triage.merge import effective_weight, weighted
from triage.plotting import score_strip
from triage.schema import SafetyStatus


def honest_scores() -> pd.DataFrame:
    oof = pd.read_csv(config.ML_DIR / "oof_train.csv").set_index("name")
    rules = pd.read_csv(config.PREDICTIONS_DIR / "train" / "rules.csv").set_index("name").loc[oof.index]
    real = load_split().set_index("name").loc[oof.index, "is_true_alarm"].astype(bool)
    rule = rules.confidence.fillna(config.RULE_KEEP_CONFIDENCE)          # locked = treated as "keep"
    may = rules.ml_may_demote if "ml_may_demote" in rules else pd.Series(True, index=rules.index)
    score = [weighted(r, p, effective_weight(t, r, bool(m)))
             for r, p, t, m in zip(rule, oof.p_real_trees, oof.alarm_type, may)]
    priority = [priority_for(s, SafetyStatus(st)).value for s, st in zip(score, rules.safety_status)]
    return pd.DataFrame({"alarm_type": oof.alarm_type, "score": score, "priority": priority, "real": real})


def saved_scores(predictions: Path, split: str, allow_test: bool) -> pd.DataFrame:
    """A saved run's own decisions (score = the confidence it logged, priority as decided)."""
    names = records(split, allow_test=allow_test)
    preds = pd.read_csv(predictions).set_index("name").loc[names]
    real = load_split().set_index("name").loc[names, "is_true_alarm"].astype(bool)
    return pd.DataFrame({"alarm_type": preds.alarm_type, "score": preds.confidence,
                         "priority": preds.priority, "real": real})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, help="plot a saved run instead of the out-of-fold scores")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--allow-test", action="store_true", help="required to plot the locked test set")
    args = parser.parse_args()
    if args.predictions:
        df = saved_scores(args.predictions, args.split, args.allow_test)
        title = f"{args.split.capitalize()} alarms on the triage score ({len(df)} alarms)"
    else:
        df = honest_scores()
        title = "Training alarms on the triage score (out-of-fold ML, 525 alarms)"
    fig, ax = plt.subplots(figsize=(9, 4.2))
    score_strip(ax, df, title=title)
    fig.tight_layout()
    out = config.FIGURES_DIR / f"score_bands_{args.split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    counts = pd.crosstab([df.alarm_type, df.real.map({True: "real", False: "false"})], df.priority)
    print(counts.reindex(columns=["P1", "P2", "P3"], fill_value=0).to_string())
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
