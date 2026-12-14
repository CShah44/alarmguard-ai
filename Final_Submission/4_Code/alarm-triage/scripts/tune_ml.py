"""Tune the per-type merge weights on out-of-fold ML predictions, and estimate the gain honestly.

    python scripts/run_pipeline.py --rules-only   # rules-only predictions
    python scripts/train_ml.py            # out-of-fold ML predictions
    python scripts/tune_ml.py             # weights + honest estimate -> results/ml/merge_weights.json

Prints three things, all on the training split:
  rules only        the current pipeline
  tuned, in-sample  weights chosen and scored on the same predictions (optimistic)
  tuned, nested     weights chosen on 4/5 of the alarms, scored on the other 1/5 (the honest number)
This is the 15c experiment that showed the ML must not add demotions on its own. The final design
(docs/08_ml_design.md, "Triage score") fixes w = 0.5 by design instead of tuning it; the weights
saved here are a record of the experiment, not read by the pipeline.
"""

import argparse
import json
import sys

import pandas as pd

from triage import config, tuning
from triage.datasplit import load_split
from triage.evaluation import evaluate

COLS = ["n", "TP", "FN", "FP", "TN", "challenge_score", "sensitivity", "false_alarm_reduction"]


def tuning_table(model: str) -> pd.DataFrame:
    oof = pd.read_csv(config.ML_DIR / "oof_train.csv").set_index("name")
    rules = pd.read_csv(config.PREDICTIONS_DIR / "train" / "rules.csv").set_index("name")
    if rules.loc[rules.safety_status != "locked", "confidence"].isin([config.RULE_DEMOTE_CONFIDENCE,
                                                                      config.RULE_KEEP_CONFIDENCE]).all() is False:
        raise ValueError("results/predictions/train/rules.csv must come from run_pipeline.py --rules-only")
    labels = load_split().set_index("name").loc[oof.index, "is_true_alarm"].astype(bool)
    return pd.DataFrame({
        "alarm_type": oof.alarm_type, "safety_status": rules.loc[oof.index, "safety_status"],
        "rule_confidence": rules.loc[oof.index, "confidence"], "p_real": oof[f"p_real_{model}"],
        "is_true_alarm": labels,
        "ml_may_demote": (rules.loc[oof.index, "ml_may_demote"] if "ml_may_demote" in rules else True),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="trees", choices=["trees", "logreg"])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    df = tuning_table(args.model)

    fmt = dict(float_format="{:.3f}".format)
    rules_only = evaluate(df.assign(priority=tuning.priorities(df, {t: 1.0 for t in config.ALARM_TYPES})))
    print("=== rules only ===\n" + rules_only[COLS].to_string(**fmt))

    for mode, may_add in (("add demotions", True), ("veto only", False)):
        weights = tuning.tune(df, may_add)
        in_sample = evaluate(df.assign(priority=tuning.priorities(df, weights)))
        reports, chosen = tuning.nested_estimate(df, may_add, n_repeats=args.repeats)
        nested = reports.groupby(level=0)[["challenge_score", "sensitivity", "false_alarm_reduction"]]
        summary = nested.mean().join(nested.std()[["challenge_score"]].rename(columns={"challenge_score": "score_sd"}))
        summary["worst_sensitivity"] = reports.groupby(level=0)["sensitivity"].min()
        print(f"\n##### mode: {mode} #####")
        print(f"tuned, in-sample (optimistic)  weights: {weights}\n" + in_sample[COLS].to_string(**fmt))
        print(f"\ntuned, nested ({args.repeats} x 5-fold; the honest number)\n"
              + summary.reindex([*config.ALARM_TYPES, "OVERALL"]).to_string(**fmt))
        print("weights across the outer folds:\n" + chosen.describe().loc[["mean", "min", "max"]].to_string(**fmt))
        if may_add == config.ML_MAY_ADD_DEMOTIONS:
            chosen_weights = weights

    out = config.ML_DIR / "merge_weights.json"
    mode = "add demotions" if config.ML_MAY_ADD_DEMOTIONS else "veto only"
    out.write_text(json.dumps({"model": args.model, "mode": mode, "weights": chosen_weights}, indent=2))
    print(f"\nconfigured mode: {mode} -> weights {chosen_weights}")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
