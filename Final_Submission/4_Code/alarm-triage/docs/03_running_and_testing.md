# 03 — Running and Testing

All commands run from `4_Code/alarm-triage/`.

## Setup (once, or on a new machine)

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-lock.txt   # exact tested versions
./.venv/bin/python -m pip install -e ".[dev]"                 # makes `import triage` work everywhere
./.venv/bin/python scripts/setup_data.py                      # links data/ to the PhysioNet training set
```

On Windows use `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, then the same commands with
`python` in place of `./.venv/bin/python` (see the User Manual, `3_User_Manual/User_Manual.pdf`).

## Tests

```bash
./.venv/bin/python -m pytest              # everything, 307 tests (~100 s: includes the full pipeline on all 750 records)
./.venv/bin/python -m pytest -m "not slow"  # quick check while coding (~15 s)
```

| File | What it protects |
|---|---|
| `test_config.py` | settings are consistent and match the dataset |
| `test_loader.py` | 750 records load with the right counts; every alarm is cut at the alarm moment |
| `test_schema.py`, `test_sqi_contract.py` | the data contracts reject invalid values and inconsistent evidence |
| `test_signal_tools.py` | the signal functions, on synthetic signals with known answers |
| `test_sqi.py` | Signal Quality: clean, railed, stopped and missing signals; detector errors; known records |
| `test_rules.py` | every check of every rule can block a demotion on its own |
| `test_safety_floor.py` | protected alarms are flagged only on full evidence; any error locks them |
| `test_combiner.py` | the P1/P2/P3 bands (P3 line = score 0.14, ML P(real) 0.26; protected types never P3), locked scores, the nurse-facing reasons, the ranking |
| `test_pipeline.py` | end to end, fail-safe on any error, a complete audit trail; slow: the safety contract on all 750 records (no labels read) |
| `test_guards.py` | only `load_alarm()` builds alarms; no module decides using the ground-truth label |
| `test_replay.py` | the demo ward: reproducible, training records only, both views show the same alarms (nothing silenced) |
| `test_dashboard.py` | the Streamlit app runs headless without errors; its buttons and toggles work |
| `test_features.py` | ML features: fixed shape, NaN for missing evidence, never the label |
| `test_ml.py` | veto-only can never demote a kept alarm; an ML demotion lands at P2, never P3; locked alarms never reach the model; a missing model fails safe; tuning never sacrifices a real alarm |
| `test_check_audit.py` | the audit checker catches a dropped, unsafe or leaky log |
| `builders.py` | (helper) hand-made Signal Quality results for the tests |

Tests marked `slow` run over the full dataset.

## Quick manual check

```bash
./.venv/bin/python -m triage.loader      # prints dataset counts and a sample record
```

## Running the pipeline

```bash
./.venv/bin/python scripts/run_pipeline.py                                    # training split, with the ML
./.venv/bin/python scripts/run_pipeline.py --rules-only                       # same, ML off (name "rules")
./.venv/bin/python scripts/check_audit.py results/audit/train/pipeline.jsonl  # every alarm decided, safely
./.venv/bin/python scripts/evaluate.py --predictions results/predictions/train/pipeline.csv
```

`run_pipeline.py` writes `results/predictions/<split>/<name>.csv` (priority, confidence, reason per
alarm) and `results/audit/<split>/<name>.jsonl`. The audit log has one `received` event and exactly one
`decision` (or `error`) event per alarm, with every stage in between and the processing time; the
true/false label is never written. The test split needs `--split test --allow-test` (final results only).

Training split, rules only: score **0.661**, 206/206 real alarms kept, 141/319 false alarms moved
down, 0 errors. With the ML the **honest** (nested, cross-validated) estimate is **0.708**
(`08_ml_design.md`). Do not quote `results/metrics/pipeline_train.csv` (0.756): the saved model was
trained on those same alarms, so that number is in-sample. About 0.11 s per alarm.

## ML (step 15)

```bash
./.venv/bin/python scripts/build_features.py   # feature table (about 1 min)
./.venv/bin/python scripts/train_ml.py         # compare models, save results/ml/model.joblib (about 45 s)
./.venv/bin/python scripts/tune_ml.py          # the 15c merge experiment (record only)
./.venv/bin/python scripts/plot_scores.py      # every training alarm on the 0-1 score -> results/figures/
```

Retraining overwrites `results/ml/model.joblib`, the model that sat the exam. Only retrain on purpose.

## Final results on the test set (step 14, done once)

The exam was run on 2026-11-04. Results, the one missed real alarm and the post-exam change are in
`09_exam_results.md`; the evidence is in `results/exam/`. The commands, for the record:

```bash
./.venv/bin/python scripts/run_pipeline.py --split test --allow-test                # full system
./.venv/bin/python scripts/run_pipeline.py --split test --allow-test --rules-only   # rules alone
./.venv/bin/python scripts/check_audit.py results/audit/test/pipeline.jsonl
./.venv/bin/python scripts/evaluate.py --predictions results/predictions/test/pipeline.csv --split test --allow-test
./.venv/bin/python scripts/plot_scores.py --predictions results/predictions/test/pipeline_postexam.csv \
    --split test --allow-test                                                        # test-set score figure
```

Re-running the first command overwrites the frozen exam files (`pipeline.csv`/`.jsonl`); give a new
run its own name with `--name`, as the post-exam run did (`--name pipeline_postexam`).

## Demo (step 12)

```bash
./.venv/bin/streamlit run app/dashboard.py        # opens http://localhost:8501
```

Sidebar: scenario number (a different ward each), beds, nurses, alarms, and an answer-key toggle
(real/false labels for the audience; the system never sees them). The replay clock and the
previous/next-alarm buttons step through time. Tabs: each nurse's device without vs with our system,
the whole ward list, one alarm in detail (signals, checks, audit log), and how it works.
