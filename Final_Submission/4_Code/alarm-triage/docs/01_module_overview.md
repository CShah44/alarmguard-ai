# 01 — Module Overview

What each module in `src/triage/` does, in the order an alarm passes through them.
Status (final, after the test-set exam, step 14): the full pipeline, rules + ML, works end to end; results in `09_exam_results.md`.
- **Implemented:** `loader.py`, `config.py`, `schema.py` (Signal Quality contracts redesigned in 5b), `signal_tools.py`, `sqi.py` (verified against the prototype in 5e), `rules.py`, `safety_floor.py`, `combiner.py`, `merge.py`, `audit.py`, and the wiring in `pipeline.py`.
- **ML (step 15):** `features.py`, `training.py`, `tuning.py`, `ml.py` are implemented and tested; the ML is **on**: score = w × rules + (1−w) × ML gives P1 / P2 / P3 bands; in "medium" mode it may also move kept Bradycardia/VT alarms to P2 (`08_ml_design.md`).

## Supporting modules

| Module | What it does |
|---|---|
| `loader.py` | Reads a record from the PhysioNet dataset: the signals (converted to real units, e.g. mV), the channel names, the alarm type and the true/false label. Also builds a table of all 750 records for splitting and evaluation. **Done and verified.** |
| `config.py` | One place for every setting: protected alarm types, the 300 s real-time window, thresholds, the P1/P2/P3 priority scale and the merge weights. Change behaviour here, not inside the modules. |
| `datasplit.py` | The stratified train/test split: makes it, saves/loads `results/split.csv`, and keeps the test set locked (`records("test")` needs `allow_test=True`). **Done** (see `04_data_split.md`). |
| `features.py` | The ML Scorer's inputs: one row of 48 numbers per alarm (Signal Quality measurements, alarm type, beat shape, VT-wave, pulse strength); NaN where not measurable. **Done** (15a, see `08_ml_design.md`). |
| `replay.py` | Demo logic, no UI: builds a reproducible ward (beds, nurses, alarms on a replay clock, training records only), runs it through the real pipeline, and gives both views: without our system (every alarm the same, newest first) and with it (our ranking), per nurse too. **Done** (12). |
| `plotting.py` | Draws an alarm's channels for the seconds before it fired. Used by exploration, later by the dashboard and report. **Done.** |
| `evaluation.py` | Scores priorities against the labels: Challenge score, sensitivity and false-alarm reduction per alarm type, plus each type's minimum-sensitivity target. **Done** (see `05_evaluation.md`). |
| `signal_tools.py` | Low-level signal functions for Signal Quality: fill missing samples, judge a channel's state (ok / missing / flat / railed), find ECG beats (with quality) and pulse peaks, summarise beats over a window (rate, regularity, longest gap), and find the breathing rhythm. Pure functions, no decisions. **Done** (5c). |
| `schema.py` | Defines the data passed between modules (`Alarm`, `SQIResult`, `RuleVerdict`, `SafetyDecision`, `Decision`), so every module knows exactly what it receives and returns. |

## The pipeline, in order

| # | Module | Input | Output | What it does |
|---|---|---|---|---|
| 1 | `sqi.py` — Signal Quality | the alarm's signals (first 300 s) | per channel: state + beats over 5/8 s; best pulse channel and whether it is a regular pulse; ECG summary per window | Checks whether each channel carries a real signal (missing, flat, railed noise?), counts beats on every ECG lead and pulse channel, and checks the pulse against the breathing rhythm (interference). A broken or unreadable channel is never used as evidence. Runs on every alarm. |
| 2 | `safety_floor.py` — Safety Floor | alarm type + Signal Quality result | "evaluate", "evaluate (flagged)" or "locked", with the evidence | Protects Asystole and V-Fib/Flutter. They are locked at top priority unless every check of their own rule passes (strong evidence of an artifact); flagged ones are scored like any alarm, but never go below P2. Any doubt or error means locked. |
| 3 | `rules.py` — Rule Engine | Signal Quality result + alarm type | true-leaning / false-leaning / insufficient, a confidence, every check with a plain-language detail | One rule per alarm type (docs/07); an alarm is called false only if every check of its rule passes, e.g. a regular pulse during a claimed Asystole. Tachycardia is never demoted. Works on its own without ML. |
| 4 | `ml.py` — ML Scorer | Signal Quality result + alarm type | probability (0–1) that the alarm is real | Gradient-boosted trees on 48 features, calibrated; a second, independent opinion (`08_ml_design.md`). |
| 5 | `merge.py` — Weighted Merge | rule verdict + ML probability + alarm type | one combined confidence | Blends the two opinions, trusting whichever is more reliable for that alarm type. With the ML weight set to zero it is rules-only. |
| 6–7 | `combiner.py` — Active-Alarms State + Combiner | combined confidence (or a locked verdict), plus all other active alarms | priority (P1/P2/P3) + plain-language reason | Maps the triage score to P1 (≥ 0.5) / P2 (≥ 0.14) / P3; protected alarms (Asystole, V-Fib) never go below P2. Writes the reason the nurse sees (what was decided and the evidence). Ranks all active alarms: priority, then protected types, then confidence, then oldest. The only place a final priority is decided; nothing is ever removed, only re-ranked. |
| 8 | `audit.py` — Audit Log | a record from every stage | a log file (JSON Lines) | Records what arrived, what each stage decided and why, the final decision and the processing time, as evidence that no alarm was silenced. Never records the label. |
| — | `pipeline.py` — Pipeline | one alarm | the final decision | Calls modules 1–7 in order and writes to the audit log. If anything goes wrong, the alarm becomes P1 (fail-safe). |

## Outside `src/triage/`

| Location | What it is for |
|---|---|
| `scripts/split.py` | Makes the train/test split (test set kept locked until the end). |
| `scripts/run_pipeline.py` | Runs a split through the full pipeline; saves predictions and the audit log. |
| `scripts/check_audit.py` | Checks an audit log: every alarm received was decided once, safely, without its label. |
| `scripts/evaluate.py` | Scores results: Challenge score and true-alarm sensitivity, per alarm type. |
| `scripts/explore.py` | Plots true vs false alarms for each type. |
| `scripts/build_features.py` | Builds the ML feature table for the training split (no labels). |
| `scripts/train_ml.py` | Compares the ML models with cross-validation; saves the final model. |
| `scripts/tune_ml.py` | The 15c merge experiment (add demotions vs veto); a record, not used by the pipeline. |
| `scripts/plot_scores.py` | Figure: every training alarm on the 0-1 triage score over the P1/P2/P3 bands. |
| `app/dashboard.py` | Streamlit demo: replay clock, nurse devices with vs without our system, ward list, alarm detail (signals, checks, audit), how it works. Run: `./.venv/bin/streamlit run app/dashboard.py`. |
| `app/components.py` | Display pieces for the dashboard: priority badge, alarm card, nurse device, evidence checklist, signal plot. |
| `tests/` | Automated checks, especially for the Safety Floor. |
