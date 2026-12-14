# 09 — The Exam: Results on the Locked Test Set (step 14)

The written report of these results is `reports/14-final-results/14-final-results.tex`.

**Date:** 2026-11-04. **Run once, on the frozen system, with no changes afterwards.**
Until today the 225 test alarms had never been loaded, scored or looked at (`results/predictions/test`
and `results/audit/test` did not exist before this run).

## What was frozen

- **The whole system as of 2026-11-04:**
  - rules with the VT-wave, Asystole ECG and V-Fib wave paths
  - ML: tree model trained on the 525 training alarms
  - "medium" mode: Brady w = 0.22, VT w = 0.34
  - P2/P3 line 0.18
- **Checksums of the model, merge weights, every `src/triage/*.py` file and the split:**
  `results/exam/frozen_system_sha256.txt`, taken before the run.

## How it was run

```bash
python scripts/run_pipeline.py --split test --allow-test               # full system
python scripts/run_pipeline.py --split test --allow-test --rules-only  # rules alone, for comparison
python scripts/check_audit.py results/audit/test/pipeline.jsonl        # and rules.jsonl
python scripts/evaluate.py --predictions results/predictions/test/pipeline.csv --split test --allow-test
python scripts/evaluate.py --baseline all-p1 --split test --allow-test
```

Console output: `results/exam/run_log.txt`.

## Headline

| | Training (honest) | **Test** |
|---|---|---|
| No system (every alarm rings) | 0.392 | **0.391** |
| Rules alone | 0.661 | **0.598** |
| Full system (rules + ML) | 0.708 (nested CV) | **0.699** |
| Real alarms kept at P1 | 100% rules / 98% system | **87 of 88 (98.9%)** |
| False alarms moved off P1 | 56% | **73 of 137 (53%)** |
| Rings (P1) | 343 of 525 | **151 of 225 (33% fewer than today)** |
| Fail-safe errors | 0 | **0** |
| Audit check | passed | **passed (both runs)** |

- **The system generalises.** The honest training estimate was 0.708; the test score is 0.699.
- **The ML earns its place:** +0.10 over rules alone on the test set (0.598 → 0.699). Most of the
  gain is on VT, where false-alarm removal goes from 28% to 53%.
- **Rules alone dropped more** (0.661 → 0.598). They were tuned by hand on the training alarms, so
  some optimism was expected. This is why the honest number to quote is the full system's.
- **Speed:** median 183 ms per alarm in the full run (95th percentile 401 ms).

(`results/metrics/pipeline_train.csv` shows 0.756, but that run uses a model trained on those same
alarms. It is not an honest number; use 0.708.)

## Per alarm type (test, full system)

| Type | Real P1 / P2 / P3 | False P1 / P2 / P3 | Score | Target met? |
|---|---|---|---|---|
| Asystole | 5 / 0 / **1** | 12 / 0 / 18 | 0.575 | **No** (target 100%) |
| Bradycardia | 14 / 0 / 0 | 3 / 4 / 6 | 0.889 | yes |
| Tachycardia | 39 / 0 / 0 | 3 / 0 / 0 | 0.929 | yes |
| V-Fib/Flutter | 2 / 0 / 0 | 11 / 0 / 5 | 0.389 | yes |
| VT | 27 / 0 / 0 | 35 / 19 / 21 | 0.657 | yes |
| **All** | **87 / 0 / 1** | **64 / 23 / 51** | **0.699** | |

The ML moved no real Brady/VT alarm to P2 ("medium" mode cost nothing on the test set).
Small groups are fragile: only 2 real V-Fib and 3 false Tachycardia (`04_data_split.md`).

## The one missed real alarm: a670s (Asystole, sent to P3)

**What happened:** the patient has a **pacemaker**. Its pacing spikes keep firing at a steady 70 per
minute on both ECG leads, but from about 296 s the heart stops responding to them. The arterial
pressure (ABP) loses its pulse and falls flat. This is a real asystole. Figure:
`results/exam/a670s_signals.png`.

**Why the system got it wrong:**
- **Rules:** the Asystole ECG path (`ecg_beats_continue`, adopted from the winners' code) counted the
  pacing spikes as beats: "lead II shows steady beats at 70 bpm up to the alarm". That path does not
  look at the pulse channels, so the flat ABP was never consulted. Both the rules-only run and the
  full run demoted it.
- **ML:** it was not convinced. P(real) = 0.25, triage score 0.136.
- **The P2/P3 line:** with the old cost-optimal line (0.093, ML P(real) < 1/6) the score of 0.136
  would have put it at **P2 (vibrate)**. With the team's 0.18 line it went to **P3**. This is exactly
  the risk written down when the line was moved (`08_ml_design.md`). The Challenge score is the same
  either way, because P2 also counts as demoted.

**What would fix it (NOT applied: it was found on the test set, so applying it now would be tuning
on the exam):**
1. **Guard the Asystole ECG path:** do not call an Asystole false from the ECG alone when a usable
   pulse channel (ABP or PLETH) shows no pulse at the alarm. The pulse is the stronger evidence.
2. **Pacemaker awareness:** very narrow, perfectly regular spikes (cv ≈ 0.004 here) are pacing, not
   proof of heartbeats. A pacing-spike detector would stop the ECG path from trusting them.
3. **Line back to 0.093** would keep such a miss at P2 instead of P3.

(The team adopted a version of option 3 after the exam; see "Post-exam change" below. Options 1 and 2
remain future work.)

Any of these would need to be built and checked on training data. The test result above would then
no longer be a clean exam for the changed system. If the team adopts one, report it as
"post-exam change", next to the frozen result, never instead of it.

## Post-exam change (team decision, 2026-11-04)

**What changed (after the exam, because of a670s):**
- the P2/P3 line went from 0.18 to **0.14**
- **Asystole and V-Fib can never go to P3**: at worst they vibrate at P2 (`PROTECTED_LOWEST_PRIORITY`)

The rules and the ML are unchanged. Details: `08_ml_design.md`.

**This is not a new exam.** The change was chosen after seeing the test result, so the frozen
result above stays the official one. The numbers below show what the changed system does on the same
225 alarms, and must always be reported as "post-exam", next to the frozen result.

Run: `run_pipeline.py --split test --allow-test --name pipeline_postexam`. Audit check passed (it now
also rejects any protected alarm at P3). Median 113 ms per alarm.

| Type | Real P1 / P2 / P3 | False P1 / P2 / P3 |
|---|---|---|
| Asystole | 5 / **1** / **0** | 12 / 18 / 0 |
| Bradycardia | 14 / 0 / 0 | 3 / 4 / 6 |
| Tachycardia | 39 / 0 / 0 | 3 / 0 / 0 |
| V-Fib/Flutter | 2 / 0 / 0 | 11 / 5 / 0 |
| VT | 27 / 0 / 0 | 35 / 20 / 20 |
| **All** | **87 / 1 / 0** | **64 / 48 / 26** |

| | Frozen exam (0.18) | Post-exam (0.14 + protected never P3) |
|---|---|---|
| Challenge score | 0.699 | 0.699 (unchanged: P2 and P3 both count as demoted) |
| Real alarms at P1 | 87 of 88 | 87 of 88 |
| **Real alarms at P3** | **1** (a670s) | **0** (a670s now vibrates at P2) |
| False alarms P2 / P3 | 23 / 51 | 48 / 26 |
| Rings (P1) | 151 | 151 |

a670s now reads: "Moved to P2 (attend soon): likely false alarm, but a protected type never goes
below P2, so it still vibrates ... (triage score 0.136)". The nurse's device still vibrates for it.
The Challenge still counts it as a miss (the rules called it false), so Asystole's 100% target
stays unmet in the score.

## Files

**Note on the audit check:** the two frozen exam logs (`results/audit/test/pipeline.jsonl` and
`rules.jsonl`) passed `check_audit.py` at exam time. Today's checker also rejects any Asystole/V-Fib
at P3, a rule added after the exam, so it now flags those logs (for example a670s and f129l at P3). This is
expected and is the reason they are kept unchanged. The post-exam run passes the current checker.


| File | What |
|---|---|
| `results/predictions/test/pipeline.csv`, `rules.csv` | one decision per test alarm |
| `results/audit/test/pipeline.jsonl`, `rules.jsonl` | every stage of every alarm |
| `results/metrics/pipeline_test.csv`, `rules_test.csv`, `baseline_all-p1_test.csv` | per-type scores |
| `results/exam/summary.csv` | the headline table (train and test, all runs) |
| `results/exam/priority_table_test.csv` | P1/P2/P3 × real/false per type |
| `results/exam/a670s_signals.png` | the missed real Asystole |
| `results/exam/frozen_system_sha256.txt` | proof of which system sat the exam |
| `results/exam/run_log.txt` | console output of the runs, audit checks and scoring |
| `results/predictions/test/pipeline_postexam.csv`, `results/audit/test/pipeline_postexam.jsonl` | the post-exam run |
| `results/metrics/pipeline_postexam_test.csv`, `results/exam/priority_table_test_postexam.csv` | post-exam scores and table |
