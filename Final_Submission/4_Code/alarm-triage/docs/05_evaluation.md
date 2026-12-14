# 05 — Evaluation

- **Code:** `src/triage/evaluation.py` (formulas), `scripts/evaluate.py` (runs them, saves a report)
- **Reports:** `results/metrics/<run>_<split>.csv`

## How alarms are counted

An alarm is **kept** if it ends at P1, **demoted** if it ends at P2 or P3. A real alarm at P2
already counts as a miss: the strictest reading.

| | Real alarm | False alarm |
|---|---|---|
| Kept (P1) | TP | FP |
| Demoted (P2/P3) | **FN, dangerous miss** | TN, noise removed |

## Metrics (per alarm type and overall)

| Metric | Formula | Meaning |
|---|---|---|
| Challenge score | (TP + TN) / (TP + TN + FP + 5·FN) | official PhysioNet 2015 metric |
| Sensitivity | TP / (TP + FN) | share of real alarms kept (safety) |
| False-alarm reduction | TN / (TN + FP) | share of false alarms demoted (benefit) |

One formula for every type, so results are comparable with published work. Types differ in their
**minimum sensitivity target** instead: 100% for Asystole and V-Fib/Flutter (protected), 95% for VT,
90% for Bradycardia and Tachycardia (set in `config.py`).

## Baseline: no triage system (every alarm P1), training split

| | Score | Sensitivity | False-alarm reduction |
|---|---|---|---|
| Asystole | 0.186 | 1.00 | 0.00 |
| Bradycardia | 0.516 | 1.00 | 0.00 |
| Tachycardia | 0.939 | 1.00 | 0.00 |
| Ventricular Tachycardia | 0.259 | 1.00 | 0.00 |
| V-Fib/Flutter | 0.100 | 1.00 | 0.00 |
| **Overall** | **0.392** | **1.00** | **0.00** |

This is the number to beat: our system must raise the score and the false-alarm reduction while
keeping every sensitivity target.

## Outcome

| | Development (honest) | Test |
|---|---|---|
| No system | 0.392 | 0.391 |
| Rules alone | 0.661 | 0.598 |
| Full system (rules + ML) | 0.708 | **0.699** |

Every sensitivity target was met on the test set except Asystole (5 of 6: one real Asystole with a
pacemaker was demoted; it vibrates at P2, see `09_exam_results.md`).

## Commands

```bash
./.venv/bin/python scripts/evaluate.py --baseline all-p1                  # baseline
./.venv/bin/python scripts/evaluate.py --predictions results/run.csv      # a run (columns: name, priority)
./.venv/bin/python scripts/evaluate.py --predictions ... --split test --allow-test   # final results only
```
