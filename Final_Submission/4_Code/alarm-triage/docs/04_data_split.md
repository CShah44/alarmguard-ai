# 04 — Train/Test Split

- **File:** `results/split.csv` (columns: `name`, `alarm_type`, `is_true_alarm`, `split`)
- **Made by:** `scripts/split.py`, using `src/triage/datasplit.py`
- **How:** 30% test, stratified by alarm type × true/false, fixed seed (42), so every group keeps the
  same mix in both sets and the split is reproducible.

| Alarm type | True: train / test | False: train / test |
|---|---|---|
| Asystole | 16 / 6 | 70 / 30 |
| Bradycardia | 32 / 14 | 30 / 13 |
| Tachycardia | 92 / 39 | 6 / 3 |
| Ventricular Tachycardia | 62 / 27 | 177 / 75 |
| Ventricular Flutter/Fibrillation | 4 / 2 | 36 / 16 |
| **Total** | **525 train** | **225 test** |

## Rules

- **The test set is locked.** `records("test")` raises an error unless `allow_test=True`, and
  `scripts/split.py` will not overwrite the split without `--force`. Build and tune on `train` only;
  use `test` once, for the final numbers.
- **Small groups are fragile.** V-Fib/Flutter has only 2 true alarms in the test set, and Tachycardia
  only 3 false ones, so results on those groups must be reported with that caveat.
- **Known limitation:** the dataset does not say which records come from the same patient, so the
  split is by record. If one patient has alarms in both sets, results could be slightly optimistic.
