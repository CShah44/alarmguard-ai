# 08 — ML Scorer Design (step 15)

A second, independent opinion next to the rules. Everything here uses the **training set only**;
the test set stays locked.

## Decisions

| Question | Decision | Why |
|---|---|---|
| What does the model learn? | P(alarm is real), from the true/false labels | The pipeline already works with this probability; the Combiner turns it into P1/P2/P3. No priority labels are needed |
| Where is the cut? | The Combiner's bands (P1 ≥ 0.5, P2 ≥ 0.14) | With a miss costing 5x a false alarm, demoting pays only below P(real) = 1/6 ≈ 0.17 (the team later loosened the P3 line, see the end) |
| Model | Gradient-boosted trees (`HistGradientBoostingClassifier`), kept shallow; logistic regression as the baseline | 525 alarms: too few for deep learning on raw signals. Trees handle missing values and non-linear patterns |
| One model or per type? | One model; alarm type is an input (one-hot) | Per-type data is tiny (40 V-Fib, 4 real) |
| Rule verdict as an input? | No | The model is meant to be an independent second opinion; the merge combines the two |
| Evaluation | Repeated stratified 5-fold cross-validation on the training set; probabilities calibrated | A model scored on its own training data looks perfect. Calibration matters because the score is read against fixed priority boundaries |
| Role in the pipeline | **May add demotions for non-protected types**, with the per-type weight tuned on cross-validated predictions under the sensitivity targets; fall back to veto-only if that cannot keep 100% | Agreed with the team. Locked alarms never reach the model; for flagged protected alarms the model can only veto (keep at P1) |
| Hardware | The laptop (CPU) | 525 rows; training takes well under a second. A GPU does not help tree models |

## Modules

| Module | Job |
|---|---|
| `signal_tools.ecg_shape` | Beat-shape measurements on one ECG lead (pure function) |
| `features.py` | Alarm + Signal Quality result → 48 features (NaN where not measurable; 44 at first, then VT-wave and pulse strength min/max) |
| `scripts/build_features.py` | Feature table for a split → `results/ml/features_train.csv` (no labels) |
| `training.py` | Data (features + labels from `split.csv`), the two candidate models, repeated cross-validation, save/load |
| `scripts/train_ml.py` | Compares the models out-of-fold, saves `results/ml/oof_train.csv` and the final model `results/ml/model.joblib` |
| `tuning.py` | Per-type merge weights from the out-of-fold predictions, simulated with the pipeline's own merge and priority functions; nested estimate |
| `scripts/tune_ml.py` | Compares both modes (add demotions / veto only), in-sample and nested; saves `results/ml/merge_weights.json` |
| `ml.py` | Loads the saved model and scores one alarm at run time (named feature columns); a missing model fails safe (P1) |

## Features (44)

- **Alarm type** (5, one-hot).
- **Pulse:** present, regular, rate, regularity, longest gap, breathing rhythm, pulse-vs-breathing
  gap, number of usable pulse channels.
- **ECG, over 5 s and 8 s:** best lead's rate, quality and regularity, shortest pause, fastest and
  slowest lead, spread between leads, usable and unrated lead counts; ECG-vs-pulse rate gap.
- **Channel states:** counts of missing, flat, railed and not-assessed channels.
- **Beat shape** (min and max over usable leads): widening, shape change, dominant frequency,
  low-band share.

## Findings so far (15a, training set)

- Strongest single features overall: pulse regularity (AUC 0.79), regular pulse (0.77), fastest
  ECG lead over 5 s (0.71), pulse gap (0.71).
- For VT: regular pulse (0.74), pulse regularity (0.73), then the frequency features (dominant
  frequency 0.69, low-band share 0.66).
- **Absolute beat width does not separate real from false VT** (AUC about 0.5, same medians), nor
  do the widest beats (0.51–0.53). What carries signal is **widening relative to the lead's own
  earlier beats** (0.615), which is what the feature now measures.
- Breathing rhythm is missing in 66% of alarms (no RESP channel); the trees handle that as missing.

## Training results (15b, 10 x 5-fold cross-validation, training set)

| | Trees AUC | Logistic AUC |
|---|---|---|
| Asystole | 0.909 | 0.883 |
| Bradycardia | 0.990 | 0.908 |
| Tachycardia | 0.996 | 0.978 |
| VT | 0.845 | 0.811 |
| V-Fib/Flutter | 0.847 | 0.736 |
| **Overall** | **0.933** | 0.915 |

Trees chosen (lowest Brier score: 0.118 vs 0.120). On their own (demote below P(real) = 1/6), neither
model is safe or better than the rules: trees score 0.491 (sensitivity 99.5%), logistic 0.624
(sensitivity 97.6%, misses real V-Fib). **The model is useful only merged with the rules.**

**What the model could add at 100% sensitivity** (false alarms scored below the lowest-scored real
alarm of their type and not already demoted by the rules; optimistic, the cut is chosen on the same
predictions):

| Type | Rules demote | ML could add | Note |
|---|---|---|---|
| Bradycardia | 13 of 30 | **+12** | the real gain |
| VT | 56 of 177 | **+1** | the two lowest real VTs (v534s 0.16, v159l 0.17) sit among false ones |
| Tachycardia | 0 of 6 | +5 | never demoted by design; the lowest real ones (0.47, 0.51) are too close |
| Asystole, V-Fib | 43, 16 | (13, 3) | protected: the model may only veto, never add demotions |

- **The hoped-for VT gain is not there at 100% sensitivity.** VT is separable on average (AUC
  0.845), but a few real VTs look exactly like false ones to the features.
- Probabilities are calibrated overall but not per type (e.g. Asystole: mean 0.29 vs 19% real), so
  a single fixed cut does not fit every type; the per-type tuning in 15c handles that.

## Merge tuning (15c)

Weights are chosen per type to maximise the score while keeping **every** real training alarm at
P1, then checked honestly: chosen on 4/5 of the alarms, scored on the other 1/5 (10 repeats).

| | Score | Real alarms kept |
|---|---|---|
| Rules only | 0.636 | 100% |
| ML may add demotions, in-sample (optimistic) | 0.659 | 100% |
| **ML may add demotions, nested (honest)** | 0.645 | **98.8%** (Bradycardia 96.3%, VT 97.9%; worst run 98.1%) |
| **ML veto only, nested (honest)** | 0.634 | **100%** in every run |

- **Adding demotions is not safe enough:** on alarms it had not seen, it demoted 2–3 real alarms per
  pass. So, as agreed beforehand, the ML runs in **veto-only** mode (`ML_MAY_ADD_DEMOTIONS = False`):
  w ≥ 0.5, so a rule "keep" can never fall below P1.
- **Tuned weights** (`config.RULE_WEIGHT`): Asystole and V-Fib 0.88 (a flagged alarm is kept at P1
  if the model gives P(real) ≥ 0.27); Bradycardia and VT 0.5 (veto only at P(real) ≥ 0.98, i.e.
  almost never); Tachycardia 1.0 (no ML influence, enforced by config).
- **The ML does not raise the score** (0.634 vs 0.636). What it adds: an independent safety net that
  can overrule the rules on unseen data, and a probability for the reason text and the demo. Cost:
  about 25-45 ms per alarm and a trained model file to keep with the code.
- **In practice it changes no training alarm, and P2 does not occur.** Scored out-of-fold with the
  configured weights, all 525 training alarms get the same priority as with the rules alone (397 P1,
  128 P3). P2 is possible only for a rule-demoted Bradycardia/VT with P(real) between 0.38 and 0.98,
  but the model rates every alarm the rules demote (clean, regular pulse) well below 0.38; flagged
  Asystole/V-Fib could never be P2 (the old strict bar sent them to P1 or P3). The veto's value is as a
  net for unusual alarms the training data does not contain.
- With the ML on, the nurse's reason says when the ML vetoed: "the rules point to a false alarm, but
  the ML model rates it likely real (combined score 0.62)".
- **Team decision: ML on** (`USE_ML = True`); superseded by the triage-score design below. The pipeline needs `results/ml/model.joblib`;
  without it every alarm fails safe to P1. Rebuild with `build_features.py` then `train_ml.py`.
  `run_pipeline.py --rules-only` switches it off for one run (used for tuning and comparisons).

## Triage score and P1 / P2 / P3 bands (final design)

The veto-only weights never produced a P2: the rules only demote alarms with a clean, regular
pulse, and the model rates all of those low, so they went straight to P3. The team wants P2 used,
so the merge became a **triage score from 0 to 1**:

> score = ½ × rule outcome + ½ × ML probability   (`RULE_WEIGHT` = 0.5 for every type, by design)

| Band | Score | Meaning | Device |
|---|---|---|---|
| P1 | ≥ 0.5 | the rules keep it, or the Safety Floor locks it; ranked within P1 by the ML | sound + vibrate |
| P2 | 0.14 – 0.5 | the rules call it false, but the ML is not convinced (P(real) ≥ 0.26); **and every demoted Asystole/V-Fib** | vibrate |
| P3 | < 0.14 | the rules call it false **and** the ML agrees; **never Asystole/V-Fib** | silent list |

(The line was first 0.093, the cost-optimal 1/6 point described next; on 2026-11-04 the team moved
it to 0.18, and after the test-set exam to 0.14 with a P2 floor for protected types; see
"P2/P3 line: 0.18, then 0.14 + protected types never P3" at the end.)

- **The rules decide the side of 0.5, the ML the position.** With w = 0.5 a rule "keep" scores at
  least 0.5, so the ML can never demote an alarm the rules keep (enforced in `config._validate`).
- **The P3 line is not tuned:** a miss costs 5x a false alarm, so demoting pays off only below
  P(real) = 1/(1+5) = 1/6; P2_MIN is that point on the score scale. Nothing here is fitted, so the
  out-of-fold numbers are honest as they stand.
- **Protected types use the same bands, but never reach P3** (`PROTECTED_LOWEST_PRIORITY` = P2,
  added after the exam). A flagged Asystole/V-Fib already needs every artifact check passed (Safety
  Floor); at worst it now vibrates (P2). Before the exam it could reach P3 if the ML agreed.
- **Locked alarms get a score too** (display and ranking only; the model cannot move them off P1).
- **"Confidence" in the Decision is now this triage score**, not a calibrated probability.

Training set, out-of-fold (honest), every alarm: `scripts/plot_scores.py` →
`results/figures/score_bands_train.png`.

| Type | | P1 | P2 | P3 |
|---|---|---|---|---|
| Asystole | real / false | 16 / 27 | 0 / 29 | 0 / 14 |
| Bradycardia | real / false | 32 / 17 | 0 / 9 | 0 / 4 |
| Tachycardia | real / false | 92 / 6 | 0 / 0 | 0 / 0 |
| VT | real / false | 62 / 121 | 0 / 31 | 0 / 25 |
| V-Fib/Flutter | real / false | 4 / 20 | 0 / 7 | 0 / 9 |
| **All** | real / false | **206** / 191 | **0** / 76 | **0** / 52 |

- Score unchanged at **0.636, 100% of real alarms at P1**; the 128 rule demotions now split into 76
  P2 (still vibrate) and 52 P3.
- The demoted alarms cluster near the P2/P3 line (scores 0.07–0.14) because the model's
  probabilities are compressed (0.13–0.27 for these alarms), so the split is narrow and can shift
  when the model is retrained.

**Update (VT-wave rule):** the rule-only training score is now 0.651 (VT: 64 of 177 false demoted).
Out-of-fold with the ML: false VTs 113 P1 / 39 P2 / 25 P3; all 206 real alarms still at P1.
**Added as ML features (48 now):** the VT-wave score (min/max over ECG leads) and the
pulse-strength change (`signal_tools.pulse_amplitude_ratio`, last 5 s vs 40–16 s before; min/max over
pulse channels). Out-of-fold, before → after:

| | Before | After |
|---|---|---|
| AUC overall / VT | 0.933 / 0.845 | **0.943 / 0.883** |
| Brier overall | 0.118 | **0.114** |
| Ordering inside P1 (AUC; VT only) | 0.891 (0.778) | **0.908 (0.834)** |
| False alarms P1 / P2 / P3 | 183 / 84 / 52 | 183 / 97 / 39 |

Kept: real alarms are now ranked higher within P1 (most for VT). The cost: 13 false alarms moved from
P3 to P2 (the model is less sure about some rule demotions), the cautious direction. P1, the score
(0.651) and 100% sensitivity are unchanged, as the rules decide P1.

## Lenient "medium" (switched on): the ML may add demotions for Bradycardia/VT

Honest nested estimate (weights chosen on 4/5 of the training alarms, scored on 1/5, 10 repeats),
after the winner ideas; Asystole, V-Fib and Tachycardia unchanged:

| Allowed sensitivity | Score | Real kept | Missed real per pass (of 206) | VT real kept |
|---|---|---|---|---|
| strict (today) | 0.655 | 100% | 0 | 100% |
| 1.00 | 0.669 | 98.7% | 2.6 | 97.4% |
| 0.98 | 0.683 | 98.6% | 2.8 | 97.1% |
| 0.96 | 0.705 | 98.0% | 4.2 | 94.8% |
| 0.95 | 0.712 | 97.8% | 4.6 | 94.2% |
| 0.93 | 0.715 | 97.2% | 5.7 | 92.4% |
| 0.90 | 0.724 | 96.7% | 6.7 | 90.8% |

ML-added demotions always land at **P2** (score ≥ w ≥ 0.22 > 0.14), so a "missed" real alarm still
vibrates. If switched on, the VT pulse-collapse check should also block ML-added demotions (today it
is a rule check only).

**Team decision: "medium" (`ML_MAY_ADD_DEMOTIONS = True`, `ML_MIN_SENSITIVITY = 0.96`).**

- Only Bradycardia and VT (`ML_DEMOTE_TYPES`); config refuses a weight below 0.5 for any other type.
- Tuned weights: Bradycardia 0.22, VT 0.34, applied **only to alarms the rules keep**
  (`merge.effective_weight`); rule demotions keep w = 0.5, so their P2/P3 line stays at the same ML P(real) (now 0.26).
- An ML demotion of a kept alarm always lands at **P2** (score ≥ w > 0.14): it still vibrates. The
  reason says so: "the rules found no false alarm, but the ML model rates it likely false...".
- **The VT pulse-collapse check blocks ML demotion** (`RuleVerdict.ml_may_demote`,
  `EVIDENCE_OF_REAL_CHECKS`): 28 training alarms are protected this way.
- The audit checker allows exactly this: Bradycardia/VT, to P2 only, never with that evidence.

**Honest estimate** (weights re-chosen on 4/5 of the training alarms, scored on 1/5, 10 repeats):
**score 0.702**, real alarms kept 98.0% (worst run 97.1%), about **4.1 of 206 real alarms moved to
P2** per pass (Bradycardia 96.9%, VT 95.0%), false alarms removed 55.9% (was 43.3%). Asystole,
V-Fib and Tachycardia keep 100%.

**After the V-Fib wave path** (honest nested, medium mode): **score 0.708**, real alarms kept 98.0%
(worst run 97.1%), about 4.1 of 206 real alarms at P2 per pass (Bradycardia 1.0, VT 3.1), false
alarms removed 56.9%. Asystole, V-Fib and Tachycardia keep 100%.

## Experiment, not adopted: "now vs earlier" features (2026-11-03)

**Idea:** compare the last 8 s with the same patient's own earlier signal (240–60 s before the
alarm), mainly to help VT. Motivated by beat widening relative to the lead's own earlier beats
(AUC 0.615) beating absolute width (0.50).

**Features tried (8):** ECG heart rate now minus before and now over before; beat shape now vs
before; beat widening now vs before; chronic noise (share of the earlier period unusable) on the
worst ECG lead and the worst pulse channel; pulse rate now over before; pulse strength now over before.
NaN when the earlier period was unusable (0–5% of alarms).

**Method:** training split only (the test set untouched), no data after the alarm, no labels as
features, no project files changed during the experiment. Current 48 features vs 48 + 8, with the
same folds in each seed; 5 seeds × 10 repeats of 5-fold CV; the full pipeline scored with the honest
nested estimate in "medium" mode.

| | Current (48) | + baseline (56) | Difference (spread over seeds) | Seeds better |
|---|---|---|---|---|
| AUC overall | 0.944 | 0.942 | −0.002 (±0.001) | 0 / 5 |
| AUC VT | 0.884 | 0.879 | −0.005 (±0.002) | 0 / 5 |
| AUC V-Fib | 0.832 | 0.842 | +0.010 (±0.017) | 4 / 5 |
| Brier (lower is better) | 0.114 | 0.117 | +0.003 (±0.000) | 0 / 5 |
| AUC inside P1 | 0.911 | 0.907 | −0.003 (±0.001) | 0 / 5 |
| Pipeline score | 0.710 | 0.709 | −0.000 (±0.008) | 2 / 5 |
| Real alarms kept | 98.1% | 98.2% | +0.1% (±0.4%) | 3 / 5 |

**Result: no gain, so not adopted.** The pipeline score did not move (well within seed noise), and
ranking quality, calibration and the ordering inside P1 got slightly worse in every seed, VT
included. The V-Fib change is noise (4 real V-Fibs). Likely reason: the model already compares with
earlier beats (widening, shape change) and with the pulse 40–16 s before, so the longer baseline adds
little, while 8 extra weak features (best single AUC 0.65 for VT) add noise on 525 alarms. This also
answers whether a separate third scorer built on these clues would help: it would not.

## P2/P3 line: 0.18, then 0.14 + protected types never P3 (team decisions, 2026-11-04)

**Step 1, before the exam: 0.18.** `P2_MIN_CONFIDENCE` went from about 0.093 (ML P(real) < 1/6,
the cost-optimal line for "a miss costs 5x") to 0.18 (ML P(real) < 0.34). In the out-of-fold figure
no real training alarm scored below 0.45, so the team chose to send more rule-demoted false alarms
to the silent list. The risk was written down at the time: the empty gap is partly by construction
(the rules were tuned on these alarms and demote no real one), and the line is the safety net for
when the rules wrongly demote a real alarm on new patients.

**What the exam showed:** exactly that risk. A real Asystole with a pacemaker (a670s) was wrongly
demoted by the rules; the ML gave it 0.25, triage score 0.136, so it went to **P3** under 0.18 (it
would have been P2 under 0.093). See `09_exam_results.md`.

**Step 2, after the exam (current):**
- **The line is now 0.14** (ML P(real) < 0.26). `ML_AGREES_FALSE_BELOW` is derived from it.
- **Protected types never reach P3:** `PROTECTED_LOWEST_PRIORITY = "P2"`. A flagged Asystole or V-Fib
  that would score below the line still vibrates at P2.
- **The rule is enforced in four places:**
  - `combiner.priority_for`
  - the `Decision` contract (a protected alarm at P3 raises an error)
  - `check_audit.py`
  - the slow 750-record test

  Their reason reads: "likely false alarm, but a protected type never goes below P2, so it still
  vibrates".

**Effect on the training alarms (out-of-fold, `scripts/plot_scores.py`):**

| | False in P2 | False in P3 | Real in P2 | Real in P3 |
|---|---|---|---|---|
| line 0.093 (original) | 142 | 38 | 2 | 0 |
| line 0.18 (sat the exam) | 44 | 136 | 2 | 0 |
| **line 0.14 + protected never P3 (now)** | **113** | **67** | 2 | 0 |

The Challenge score and the share of real alarms kept at P1 are the same in all three rows (P2 and
P3 both count as demoted), so the honest training estimate stays about 0.708. In the figure the
Asystole and V-Fib rows have no grey P3 band: their low band is shaded as P2.

**Remaining trade-off:** for the other types (Bradycardia, VT) the ML must rate a wrongly demoted
real alarm at least 0.26 likely to be real to keep it at P2 (cost-optimal: 1/6). The ML scores 2 of
the 206 real training alarms below 0.26 (16 below 0.34, 1 below 1/6).
