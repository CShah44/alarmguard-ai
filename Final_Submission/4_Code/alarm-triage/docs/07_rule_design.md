# 07 — Rule Design (step 4c deep dive)

The rules the system will use, how they were found, and how safe they are. Steps 5–8 implement
exactly this. Everything here was measured on the **training set only** (525 records) with the
prototype in `scripts/deep_dive.py`; the test set stays locked.

## Method

1. Measured per-record evidence with proper detectors (`neurokit2` ECG beats and quality, pulse peaks)
   over the last 5, 8 and 16 s before each alarm.
2. Ranked which measurements separate true from false alarms, per type (AUC).
3. Looked at every **dangerous case**: real alarms that look false.
4. Built rules with **several independent hurdles**, each with a margin from the closest real alarm,
   then stress-tested the thresholds and scored the whole set with `evaluation.py`.

## Shared evidence: "regular pulse"

A pulse counts as evidence only if **all** of these hold, on the best usable PLETH/ABP channel over
the last 8 s:

| Hurdle | Requirement | Why |
|---|---|---|
| Channel usable | not missing, not flat, not "railed" (flipping every sample) | a broken PLETH can look like a pulse; 18 training records have one, mostly real alarms |
| Regular | variation of pulse intervals < 0.15 | noise and wobble that look pulse-like are irregular (all real Asystoles ≥ 0.28) |
| No gap | longest gap, including the one up to the alarm, < 1.3 s | a stopping heart leaves a gap (all real Asystoles ≥ 1.44 s) |
| Plausible rate | 40–150 bpm (type limits below) | |
| Not interference | rhythm must not match the RESP channel's rhythm (within 8%) | b832s: a regular "pulse" at 124 bpm was interference also seen on RESP |

**Margin (corrected in step 5e):** for **Asystole**, loosening the regularity limit to 0.30 and the
gap limit to 1.5 s still demotes no real alarm (closest real Asystole with a plausible pulse: 0.28 /
1.44 s). For **VT** the margin is thinner: 7 real VTs show ECG leads and pulse all below 90 bpm, so
only the regularity hurdle keeps them (closest: 0.195 against the 0.15 limit). Loosening to 0.30 /
1.5 s would demote them. See "Verification" below.

## The rules (demote = move below P1)

| Type | Demote only if | Why this shape |
|---|---|---|
| **Asystole** (protected) | regular pulse; **or** a clean ECG lead keeps beating steadily up to the alarm (see below) | a real Asystole has no regular pulse |
| **Bradycardia** | regular pulse **≥ 60 bpm** **and** our ECG rate is not below 50 | b832s: when our own ECG agrees with the alarm, a "normal pulse" may be an artifact, so keep it |
| **Tachycardia** | **never** | 94% of these alarms are real; t418s is a real one at only 90–100 bpm, so any rate rule would demote it. Little to gain, real risk |
| **VT** | path 1: regular pulse **< 90 bpm** **and** every usable ECG lead **< 90 bpm** over the last 5 s and 8 s; **or** path 2: **no VT-like wave** on any of 2+ usable ECG leads in the last 16 s (see below) | real VTs can keep a regular pulse (perfusing VT), but those that do all show a lead above 100 bpm; 90 keeps a margin below the closest one (102–103) |
| **V-Fib/Flutter** (protected) | regular pulse **and** a clean ECG lead with regular beats (longest pause < 1.5 s, quality ≥ 0.5); **or** no V-Fib-like wave on any of 2+ usable ECG leads (see below) | real V-Fib has no regular beats on any lead (pause ≥ 2.5 s, quality ≤ 0.44) |

## Result on the training set (official scoring code)

| | Challenge score | Real alarms kept | False alarms removed |
|---|---|---|---|
| Asystole | 0.186 → **0.698** | 100% | 63% |
| Bradycardia | 0.516 → **0.758** | 100% | 50% |
| Tachycardia | 0.939 → 0.939 | 100% | 0% |
| VT | 0.259 → **0.473** | 100% | 29% |
| V-Fib/Flutter | 0.100 → **0.450** | 100% | 39% |
| **Overall** | **0.392 → 0.629** | **100%** | **39%** (124 of 319) |

## What steps 5–8 must implement

- **Signal Quality (step 5):** per ECG lead: beats, rate, longest pause, quality (`averageQRS`), over
  5 s and 8 s; per pulse channel: state (ok / missing / flat / railed), peaks, rate, regularity,
  longest gap over 8 s; the RESP rhythm for the interference check.
- **Rules (step 6):** the table above, each rule also returning which hurdles passed, for the reason text.
- **Safety Floor (step 8):** for Asystole and V-Fib/Flutter, "strong artifact evidence" means
  exactly their rule above; anything less keeps them locked.
- **Config (done in step 5a):** these thresholds replace the current placeholders (`ANALYSIS_WINDOW_S` becomes the
  5 s / 8 s windows).

## Notes from implementation (step 5)

Small deliberate changes from the prototype, all in the safe direction (they can only keep more
alarms at P1, never demote more). Step 5e checks their effect on the training numbers.

- **Longest gap counts both edges of the window:** window start → first beat as well as last beat →
  alarm. The prototype skipped the first edge, so a pulse that only *restarted* inside the window
  could look gap-free.
- **ECG summaries use usable leads only.** The prototype fell back to broken leads when no lead was
  usable.
- **Beats are detected once on the last 16 s**, then the 5 s and 8 s windows are cut from the
  result. The prototype filtered each short window separately, so beats near the window start
  could be missed. (Not necessarily the safe direction: step 5e measures it.)
- **Interference uses "within 8%" inclusively** (≤ instead of <).
- **No ECG evidence (decided in step 6):** for **VT** the ECG is the positive evidence, so "every lead
  < 90 bpm" fails if there is no usable lead, a usable lead has too few beats for a rate, or a lead
  could not be analysed. For **Bradycardia** the ECG check only guards against an artifact pulse
  (b832s); with no ECG rate nothing confirms the slow heart, so the pulse is the evidence, as for
  Asystole. (A lost ECG lead is a common cause of false Bradycardia alarms.)
- **V-Fib needs one lead that is both clean and regular** (the prototype allowed the two on different
  leads).
- **Safety Floor (step 8):** on the training set it flags 43 false Asystoles and 16 false
  V-Fib/Flutter alarms and locks all 20 real ones.
- **Step 6 result:** the Rule Engine reproduces the 5e numbers exactly on the training set (0.636,
  100% of real alarms kept, 0 records different); the stricter checks above cost nothing there.

## Verification (step 5e): the real Signal Quality module

The rules above, applied to measurements from `sqi.assess()` instead of the prototype (training set):

| | Challenge score | Real alarms kept | False alarms removed |
|---|---|---|---|
| Asystole | 0.686 | 100% | 61% |
| Bradycardia | 0.726 | 100% | 43% |
| Tachycardia | 0.939 | 100% | 0% |
| VT | 0.494 | 100% | 32% |
| V-Fib/Flutter | 0.500 | 100% | 44% |
| **Overall** | **0.636** (prototype 0.629) | **100%** (206/206) | **40%** (128 of 319) |

- **Measurements agree with the prototype:** pulse rate, gap and ECG rate/pause have a median
  difference of about 0; 81–95% of records within 5%. ECG beat quality differs most (median 0.07),
  because it is now judged against the average beat over 16 s.
- **14 records changed, all false alarms; no real alarm changed.** 4 are no longer demoted (e.g. a382s:
  pulse now measures irregular; b308s: ECG now reads under 50 bpm), 10 are newly demoted (mostly VT,
  where detecting on 16 s gives every lead a rate).
- **Robustness:** 1 channel of ~2,000 could not be analysed (a699l lead II: neurokit's quality step
  fails on 3 beats); it was set aside as unusable and the alarm used its other lead. All 750 records
  run through the pipeline without an error.
- **For step 6 to decide:** a stricter regularity limit for VT only. A limit of 0.10 instead of 0.15
  would double the margin to the closest real VT (0.195), giving up 3 of 56 VT demotions.

## VT-wave: the second VT path (added after step 15)

**Why:** 121 false VT alarms stayed at P1. Rate-based rules plateau because **our beat detector
misses VT**: in 11 real training VTs it finds no run of 5 beats above 100 bpm on any lead (VT
complexes are wide and wave-like, and a QRS detector counts only some of them). Seračkis et al.
(CinC 2015) report the same: their detector missed beats during real VT.

**The measure** (`signal_tools.vt_wave`, per lead, beat-free): in 3 s windows (step 0.5 s) over
the last 16 s, if the strongest frequency lies in 1.7–4 Hz (100–240 bpm), the share of the power
close to it and to its second harmonic; the maximum over windows. VT looks like a rolling wave and
scores high (the 11 missed real VTs score 0.51–0.87); narrow beats, normal or fast, put their power
in sharp spikes and score about 0. This is the clinical narrow- versus wide-complex distinction;
a Challenge entry (Stergiopoulos et al.) used the related "spectral purity" of the ECG for VT/VF.

**The rule:** demote a VT alarm if every usable ECG lead (at least 2) scores below 0.15, and no lead
with signal failed analysis. On the training set: AUC 0.83 among the VTs still at P1; 12 false VTs
score 0.00 on every lead; the lowest real VT scores 0.23; no alarm lies between 0.10 and 0.18, so the
line is not tuned. With 2+ leads: **+8 false VTs demoted, 0 real**; score 0.636 → **0.651**.

**One-lead behaviour (noted, not used):** allowing a single usable lead would demote 12 instead of 8
(score 0.659), but only 1 real training VT had a single usable lead (it scored 0.52, safely high), so
one-lead evidence is untested. `VT_WAVE_MIN_LEADS = 2` until more data says otherwise.

**Ideas tested and rejected** (unsafe on the training set, so not used as rules):
- *"VT shows on every lead" / the "sinus sign"*: 6 real VTs have a clean, regular, slow lead.
- *Sudden vs sustained rate*: 2 of the 4 real VTs with a fast regular pulse did not speed up.
- *Fastest 5-beat run, lead coincidence*: real and false overlap (the detector misses VT beats).
- *Circulation unchanged* (literature: real VT drops SpO2/arterial pressure, artifact does not):
  right direction (pulse amplitude ratio median 0.86 real vs 0.97 false), but 17 real VTs show no
  change (short or perfusing bursts). Combined with VT-wave it adds nothing safe (at VT-wave < 0.3
  it would demote real VT v571l). Kept as a candidate ML feature.

## Ideas taken from the Challenge winners

Read from the published code of Plesinger et al. (real-time winner, 81.39), Fallet et al.
(retrospective winner, 85.04) and Hoog Antink et al. On our training alarms the winner's own saved
answers score 0.821 but **silence 11 real alarms** (8 VT, 1 Asystole, 1 V-Fib); we silence none.

**Asystole, second path: a clean ECG lead keeps beating.** Asystole means no beat for at least 4 s.
Passes if a usable lead over the last 8 s has clean beats (quality ≥ 0.5), no gap of 2 s or more
(half the definition, counting up to the alarm), a rate of 40–150 and very regular intervals
(variation < 0.10). Quality alone does not protect: noise on a stopped heart scored up to 0.82;
regularity does (real Asystoles ≥ 0.23, the false ones caught ≤ 0.10, so the stricter 0.10 costs
nothing and widens the margin). Training: **+6 false Asystoles demoted, 0 real** (score 0.686 → 0.756).

**VT safety check: a collapsing pulse keeps the alarm.** Both VT paths also need that no pulse channel
fell below 70% of its earlier height (Plesinger's value; real VT often weakens the circulation).
Training: 4 false VTs are now kept (VT 64 → 60 demoted, no real VT affected). It costs a little score
for a safety net on unseen data.

**Overall after both: 0.651 → 0.655, all 206 real alarms at P1.**

**V-Fib/Flutter, second path: no V-Fib wave** (after Fallet et al.'s spectral-purity test). The
same beat-free measure as VT-wave (`signal_tools.rhythm_waves`, one pass for both bands), in the
V-Fib/flutter band 2.5–8 Hz (about 150–500 bpm): demote if every usable ECG lead (2+) scores below
0.15. Training: **+3 false V-Fibs demoted, 0 real**; the 4 real V-Fibs score 0.67–0.80, the 3 caught
score 0.00. Only 4 real V-Fibs, so the margin rests on few examples. Narrow fast beats score 0.38–0.43
in this band (harmonics), the safe direction. V-Fib 0.500 → 0.575; rules-only overall 0.655 → **0.661**.

**Tried and not added: Bradycardia via the ECG** (a clean, steady ECG lead at ≥ 60 bpm). Safe (the
closest real Bradycardia has irregularity 0.19 vs 0.10: detector double-counting makes beats uneven),
but the 5 false alarms it catches are already demoted by the pulse rule, so it adds nothing.

Other winner ideas not (yet) used: per-beat wide/narrow labelling by band energy (Plesinger); a rise
in ECG spectral purity at VT onset (Fallet); frequency tracking of the pulse instead of peak picking
(Fallet); detector-free beat intervals from autocorrelation (Hoog Antink); per-beat ABP quality
(jSQI). Their remaining advantage is largely that they accept missed real alarms.

## Caveats

- **Designed on the data it was scored on.** 100% sensitivity here shows the rules fit the training
  set with margin; the honest test is the locked test set at the end. Margins were chosen so the
  rules are not tuned to individual records.
- **Few examples for protected types:** 16 real Asystole and 4 real V-Fib/Flutter in training.
- **Supersedes the rough numbers in `06_data_exploration.md`.** The rough peak counting suggested 52%
  of real VTs keep a regular pulse; with proper detectors and the hurdles above it is 6.5% (4 of 62),
  and all four show an ECG lead above 100 bpm.
