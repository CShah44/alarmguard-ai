# 06 — Data Exploration Findings

> **Superseded in part by `07_rule_design.md`.** The numbers here come from rough peak counting.
> The step 4c deep dive re-measured everything with proper detectors; use 07 for decisions.

- **Figures:** `results/figures/explore_<type>.png`, 2 true + 2 false alarms per type, last 20 s before
  the alarm (grey band = analysis window; was 16 s at the time, now 8 s). Made by `scripts/explore.py`. **Training set only.**
- **Numbers below:** a rough check over all 525 training records (simple peak counting on PLETH/ABP, not
  the real Signal Quality module). They show direction, not final performance.

## What the figures show, per type

| Type | True alarms look like | False alarms look like |
|---|---|---|
| Asystole | ECG goes flat **and** the pulse fades and stops in the last seconds | ECG noisy or with gaps, but clear beats in places, and a **steady regular pulse** throughout |
| Bradycardia | ECG and pulse slow **together** (e.g. ~40 bpm on ECG, PLETH and ABP alike) | ECG lead lost or drifting, or noise hiding beats, while the pulse runs at a normal rate |
| Tachycardia | ECG and pulse fast together | Noise or T-waves make the ECG look fast; the pulse is normal (~75–90 bpm) |
| VT | A burst of wide, abnormal beats on **both** ECG leads; the pulse may weaken, **or may continue** in a short burst | Regular narrow beats on at least one lead plus noise; regular pulse |
| V-Fib/Flutter | Chaotic oscillation on both leads, no pulse (flat ABP) | Lead artifact (jumps, drift, flat) on ECG; pulse channels often also broken |

## Findings that change the design

1. **Pulse at a normal rate is strong evidence of a false alarm, except for VT.**
   Share of each group with a regular pulse at a non-alarming rate:

   | Type | False alarms | True alarms |
   |---|---|---|
   | Asystole (pulse present) | 67% | 19% (16 s window) → **0% (last 5 s)** |
   | Bradycardia (pulse ≥ 50 bpm) | 67% | 9% |
   | Tachycardia (pulse ≤ 120 bpm) | 67% (only 6 false) | 8% |
   | VT (pulse present) | 64% | **52%** |
   | V-Fib/Flutter (pulse present) | 72% | 0% (only 4 true) |

   For VT the pulse barely separates true from false: real short VT bursts often keep a pulse.
   **VT rules must rely on ECG morphology** (wide abnormal beats on both leads), not the pulse.

2. **The analysis window should depend on the alarm type.** With 16 s, 3 of 16 real Asystole
   alarms seemed to have a pulse, because the window includes beats from before the heart stopped.
   With the last 5 s, none did, while 69% of false ones still showed a pulse. This matches the
   monitor's own definitions (Asystole = no beat for 4 s). Proposal for step 5: derive each type's
   window from its trigger definition (Asystole/V-Fib ≈ 5 s; Brady/Tachy long enough to see the
   required beats; VT a few seconds around the burst).

3. **A broken PLETH can look like a pulse.** 18 training records have a "railed" PLETH that flips
   between extremes every sample (the solid red blocks in the figures). It appears mostly in
   **true** alarms (6 Asystole, 6 Tachycardia). Signal Quality must mark it unusable, or it could be
   read as "pulse present" and demote a real alarm. 12 more records have a flat PLETH.

4. **False alarms often have one good ECG lead.** Noise usually hits one lead harder; the other
   still shows clear beats. Signal Quality should judge each lead separately and use the best one.

5. **Some false alarms will stay at P1, and that is correct.** When every channel is broken
   (e.g. f346s: ECG drift, flat PLETH, spiky ABP), there is no evidence to demote on. These stay at
   top priority by design.

## Caveats

- Small groups: 16 true Asystole and 4 true V-Fib/Flutter in training, so findings 1–2 for those
  types rest on few examples and must be re-checked by the real Signal Quality module.
- One true V-Fib example (f697l) shows a nearly flat ECG and a continuing ABP pulse in its last
  20 s, unlike textbook V-Fib. Either the event lies outside the window or the label is unusual;
  with 4 true examples we cannot tell.
- RESP channels are often clipped (flat tops) and carry little information for these alarms.
