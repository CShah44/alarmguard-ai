# 02 — Data Contracts (`schema.py`)

The types passed between modules. One type per arrow in the architecture diagram.
"Confidence" means how strongly the evidence says the alarm is **real** (0–1): a probability for the
rules and the ML, and for the final `Decision` the triage score (½ rules + ½ ML, see `08_ml_design.md`).

| Type | Produced by | Key fields |
|---|---|---|
| `Alarm` | `loader.load_alarm()` only | `alarm_id` (unique per alarm instance), `alarm_type`, `signals` (channel → samples, up to the alarm only, read-only), `bed_id`, `fired_at`, `is_true_alarm` (evaluation only) |
| `BeatStats` | Signal Quality | beats on one channel in one window: `beats`, `rate_bpm`, `cv` (regularity), `longest_gap_s` (incl. up to the alarm), `quality` (ECG only) |
| `ChannelQuality` | Signal Quality | `channel`, `state` (ok / missing / flat / railed / not_assessed; `usable` = ok), `windows` (ECG: 5 s and 8 s; pulse: 8 s), `missing_fraction`, `note`, `vt_wave` (ECG only: looks like VT's rolling wave, 0–1) |
| `PulseEvidence` | Signal Quality | best pulse channel + its 8 s `BeatStats`, `resp_rhythm_bpm`; applies the "regular pulse" hurdles itself: `failed` (which hurdles), `regular` |
| `SQIResult` | Signal Quality | per-channel `ChannelQuality`, `pulse`; `ecg(window)` → `EcgSummary` (best lead, its rate and quality, shortest pause, fastest lead, over usable leads only); `ecg_rate_bpm`, `pulse_rate_bpm`, `rates_agree` |
| `SafetyDecision` | Safety Floor | `status`: evaluate / evaluate_flagged / locked, `reason`, `evidence` (the protected type's rule checks) |
| `RuleCheck` | Rule Engine | one check of a rule: `name`, `passed` (supports demotion), `detail` in plain language |
| `RuleVerdict` | Rule Engine | `lean`: true-leaning / false-leaning / insufficient, `confidence`, `checks` (every check run), `reason` |
| `MLScore` | ML Scorer | `probability` (None while ML is disabled) |
| `MergedScore` | Weighted Merge | `confidence`, `rule_weight` used, `used_ml` |
| `Decision` | Combiner (final output) | `priority` (P1/P2/P3), `reason`, `confidence`, `safety_status`, `fail_safe`, `bed_id` |
| `AuditEvent` | every stage, via Audit Log | `alarm_id`, `stage`, `details` |

## Rules the contracts enforce on creation

- **No peeking:** build alarms only with `loader.load_alarm()`, which cuts every channel at the alarm
  moment (sample 75,000). `Alarm` also rejects anything longer, as a backstop; it cannot detect a
  window that starts late, which is why `load_alarm()` must be the only entry point.
- **Well-formed signals:** all channels the same length, none empty, copied and read-only so no
  module can change what the next one sees. Missing samples (NaN) are allowed: 108 of 750 records
  contain them, and Signal Quality must handle them.
- **Known values only:** unknown alarm types or channel names are rejected.
- **Evidence only from real signals:** a channel is usable only if its state is ok, and a usable
  channel must carry every window the rules need. Pulse evidence must come from a usable PLETH/ABP
  channel and match its measurements; ECG summaries count usable leads only.
- **One definition of "regular pulse":** the hurdles (regularity, gap, rate, not interference with
  RESP) are applied inside `PulseEvidence` from config, so no module can claim a regular pulse that
  fails one. Hurdle names are plain language, ready for the nurse-facing reason.
- **Beat numbers are consistent:** rate and regularity exist exactly when there are 2+ beats; no NaN;
  the longest gap fits in its window; beat quality is reported for ECG leads only.
- **Valid ranges:** confidences, probabilities and quality scores must be between 0 and 1.
- **Consistent verdicts:** a true-leaning verdict needs confidence ≥ 0.5, false-leaning ≤ 0.5.
- **An alarm is called false only on full evidence:** a false-leaning verdict must list at least one
  check, and every check must have passed.
- **Protected types go through the Safety Floor:** a flagged `SafetyDecision` needs evidence where
  every check passed, and a `Decision` for Asystole or V-Fib/Flutter must be locked or flagged, never
  plain evaluate (so even a broken Safety Floor cannot skip the full-evidence check), and is never P3.
- **Safety:** a locked or fail-safe `Decision` must be P1 (a locked alarm's display score must sit in
  the P1 band, ≥ 0.5); an evaluated decision must carry a triage score; every decision needs a reason.
  That nothing the rules keep can fall below P1 is guaranteed by config (merge weights ≥ 0.5), except
  that in "medium" mode the ML may move a kept Bradycardia/VT alarm to P2, never P3 (`08_ml_design.md`).
- **Label is evaluation-only:** `Alarm.is_true_alarm` exists for scoring; no module may use it to decide.
- **Priorities print as plain text** (`P1`, not `Priority.P1`), so reasons and the dashboard read correctly.
