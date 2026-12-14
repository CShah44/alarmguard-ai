"""All tunable settings for the Layer 3 alarm triage engine, in one place.

Every design decision that is a number or a list lives here, not inside the modules.
Values are marked:
    FIXED   - decided (from the dataset or the agreed design); change only with good reason
    TEAM DECISION - a value the team chose deliberately (the reason is next to it)
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]      # .../codebase/alarm-triage
DATA_DIR = PROJECT_ROOT / "data"                         # link to the PhysioNet training set
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
SPLIT_PATH = RESULTS_DIR / "split.csv"                   # written by scripts/split.py
PREDICTIONS_DIR = RESULTS_DIR / "predictions"            # <split>/<run>.csv, written by scripts/run_pipeline.py
AUDIT_DIR = RESULTS_DIR / "audit"                        # <split>/<run>.jsonl, the matching audit logs
ML_DIR = RESULTS_DIR / "ml"                              # feature tables, models, reports (scripts/*_ml*)

# ---------------------------------------------------------------------------
# Dataset facts (FIXED - verified on all 750 records)
# ---------------------------------------------------------------------------
SAMPLING_RATE_HZ = 250
REALTIME_WINDOW_S = 300                                  # alarm fires at the end of this window
ALARM_SAMPLE_INDEX = SAMPLING_RATE_HZ * REALTIME_WINDOW_S  # = 75000; never read past this

ALARM_TYPES = (
    "Asystole",
    "Bradycardia",
    "Tachycardia",
    "Ventricular_Tachycardia",
    "Ventricular_Flutter_Fib",
)

ECG_CHANNELS = frozenset({"I", "II", "III", "V", "MCL", "aVR", "aVL", "aVF"})
PULSATILE_CHANNELS = frozenset({"PLETH", "ABP"})
RESP_CHANNELS = frozenset({"RESP"})

# The monitor's own trigger definitions (FIXED - from the PhysioNet 2015 Challenge description).
# The Rule Engine checks whether the evidence actually supports these.
ASYSTOLE_MIN_PAUSE_S = 4.0            # no QRS for at least 4 s
BRADY_MAX_HR_BPM = 40                 # HR below 40 bpm ...
BRADY_MIN_BEATS = 5                   # ... for 5 consecutive beats
TACHY_MIN_HR_BPM = 140                # HR above 140 bpm ...
TACHY_MIN_BEATS = 17                  # ... for 17 consecutive beats
VT_MIN_HR_BPM = 100                   # 5+ ventricular beats above 100 bpm
VT_MIN_BEATS = 5
VFIB_MIN_DURATION_S = 4.0             # fibrillatory waveform for at least 4 s

# ---------------------------------------------------------------------------
# Signal Quality (module 1) - decided in the step 4c deep dive (docs/07_rule_design.md)
# ---------------------------------------------------------------------------
ECG_WINDOWS_S = (5, 8)                # FIXED: ECG beats/rate/pause measured over the last 5 s and 8 s
PULSE_WINDOW_S = 8                    # FIXED: pulse evidence over the last 8 s (best separation, AUC 0.96)
RESP_WINDOW_S = 16                    # FIXED: RESP rhythm needs a longer window (breaths are slow)
DETECTION_CONTEXT_S = 16              # FIXED: beat detectors run on this much signal, then the windows are
                                      #        cut from the result (filters settle; no missed edge beats)

MISSING_MAX_FRACTION = 0.5            # FIXED: a channel with more missing samples than this is "missing"
RAILED_MIN_CROSSING_RATE = 0.3        # FIXED: crossings per sample above this = "railed" noise, not a signal
FLAT_MIN_SPREAD = 1e-6                # FIXED: 5-95 percentile spread below this = flat line
FLAT_MIN_STEP_RATIO = 1e-4            # FIXED: sample-to-sample variation below this share of the spread = flat
MIN_BEATS_FOR_QUALITY = 3             # FIXED: ECG beat quality needs at least this many beats to compare
RESP_BAND_HZ = (0.1, 3.5)             # FIXED: rhythm search band; reaches pulse rates on purpose (interference)
RESP_SEGMENT_S = 8                    # FIXED: Welch segment length for the RESP rhythm

# "Regular pulse" hurdles - ALL must hold for a pulse to count as evidence
PULSE_MAX_CV = 0.15                   # FIXED: variation of pulse intervals (all real Asystoles >= 0.28)
PULSE_MAX_GAP_S = 1.3                 # FIXED: longest gap incl. up to the alarm (all real Asystoles >= 1.44 s)
PULSE_RATE_RANGE_BPM = (40, 150)      # FIXED: plausible pulse rate; rules may narrow it per type
INTERFERENCE_TOLERANCE = 0.08         # FIXED: pulse rhythm within 8% of the RESP rhythm = interference

MIN_CHANNEL_QUALITY = 0.5             # FIXED: ECG quality (0-1) for a "clean" lead
HR_AGREEMENT_TOLERANCE_BPM = 10       # FIXED: ECG rate and pulse rate "agree" within this (dashboard/notes only)

# ---------------------------------------------------------------------------
# Safety Floor (module 2)
# ---------------------------------------------------------------------------
PROTECTED_ALARM_TYPES = frozenset({    # FIXED: locked at top priority unless strong artifact evidence
    "Asystole",
    "Ventricular_Flutter_Fib",
})
# "Strong artifact evidence" = the protected type's own demotion rule passes (docs/07_rule_design.md),
# not a separate score, so there is no evidence threshold to set here.

# ---------------------------------------------------------------------------
# Rule Engine (module 3) - docs/07_rule_design.md. An alarm is demoted only if EVERY check passes.
# ---------------------------------------------------------------------------
NEVER_DEMOTED_TYPES = frozenset({"Tachycardia"})   # FIXED: 94% real; any rate rule would demote real ones
BRADY_MIN_PULSE_BPM = 60              # FIXED: Brady demoted only with a regular pulse at least this fast ...
BRADY_ECG_CONFIRMS_BELOW_BPM = 50     # FIXED: ... and only if our own ECG does not read below this
VT_MAX_PULSE_BPM = 90                 # FIXED: VT demoted only with a regular pulse below this ...
VT_MAX_LEAD_RATE_BPM = 90             # FIXED: ... and every ECG lead below this (5 s and 8 s); closest real VT 102
# VT, second path: no ECG lead shows a VT-like wave. VT complexes are wide and wave-like, and a beat
# detector often misses them; their ECG power sits in one steady rhythm at VT rates. Narrow normal or
# fast beats put their power in sharp spikes instead (docs/07, "VT-wave").
VT_WAVE_BAND_HZ = (1.7, 4.0)          # FIXED: VT rates, 100-240 bpm
VT_WAVE_WINDOW_S = 3                  # FIXED: short windows, so a 5-beat burst is not diluted
VT_WAVE_STEP_S = 0.5                  # FIXED: window step over the detection context (last 16 s)
VT_WAVE_PEAK_HALF_WIDTH_HZ = 0.3      # FIXED: power within this of the rhythm (and its 2nd harmonic) counts
VT_WAVE_MAX_FOR_NO_VT = 0.15          # FIXED: below this on every lead = "no VT-like wave"; real VTs >= 0.23,
                                      #        and no training alarm falls between 0.10 and 0.18
VT_WAVE_MIN_LEADS = 2                 # FIXED (team decision): needs 2+ usable leads; only 1 real training VT
                                      #        had a single usable lead, so 1-lead evidence is untested
# V-Fib/Flutter, second path (idea from the Challenge winners, Fallet et al.): no lead shows a V-Fib wave.
VF_WAVE_BAND_HZ = (2.5, 8.0)          # FIXED: ventricular flutter/fibrillation, about 150-500 bpm
VF_WAVE_MAX_FOR_NO_VF = 0.15          # FIXED: same line as VT; real training V-Fibs >= 0.67 (only 4 of them)
# Asystole, second path (idea from the Challenge winners): a clean ECG lead keeps beating.
ASYSTOLE_ECG_MAX_GAP_S = ASYSTOLE_MIN_PAUSE_S / 2   # FIXED: no gap even half the 4 s asystole definition
ASYSTOLE_ECG_MAX_CV = 0.10            # FIXED: stricter than the pulse (protected type); noise on a stopped heart
                                      #        is irregular (real Asystoles >= 0.23), false ones <= 0.10
# VT safety check (idea from the Challenge winner): a pulse that collapses supports a real VT.
VT_PULSE_COLLAPSE_RATIO = 0.7         # FIXED (Plesinger et al.): pulse below 70% of its earlier height -> keep
VF_MAX_ECG_PAUSE_S = 1.5              # FIXED: V-Fib demoted only if a clean lead shows beats with pauses below this
                                      #        (clean = quality >= MIN_CHANNEL_QUALITY); real V-Fib >= 2.56 s

# Rule outcome the Rule Engine reports (1 = treat as real, near 0 = likely false).
RULE_DEMOTE_CONFIDENCE = 0.02         # FIXED: every check passed (0 of 128 such training alarms were real)
RULE_KEEP_CONFIDENCE = 1.0            # FIXED: any check failed -> treated as real

# ---------------------------------------------------------------------------
# Weighted Merge (modules 4-5): triage score = w * rule outcome + (1 - w) * ML probability
# ---------------------------------------------------------------------------
# The rules decide the side (kept >= 0.5, demoted < 0.5), the ML decides the position on that side.
# With w >= 0.5 a kept alarm (rule 1.0) can never fall below 0.5, so the ML cannot demote it.
USE_ML = True                          # team decision (15c): ML on (needs results/ml/model.joblib)
RULE_WEIGHT = {                         # 0.5 = equal say on the side the rules chose (design, not tuned)
    "Asystole": 0.5,
    "Bradycardia": 0.22,               # FIXED ("medium", scripts/tune_ml.py): ML may demote a kept alarm to P2
    "Tachycardia": 0.5,
    "Ventricular_Tachycardia": 0.34,   # FIXED ("medium", scripts/tune_ml.py): ML may demote a kept alarm to P2
    "Ventricular_Flutter_Fib": 0.5,
}
# Lenient "medium" (team decision): for these types only, the ML may also demote alarms the rules keep.
# Such alarms land at P2 (score >= w > P2_MIN), so they still vibrate. Weights tuned by scripts/tune_ml.py.
# A weight below 0.5 applies only to alarms the rules keep (merge.effective_weight).
ML_MAY_ADD_DEMOTIONS = True            # FIXED (team decision: "medium")
ML_DEMOTE_TYPES = frozenset({"Bradycardia", "Ventricular_Tachycardia"})   # never protected or never-demoted types
ML_MIN_SENSITIVITY = 0.96              # FIXED ("medium"): tuning keeps >= 96% of real training alarms of those types
EVIDENCE_OF_REAL_CHECKS = frozenset({"pulse_not_collapsed"})   # a failed one = evidence the alarm is real:
                                                                #  the ML may then not demote it
VETO_ONLY_MIN_WEIGHT = 0.5             # FIXED: the smallest w that keeps the property above
PULSE_AMP_EARLY_S = (40, 16)           # FIXED (ML feature): "before" = 40 to 16 s before the alarm
PULSE_AMP_LATE_S = 5                   # FIXED (ML feature): "now" = the last 5 s (real VT often weakens the pulse)

# ---------------------------------------------------------------------------
# Combiner and priority scale (modules 6-7)
# ---------------------------------------------------------------------------
PRIORITY_LEVELS = {                    # FIXED (provisional scale agreed for the demo)
    "P1": "Critical - interrupt the nurse now",
    "P2": "Attend soon",
    "P3": "Routine - review when free",
}
FAIL_SAFE_PRIORITY = "P1"              # FIXED: any error or doubt resolves to this

# Bands on the triage score (0-1):
#   P1  >= 0.5         the rules keep it (or the Safety Floor locks it)
#   P2  [P2_MIN, 0.5)  the rules call it false, but the ML is not convinced
#   P3  <  P2_MIN      the rules call it false AND the ML agrees (never for protected types, below)
# P2_MIN is a TEAM DECISION. The cost-optimal line would be ML P(real) < 1/6
# (= 1/(1 + CHALLENGE_FN_WEIGHT), score ~0.093). History: 0.18 sat the test-set exam (2026-11-04);
# a real (paced) Asystole landed at P3 there, so after the exam the team moved the line to 0.14 and
# added PROTECTED_LOWEST_PRIORITY. Trade-off: if the rules wrongly demote a real alarm, the ML must
# rate it at least ML_AGREES_FALSE_BELOW (0.26) to keep it at P2. The Challenge score does not
# change (P2 and P3 both count as demoted). Details: docs/08_ml_design.md, docs/09_exam_results.md.
P1_MIN_CONFIDENCE = 0.5                # FIXED: kept alarms score >= 0.5 (w >= 0.5)
P2_MIN_CONFIDENCE = 0.14               # TEAM DECISION (post-exam; exam ran with 0.18; cost-optimal ~0.093)
ML_AGREES_FALSE_BELOW = ((P2_MIN_CONFIDENCE - VETO_ONLY_MIN_WEIGHT * RULE_DEMOTE_CONFIDENCE)
                         / (1 - VETO_ONLY_MIN_WEIGHT))   # derived: the ML P(real) at the line, 0.26
# Protected types (Asystole, V-Fib/Flutter) never go below this, whatever the evidence: a flagged
# one that would land at P3 still vibrates at P2. TEAM DECISION (post-exam, 2026-11-04).
PROTECTED_LOWEST_PRIORITY = "P2"

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
TEST_FRACTION = 0.3                    # FIXED: held-out share, stratified by type x true/false
RANDOM_SEED = 42                       # FIXED: makes the split reproducible
CHALLENGE_FN_WEIGHT = 5                # FIXED: a missed true alarm counts 5x a false alarm

# For scoring, an alarm counts as "demoted" (predicted false) if it ends below P1.
# FIXED: strictest reading - a real alarm placed at P2 already counts as a miss.
DEMOTED_PRIORITIES = frozenset({"P2", "P3"})

# Minimum sensitivity (share of real alarms kept at P1) each alarm type must reach.
MIN_SENSITIVITY = {
    "Asystole": 1.0,                   # FIXED: protected - no real one may ever be demoted
    "Ventricular_Flutter_Fib": 1.0,    # FIXED: protected
    "Ventricular_Tachycardia": 0.95,   # FIXED: target set in step 7
    "Bradycardia": 0.90,               # FIXED: target set in step 7
    "Tachycardia": 0.90,               # FIXED: target set in step 7
}

# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
HEARTBEAT_INTERVAL_S = 5               # demo only: how often the heartbeat is shown
DEMO_BEDS = 8                          # demo default: beds in the replayed ward
DEMO_NURSES = 2                        # demo default: nurses; beds are split between them
DEMO_ALARMS = 12                       # demo default: alarms replayed
DEMO_DURATION_S = 600                  # demo default: alarms fire within this replay period
ALARM_ACTIVE_S = 180                   # demo: an alarm stays on the list this long (until "acknowledged")


def _validate() -> None:
    """Fail fast at import if settings contradict each other."""
    assert PROTECTED_ALARM_TYPES <= set(ALARM_TYPES), "protected type not a known alarm type"
    assert set(RULE_WEIGHT) == set(ALARM_TYPES), "merge weights must cover every alarm type"
    assert all(0.0 <= w <= 1.0 for w in RULE_WEIGHT.values()), "merge weights must be in [0, 1]"
    can_demote = ML_DEMOTE_TYPES if ML_MAY_ADD_DEMOTIONS else frozenset()
    assert all(w >= VETO_ONLY_MIN_WEIGHT for t, w in RULE_WEIGHT.items() if t not in can_demote), \
        "with w < 0.5 the ML could demote alarms the rules keep (only allowed for ML_DEMOTE_TYPES)"
    assert not (ML_DEMOTE_TYPES & (PROTECTED_ALARM_TYPES | NEVER_DEMOTED_TYPES)), \
        "the ML may never demote protected or never-demoted types"
    assert all(RULE_WEIGHT[t] > P2_MIN_CONFIDENCE for t in ALARM_TYPES), "an ML demotion must land at P2, not P3"
    assert 0.0 < P2_MIN_CONFIDENCE < P1_MIN_CONFIDENCE <= 1.0, "priority bands must be ordered: P2 < P1"
    assert 1 / (1 + CHALLENGE_FN_WEIGHT) <= ML_AGREES_FALSE_BELOW < 0.5, \
        "P3 needs the ML to rate the alarm more likely false than real (and not stricter than 1/6)"
    assert VETO_ONLY_MIN_WEIGHT * RULE_KEEP_CONFIDENCE >= P1_MIN_CONFIDENCE, "a kept alarm must map to P1"
    assert RULE_DEMOTE_CONFIDENCE < P2_MIN_CONFIDENCE, "rules-only mode must send demoted alarms below P2"
    assert FAIL_SAFE_PRIORITY in PRIORITY_LEVELS, "fail-safe priority must be a defined level"
    assert PROTECTED_LOWEST_PRIORITY in ("P1", "P2"), "protected types must never reach P3"
    assert NEVER_DEMOTED_TYPES <= set(ALARM_TYPES), "never-demoted type not a known alarm type"
    assert PULSE_RATE_RANGE_BPM[0] <= BRADY_MIN_PULSE_BPM and VT_MAX_PULSE_BPM <= PULSE_RATE_RANGE_BPM[1]
    for w in (*ECG_WINDOWS_S, PULSE_WINDOW_S, RESP_WINDOW_S, DETECTION_CONTEXT_S):
        assert 0 < w <= REALTIME_WINDOW_S, "analysis windows must fit in the real-time window"
    assert DETECTION_CONTEXT_S >= max(*ECG_WINDOWS_S, PULSE_WINDOW_S), "detection must cover every window"
    lo, hi = PULSE_RATE_RANGE_BPM
    assert 0 < lo < hi, "pulse rate range must be (low, high)"
    assert 0 < PULSE_MAX_CV < 1 and PULSE_MAX_GAP_S > 0 and 0 < INTERFERENCE_TOLERANCE < 1
    assert 0 < MISSING_MAX_FRACTION < 1 and 0 < RAILED_MIN_CROSSING_RATE < 1
    assert 0 < RESP_BAND_HZ[0] < RESP_BAND_HZ[1] < SAMPLING_RATE_HZ / 2, "RESP band must be below Nyquist"
    assert 0 < RESP_SEGMENT_S <= RESP_WINDOW_S and MIN_BEATS_FOR_QUALITY >= 2
    assert 0.0 < TEST_FRACTION < 1.0
    assert DEMOTED_PRIORITIES < set(PRIORITY_LEVELS), "demoted priorities must be defined levels"
    assert FAIL_SAFE_PRIORITY not in DEMOTED_PRIORITIES, "the fail-safe priority cannot count as demoted"
    assert set(MIN_SENSITIVITY) == set(ALARM_TYPES), "every alarm type needs a sensitivity target"
    assert all(0.0 <= v <= 1.0 for v in MIN_SENSITIVITY.values()), "sensitivity targets must be in [0, 1]"
    assert all(MIN_SENSITIVITY[t] == 1.0 for t in PROTECTED_ALARM_TYPES), "protected types must target 100%"
    assert not USE_ML or any(w < 1.0 for w in RULE_WEIGHT.values()), "USE_ML is on but every weight is 1.0"
    assert 1 <= DEMO_NURSES <= DEMO_BEDS and DEMO_ALARMS >= 1 and DEMO_DURATION_S > 0 and ALARM_ACTIVE_S > 0


_validate()
