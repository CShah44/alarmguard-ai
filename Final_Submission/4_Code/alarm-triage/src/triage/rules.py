"""Module 3 - Rule Engine: deterministic, explainable checks giving a verdict and confidence.

STATUS: implemented (plan step 6). Spec and evidence: docs/07_rule_design.md.

Each alarm type has a rule made of one or more paths; a path is a list of checks. An alarm is called
false (demoted) only if EVERY check of at least one path passes; anything less keeps it at top priority.

    Asystole       path 1: regular pulse
                   path 2: a clean ECG lead keeps beating steadily up to the alarm (no 2 s gap)
    Bradycardia    regular pulse, pulse >= 60 bpm, our ECG does not read below 50 bpm
    Tachycardia    never demoted
    VT             path 1: regular pulse, pulse < 90 bpm, every ECG lead < 90 bpm (last 5 s and 8 s)
                   path 2: no ECG lead (2+ usable) shows a VT-like wave in the last 16 s
                   both paths also need: the pulse did not collapse (a collapse supports real VT)
    V-Fib/Flutter  path 1: regular pulse, a clean ECG lead with regular beats
                   path 2: no ECG lead (2+ usable) shows a V-Fib/flutter wave in the last 16 s

Uses only the Signal Quality result. checks() is also used by the Safety Floor: for protected types,
"strong artifact evidence" means exactly that type's rule passes.
"""

from collections.abc import Callable

from triage import config
from triage.schema import (
    Alarm, ChannelKind, ChannelState, Lean, PulseHurdle, RuleCheck, RuleVerdict, SQIResult,
)

LONG_ECG_WINDOW_S = max(config.ECG_WINDOWS_S)


# ---------------------------------------------------------------------------
# Single checks: each returns one RuleCheck (passed = supports demoting the alarm)
# ---------------------------------------------------------------------------
def regular_pulse(sqi: SQIResult) -> RuleCheck:
    """A regular pulse on PLETH/ABP (all hurdles of schema.PulseEvidence)."""
    p = sqi.pulse
    if p.regular:
        return RuleCheck("regular_pulse", True, f"regular pulse on {p.channel} at {p.rate_bpm:.0f} bpm")
    return RuleCheck("regular_pulse", False, "no regular pulse: " + "; ".join(p.failed))


def pulse_at_least(sqi: SQIResult, bpm: float) -> RuleCheck:
    rate = sqi.pulse_rate_bpm
    if rate is None:
        return RuleCheck("pulse_rate", False, "no pulse rate")
    if rate >= bpm:
        return RuleCheck("pulse_rate", True, f"pulse at least {bpm:.0f} bpm")
    return RuleCheck("pulse_rate", False, f"pulse {rate:.0f} bpm (needs at least {bpm:.0f})")


def pulse_below(sqi: SQIResult, bpm: float) -> RuleCheck:
    rate = sqi.pulse_rate_bpm
    if rate is None:
        return RuleCheck("pulse_rate", False, "no pulse rate")
    if rate < bpm:
        return RuleCheck("pulse_rate", True, f"pulse below {bpm:.0f} bpm")
    return RuleCheck("pulse_rate", False, f"pulse {rate:.0f} bpm (needs below {bpm:.0f})")


def ecg_not_slow(sqi: SQIResult) -> RuleCheck:
    """Our own ECG does not confirm the slow rate (b832s: a "normal pulse" can be an artifact).

    With no ECG rate there is nothing that confirms the alarm, so the check passes: the pulse is
    then the evidence, as for Asystole.
    """
    limit = config.BRADY_ECG_CONFIRMS_BELOW_BPM
    rate = sqi.ecg(LONG_ECG_WINDOW_S).best_rate_bpm
    if rate is None:
        return RuleCheck("ecg_not_slow", True, "no ECG rate that confirms a slow heart")
    if rate < limit:
        return RuleCheck("ecg_not_slow", False, f"our ECG also reads a slow heart ({rate:.0f} bpm)")
    return RuleCheck("ecg_not_slow", True, f"ECG reads {rate:.0f} bpm (not below {limit})")


def every_lead_below(sqi: SQIResult, bpm: float) -> RuleCheck:
    """Every ECG lead runs below `bpm` in every ECG window. Needs real ECG evidence to pass.

    Fails if there is no usable lead, if a usable lead has too few beats for a rate (its speed is
    unknown), or if a lead with signal could not be analysed (it might be the fast one).
    """
    unanalysed = [n for n, q in sqi.channels.items()
                  if q.kind is ChannelKind.ECG and q.state is ChannelState.NOT_ASSESSED]
    if unanalysed:
        return RuleCheck("every_lead_slow", False, f"ECG lead {', '.join(unanalysed)} could not be analysed")
    fastest = 0.0
    for w in config.ECG_WINDOWS_S:
        e = sqi.ecg(w)
        if not e.usable_leads:
            return RuleCheck("every_lead_slow", False, "no usable ECG lead")
        if e.unrated_leads:
            return RuleCheck("every_lead_slow", False,
                             f"too few beats on lead {', '.join(e.unrated_leads)} to know its rate ({w} s)")
        if e.fastest_rate_bpm >= bpm:
            return RuleCheck("every_lead_slow", False,
                             f"an ECG lead runs at {e.fastest_rate_bpm:.0f} bpm ({w} s)")
        fastest = max(fastest, e.fastest_rate_bpm)
    return RuleCheck("every_lead_slow", True, f"every ECG lead below {bpm:.0f} bpm (fastest {fastest:.0f})")


def _no_wave(sqi: SQIResult, field: str, rhythm: str, limit: float, name: str) -> RuleCheck:
    """No usable ECG lead (2+ needed) shows the given rhythm's wave; a lead with signal that could not
    be analysed fails the check (it might be the one showing the rhythm)."""
    ecg = {n: q for n, q in sqi.channels.items() if q.kind is ChannelKind.ECG}
    unanalysed = [n for n, q in ecg.items() if q.state is ChannelState.NOT_ASSESSED]
    if unanalysed:
        return RuleCheck(name, False, f"ECG lead {', '.join(unanalysed)} could not be analysed")
    scored = {n: getattr(q, field) for n, q in ecg.items() if q.usable and getattr(q, field) is not None}
    if len(scored) < config.VT_WAVE_MIN_LEADS:
        return RuleCheck(name, False,
                         f"only {len(scored)} usable ECG lead(s); the {rhythm}-wave check needs {config.VT_WAVE_MIN_LEADS}")
    top = max(scored, key=scored.get)
    if scored[top] >= limit:
        return RuleCheck(name, False, f"ECG lead {top} shows a {rhythm}-like wave ({scored[top]:.2f})")
    return RuleCheck(name, True,
                     f"no ECG lead shows a {rhythm}-like wave ({len(scored)} leads, highest {scored[top]:.2f})")


def no_vt_wave(sqi: SQIResult) -> RuleCheck:
    """No usable ECG lead looks like VT's rolling wave at any moment (signal_tools.rhythm_waves).

    VT is wide and wave-like on the ECG; a VT alarm whose leads show only narrow, spiky beats is not VT.
    """
    return _no_wave(sqi, "vt_wave", "VT", config.VT_WAVE_MAX_FOR_NO_VT, "no_vt_wave")


def no_vf_wave(sqi: SQIResult) -> RuleCheck:
    """No usable ECG lead shows a V-Fib/flutter wave (150-500 bpm) at any moment in the last 16 s."""
    return _no_wave(sqi, "vf_wave", "V-Fib", config.VF_WAVE_MAX_FOR_NO_VF, "no_vf_wave")


def ecg_beats_continue(sqi: SQIResult) -> RuleCheck:
    """A clean ECG lead keeps beating regularly up to the alarm: the heart did not stop.

    Asystole = no beat for at least 4 s. Passes if a usable lead over the last 8 s has clean beats
    (quality >= MIN_CHANNEL_QUALITY), no gap of ASYSTOLE_ECG_MAX_GAP_S or more (counting up to the
    alarm), a plausible rate, and very regular intervals (ASYSTOLE_ECG_MAX_CV: noise that a detector
    counts as beats on a stopped heart is irregular).
    """
    w = LONG_ECG_WINDOW_S
    lo, hi = config.PULSE_RATE_RANGE_BPM
    good = {
        name: q.windows[w] for name, q in sqi.channels.items()
        if q.kind is ChannelKind.ECG and q.usable and q.windows[w].rate_bpm is not None
        and q.windows[w].quality >= config.MIN_CHANNEL_QUALITY
        and q.windows[w].longest_gap_s < config.ASYSTOLE_ECG_MAX_GAP_S
        and q.windows[w].cv < config.ASYSTOLE_ECG_MAX_CV
        and lo <= q.windows[w].rate_bpm <= hi
    }
    if not good:
        return RuleCheck("ecg_beats_continue", False, "no ECG lead shows clean, steady beats up to the alarm")
    name = min(good, key=lambda n: good[n].cv)
    b = good[name]
    return RuleCheck("ecg_beats_continue", True,
                     f"lead {name} shows steady beats at {b.rate_bpm:.0f} bpm up to the alarm (longest gap {b.longest_gap_s:.1f} s)")


def pulse_not_collapsed(sqi: SQIResult) -> RuleCheck:
    """No pulse channel weakened sharply just before the alarm (a collapse supports a real VT)."""
    ratios = {n: q.amp_ratio for n, q in sqi.channels.items()
              if q.kind is ChannelKind.PULSATILE and q.usable and q.amp_ratio is not None}
    weakest = min(ratios, key=ratios.get, default=None)
    if weakest is not None and ratios[weakest] < config.VT_PULSE_COLLAPSE_RATIO:
        return RuleCheck("pulse_not_collapsed", False,
                         f"pulse on {weakest} fell to {ratios[weakest]:.0%} of its earlier strength (supports real VT)")
    if weakest is None:
        return RuleCheck("pulse_not_collapsed", True, "no pulse weakening measured")
    return RuleCheck("pulse_not_collapsed", True, f"pulse kept its strength ({ratios[weakest]:.0%} of before)")


def clean_regular_lead(sqi: SQIResult) -> RuleCheck:
    """At least one ECG lead is clean AND shows regular beats: real V-Fib has none."""
    w = LONG_ECG_WINDOW_S
    good = {
        name: q.windows[w] for name, q in sqi.channels.items()
        if q.kind is ChannelKind.ECG and q.usable
        and q.windows[w].quality >= config.MIN_CHANNEL_QUALITY
        and q.windows[w].longest_gap_s < config.VF_MAX_ECG_PAUSE_S
    }
    if not good:
        return RuleCheck("clean_regular_lead", False, "no ECG lead shows clean, regular beats")
    name = min(good, key=lambda n: good[n].longest_gap_s)
    return RuleCheck("clean_regular_lead", True,
                     f"clean, regular beats on lead {name} (longest pause {good[name].longest_gap_s:.1f} s)")


# ---------------------------------------------------------------------------
# Rules per alarm type
# ---------------------------------------------------------------------------
Path = Callable[[SQIResult], list[RuleCheck]]
RULES: dict[str, list[Path]] = {
    "Asystole": [lambda s: [regular_pulse(s)], lambda s: [ecg_beats_continue(s)]],
    "Bradycardia": [lambda s: [regular_pulse(s), pulse_at_least(s, config.BRADY_MIN_PULSE_BPM), ecg_not_slow(s)]],
    "Ventricular_Tachycardia": [
        lambda s: [regular_pulse(s), pulse_below(s, config.VT_MAX_PULSE_BPM),
                   every_lead_below(s, config.VT_MAX_LEAD_RATE_BPM), pulse_not_collapsed(s)],
        lambda s: [no_vt_wave(s), pulse_not_collapsed(s)],
    ],
    "Ventricular_Flutter_Fib": [lambda s: [regular_pulse(s), clean_regular_lead(s)], lambda s: [no_vf_wave(s)]],
}
assert set(RULES) | config.NEVER_DEMOTED_TYPES == set(config.ALARM_TYPES), "every alarm type needs a rule"


def checks(alarm_type: str, sqi: SQIResult) -> tuple[RuleCheck, ...]:
    """Run the rule for one alarm type: the checks of the first path that fully passes (the alarm may
    then be demoted), or else the checks of every path (what kept it at top priority)."""
    if alarm_type in config.NEVER_DEMOTED_TYPES:
        return (RuleCheck("never_demoted", False, f"{alarm_type} alarms are never demoted automatically"),)
    paths = [tuple(path(sqi)) for path in RULES[alarm_type]]
    return next((p for p in paths if passes(p)), tuple(c for p in paths for c in p))


def passes(rule_checks: tuple[RuleCheck, ...]) -> bool:
    return bool(rule_checks) and all(c.passed for c in rule_checks)


def evaluate(alarm: Alarm, sqi: SQIResult) -> RuleVerdict:
    """Judge one alarm with its rule."""
    found = checks(alarm.alarm_type, sqi)
    if passes(found):
        return RuleVerdict(Lean.FALSE_LEANING, config.RULE_DEMOTE_CONFIDENCE, found,
                           "Likely false alarm: " + "; ".join(c.detail for c in found))
    failed = "; ".join(c.detail for c in found if not c.passed)
    ml_may_demote = not any(c.name in config.EVIDENCE_OF_REAL_CHECKS for c in found if not c.passed)
    no_pulse_to_check = (alarm.alarm_type not in config.NEVER_DEMOTED_TYPES
                         and sqi.pulse.failed == (PulseHurdle.NO_CHANNEL,))
    if no_pulse_to_check:
        return RuleVerdict(Lean.INSUFFICIENT, config.RULE_KEEP_CONFIDENCE, found,
                           "Not enough evidence to judge: " + failed, ml_may_demote)
    return RuleVerdict(Lean.TRUE_LEANING, config.RULE_KEEP_CONFIDENCE, found, "Treated as real: " + failed,
                       ml_may_demote)
