"""Module 1 - Signal Quality: which channels carry a real signal, and what they show.

STATUS: implemented (plan step 5d). Spec: docs/07_rule_design.md.

For every channel:
    1. state over the evidence window (last 8 s): ok / missing / flat / railed
    2. usable ECG lead  -> beats + beat quality, summarised over the last 5 s and 8 s, and the
                           VT- and V-Fib-wave scores (does it look like that rhythm? beat-free)
       usable PLETH/ABP -> also the pulse-strength change (now vs 40-16 s before)
       usable PLETH/ABP -> pulse peaks, summarised over the last 8 s
       (detectors run on the last DETECTION_CONTEXT_S seconds, then the windows are cut out)
    3. a detector error marks only that channel NOT_ASSESSED (unusable); the alarm carries on
Then: the best pulse channel (most regular) and the RESP rhythm become the PulseEvidence, which
applies the "regular pulse" hurdles itself (schema.PulseEvidence).

Unusable channels never count as evidence, so a broken signal can only keep an alarm at P1.
"""

import numpy as np

from triage import config, signal_tools
from triage.schema import (
    Alarm, BeatStats, ChannelKind, ChannelQuality, ChannelState, PulseEvidence, SQIResult,
)

# The state is judged on the stretch of signal the rules actually use.
EVIDENCE_WINDOW_S = max(*config.ECG_WINDOWS_S, config.PULSE_WINDOW_S)

STATE_NOTES = {
    ChannelState.MISSING: "mostly missing samples",
    ChannelState.FLAT: "flat line (lead or sensor off?)",
    ChannelState.RAILED: "noise flipping every sample, not a real signal",
}


def assess(alarm: Alarm) -> SQIResult:
    """Assess signal quality for one alarm (uses only the signal before the alarm moment)."""
    channels = {name: _assess_channel(name, samples, alarm.fs) for name, samples in alarm.signals.items()}
    pulse = PulseEvidence(*_best_pulse(channels), resp_rhythm_bpm=_resp_rhythm(alarm))
    return SQIResult(channels=channels, pulse=pulse, notes=_notes(channels, pulse))


def _assess_channel(name: str, samples: np.ndarray, fs: int) -> ChannelQuality:
    kind = ChannelKind.of(name)
    evidence = samples[-EVIDENCE_WINDOW_S * fs:]
    state = signal_tools.channel_state(evidence)
    _, missing = signal_tools.fill_gaps(evidence)
    if state is not ChannelState.OK:
        return ChannelQuality(name, state, missing_fraction=missing, note=STATE_NOTES[state])
    if kind is ChannelKind.RESP:
        return ChannelQuality(name, state, missing_fraction=missing)   # used for its rhythm only

    context, _ = signal_tools.fill_gaps(samples[-config.DETECTION_CONTEXT_S * fs:])
    try:
        windows = _measure(kind, context, fs)
        waves = (signal_tools.rhythm_waves(context, {"vt": config.VT_WAVE_BAND_HZ, "vf": config.VF_WAVE_BAND_HZ}, fs)
                 if kind is ChannelKind.ECG else {"vt": None, "vf": None})
        amp_ratio = _amp_ratio(samples, fs) if kind is ChannelKind.PULSATILE else None
    except Exception as exc:  # detector failed on odd input: this channel is simply not evidence
        return ChannelQuality(name, ChannelState.NOT_ASSESSED, missing_fraction=missing,
                              note=f"could not be analysed ({type(exc).__name__})")
    note = f"{missing:.0%} missing samples filled" if missing else ""
    return ChannelQuality(name, state, windows=windows, missing_fraction=missing, note=note, vt_wave=waves["vt"],
                          vf_wave=waves["vf"], amp_ratio=amp_ratio)


def _amp_ratio(samples: np.ndarray, fs: int) -> float | None:
    """Pulse height now vs before (signal_tools.pulse_amplitude_ratio); None if not measurable."""
    ratio = signal_tools.pulse_amplitude_ratio(samples[-config.PULSE_AMP_EARLY_S[0] * fs:], fs)
    return None if np.isnan(ratio) else ratio


def _measure(kind: ChannelKind, context: np.ndarray, fs: int) -> dict[int, BeatStats]:
    """Detect beats once on the context, then summarise each window the rules use."""
    n = len(context)
    if kind is ChannelKind.ECG:
        peaks, quality = signal_tools.ecg_beats(context, fs)
        return {w: signal_tools.beat_stats(peaks, n, w, fs, quality) for w in config.ECG_WINDOWS_S}
    peaks = signal_tools.pulse_peaks(context, fs)
    return {config.PULSE_WINDOW_S: signal_tools.beat_stats(peaks, n, config.PULSE_WINDOW_S, fs)}


def _best_pulse(channels: dict[str, ChannelQuality]) -> tuple[str | None, BeatStats | None]:
    """The most regular usable PLETH/ABP channel with a measurable rate (None, None if there is none)."""
    candidates = {
        name: q.windows[config.PULSE_WINDOW_S] for name, q in channels.items()
        if q.kind is ChannelKind.PULSATILE and q.usable and q.windows[config.PULSE_WINDOW_S].cv is not None
    }
    if not candidates:
        return None, None
    best = min(sorted(candidates), key=lambda name: candidates[name].cv)
    return best, candidates[best]


def _resp_rhythm(alarm: Alarm) -> float | None:
    """Breathing-channel rhythm over the last RESP_WINDOW_S seconds, for the interference hurdle."""
    resp = [name for name in alarm.channels if ChannelKind.of(name) is ChannelKind.RESP]
    if not resp:
        return None
    return signal_tools.dominant_rhythm(alarm.signals[resp[0]][-config.RESP_WINDOW_S * alarm.fs:], alarm.fs)


def _notes(channels: dict[str, ChannelQuality], pulse: PulseEvidence) -> tuple[str, ...]:
    """Short plain-language findings, for the audit log and the dashboard."""
    notes = [f"{name}: {q.note}" for name, q in channels.items() if not q.usable]
    if not any(q.kind is ChannelKind.ECG and q.usable for q in channels.values()):
        notes.append("no usable ECG lead")
    if pulse.regular:
        notes.append(f"regular pulse on {pulse.channel} at {pulse.rate_bpm:.0f} bpm")
    else:
        notes.extend(str(h) for h in pulse.failed)
    return tuple(notes)
