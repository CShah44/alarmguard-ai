"""Features for the ML Scorer: one fixed-length row of numbers per alarm.

Built from the Signal Quality result (pulse, ECG beats, channel states, VT-wave score) plus beat-shape
measurements on the usable ECG leads (signal_tools.ecg_shape) and the pulse-strength change
(signal_tools.pulse_amplitude_ratio), the last two aimed at VT. Anything that cannot be measured is
NaN, never a guessed value: the model (gradient-boosted trees) handles missing values itself, so
"no usable pulse channel" stays visibly different from "a pulse of 0".

The rule verdict is NOT a feature: the ML Scorer is meant to be an independent second opinion,
and the Weighted Merge combines the two.
"""

import numpy as np

from triage import config, signal_tools
from triage.schema import Alarm, ChannelKind, ChannelState, SQIResult

NAN = float("nan")
SHAPE_KEYS = ("widening", "shape_change", "dom_freq_hz", "low_band")


def _names() -> tuple[str, ...]:
    names = [f"type_{t}" for t in config.ALARM_TYPES]
    names += ["pulse_present", "pulse_regular", "pulse_rate", "pulse_cv", "pulse_gap",
              "resp_rhythm", "pulse_resp_gap", "pulse_channels_usable"]
    for w in config.ECG_WINDOWS_S:
        names += [f"ecg_best_rate_w{w}", f"ecg_best_quality_w{w}", f"ecg_shortest_pause_w{w}",
                  f"ecg_fastest_w{w}", f"ecg_slowest_w{w}", f"ecg_rate_spread_w{w}", f"ecg_best_cv_w{w}",
                  f"ecg_usable_w{w}", f"ecg_unrated_w{w}"]
    names += ["ecg_pulse_rate_gap"]
    names += [f"n_{s.value}" for s in ChannelState if s is not ChannelState.OK]
    for k in SHAPE_KEYS:
        names += [f"{k}_min", f"{k}_max"]
    names += ["vt_wave_min", "vt_wave_max", "pulse_amp_ratio_min", "pulse_amp_ratio_max"]
    return tuple(names)


FEATURE_NAMES = _names()


def extract(alarm: Alarm, sqi: SQIResult) -> dict[str, float]:
    """All features of one alarm, keyed by FEATURE_NAMES (NaN where not measurable)."""
    f: dict[str, float] = {f"type_{t}": float(alarm.alarm_type == t) for t in config.ALARM_TYPES}

    p = sqi.pulse
    f["pulse_present"] = float(p.channel is not None)
    f["pulse_regular"] = float(p.regular)
    f["pulse_rate"] = _num(p.rate_bpm)
    f["pulse_cv"] = _num(p.stats.cv if p.stats else None)
    f["pulse_gap"] = _num(p.stats.longest_gap_s if p.stats else None)
    f["resp_rhythm"] = _num(p.resp_rhythm_bpm)
    f["pulse_resp_gap"] = (abs(p.resp_rhythm_bpm - p.rate_bpm) / p.rate_bpm
                           if p.rate_bpm and p.resp_rhythm_bpm else NAN)
    f["pulse_channels_usable"] = float(sum(q.kind is ChannelKind.PULSATILE and q.usable
                                           for q in sqi.channels.values()))

    for w in config.ECG_WINDOWS_S:
        e = sqi.ecg(w)
        rates = [sqi.channels[n].windows[w].rate_bpm for n in e.usable_leads]
        rates = [r for r in rates if r is not None]
        best = sqi.channels[e.best_lead].windows[w] if e.best_lead else None
        f[f"ecg_best_rate_w{w}"] = _num(e.best_rate_bpm)
        f[f"ecg_best_quality_w{w}"] = _num(e.best_quality)
        f[f"ecg_shortest_pause_w{w}"] = _num(e.shortest_pause_s)
        f[f"ecg_fastest_w{w}"] = _num(e.fastest_rate_bpm)
        f[f"ecg_slowest_w{w}"] = min(rates) if rates else NAN
        f[f"ecg_rate_spread_w{w}"] = max(rates) - min(rates) if len(rates) >= 2 else NAN
        f[f"ecg_best_cv_w{w}"] = _num(best.cv if best else None)
        f[f"ecg_usable_w{w}"] = float(len(e.usable_leads))
        f[f"ecg_unrated_w{w}"] = float(len(e.unrated_leads))
    f["ecg_pulse_rate_gap"] = (abs(sqi.ecg_rate_bpm - sqi.pulse_rate_bpm)
                               if sqi.ecg_rate_bpm and sqi.pulse_rate_bpm else NAN)

    for state in ChannelState:
        if state is not ChannelState.OK:
            f[f"n_{state.value}"] = float(sum(q.state is state for q in sqi.channels.values()))

    shapes = [_shape(alarm, name) for name, q in sqi.channels.items() if q.kind is ChannelKind.ECG and q.usable]
    for k in SHAPE_KEYS:
        values = [s[k] for s in shapes if not np.isnan(s[k])]
        f[f"{k}_min"] = min(values) if values else NAN
        f[f"{k}_max"] = max(values) if values else NAN

    waves = [q.vt_wave for q in sqi.channels.values() if q.kind is ChannelKind.ECG and q.usable and q.vt_wave is not None]
    f["vt_wave_min"], f["vt_wave_max"] = (min(waves), max(waves)) if waves else (NAN, NAN)
    ratios = [q.amp_ratio for q in sqi.channels.values()
              if q.kind is ChannelKind.PULSATILE and q.usable and q.amp_ratio is not None]
    f["pulse_amp_ratio_min"], f["pulse_amp_ratio_max"] = (min(ratios), max(ratios)) if ratios else (NAN, NAN)

    assert set(f) == set(FEATURE_NAMES), "extract() and FEATURE_NAMES disagree"
    return f


def vector(alarm: Alarm, sqi: SQIResult) -> np.ndarray:
    """The features as a 1-D array in FEATURE_NAMES order (what the model takes)."""
    f = extract(alarm, sqi)
    return np.array([f[name] for name in FEATURE_NAMES], dtype=float)


def _num(value: float | None) -> float:
    return NAN if value is None else float(value)


def _shape(alarm: Alarm, lead: str) -> dict[str, float]:
    context, _ = signal_tools.fill_gaps(alarm.signals[lead][-config.DETECTION_CONTEXT_S * alarm.fs:])
    try:
        return signal_tools.ecg_shape(context, alarm.fs, window_s=max(config.ECG_WINDOWS_S))
    except Exception:  # an odd lead just gives no shape information
        return {k: NAN for k in SHAPE_KEYS}

