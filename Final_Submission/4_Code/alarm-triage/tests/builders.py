"""Builders for hand-made Signal Quality results, shared by the contract and rule tests.

Defaults describe clean evidence: an ECG lead at 75 bpm with quality 0.8, a regular pulse at 75 bpm.
"""

from triage import config
from triage.schema import BeatStats, ChannelQuality, ChannelState, PulseEvidence, SQIResult

PW = config.PULSE_WINDOW_S
W5, W8 = config.ECG_WINDOWS_S


def beats(window_s=PW, n=10, rate=75.0, cv=0.05, gap=0.9, quality=None):
    if rate is None:                                   # too few beats for a rate
        n, cv = min(n, 1), None
    return BeatStats(window_s, n, rate, cv, min(gap, window_s), quality)


def ecg_lead(name="II", rate=75.0, gap=0.9, quality=0.8, rate5=None, state=ChannelState.OK, vt_wave=None, cv=0.05,
             vf_wave=None):
    """A usable ECG lead; `rate5` overrides the rate in the 5 s window only."""
    rates = {W5: rate if rate5 is None else rate5, W8: rate}
    return ChannelQuality(name, state, {w: beats(w, rate=rates[w], gap=gap, quality=quality, cv=cv) for w in (W5, W8)},
                          vt_wave=vt_wave, vf_wave=vf_wave)


def noisy_ecg(name="II"):
    """An ECG lead with irregular detected 'beats' (noise): not evidence of a beating heart."""
    return ecg_lead(name, cv=0.35)


def pulse_with_strength(name="PLETH", amp_ratio=1.0, **kw):
    return ChannelQuality(name, ChannelState.OK, {PW: beats(**kw)}, amp_ratio=amp_ratio)


def pulse_channel(name="PLETH", **kw):
    return ChannelQuality(name, ChannelState.OK, {PW: beats(**kw)})


def result(*channels, pulse=None, resp=None):
    chans = {c.channel: c for c in channels}
    if pulse is None:
        pulse = PulseEvidence(None, None, resp)
    return SQIResult(chans, pulse)


def evidence_from(channel, resp=None):
    return PulseEvidence(channel.channel, channel.windows[PW], resp)


def sqi_with(*ecg, pulse=None, resp=None, extra=()):
    """ECG leads + optional pulse channel (used as the pulse evidence) + other channels."""
    channels = [*ecg, *extra] + ([pulse] if pulse else [])
    return result(*channels, pulse=evidence_from(pulse, resp) if pulse else None, resp=resp)
