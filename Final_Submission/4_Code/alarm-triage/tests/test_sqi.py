"""Signal Quality (sqi.assess): synthetic alarms with known answers, failure handling, known records."""

import neurokit2 as nk
import numpy as np
import pytest

from triage import config, signal_tools, sqi
from triage.loader import load_alarm
from triage.schema import Alarm, ChannelState, PulseHurdle

FS = config.SAMPLING_RATE_HZ
DURATION_S = 30


def synthetic_alarm(duration_s: int = DURATION_S, **overrides) -> Alarm:
    """A false Asystole that looks it: clean ECG at 70 bpm, steady pulse at 75 bpm, breathing at 15/min.

    Tests may build Alarms directly; only src/scripts/app are held to loader.load_alarm().
    """
    t = np.arange(duration_s * FS) / FS
    signals = {
        "II": nk.ecg_simulate(duration=duration_s, sampling_rate=FS, heart_rate=70, random_state=1),
        "PLETH": nk.ppg_simulate(duration=duration_s, sampling_rate=FS, heart_rate=75, random_state=1,
                                 frequency_modulation=0, ibi_randomness=0),
        "RESP": np.sin(2 * np.pi * 0.25 * t),
    }
    signals.update(overrides)
    return Alarm("synthetic", "Asystole", signals)


def test_clean_signals_give_a_regular_pulse_and_ecg_rate():
    r = sqi.assess(synthetic_alarm())
    assert all(q.state is ChannelState.OK for q in r.channels.values())
    assert r.pulse.regular and r.pulse.channel == "PLETH"
    assert r.pulse_rate_bpm == pytest.approx(75, abs=3)
    assert r.ecg_rate_bpm == pytest.approx(70, abs=3) and r.rates_agree
    assert r.pulse.resp_rhythm_bpm == pytest.approx(15, abs=60 / config.RESP_SEGMENT_S)
    for w in config.ECG_WINDOWS_S:
        assert r.ecg(w).best_lead == "II" and r.ecg(w).best_quality >= config.MIN_CHANNEL_QUALITY


def test_railed_pleth_is_never_pulse_evidence():
    r = sqi.assess(synthetic_alarm(PLETH=np.tile([0.0, 4.0], DURATION_S * FS // 2)))
    assert r.channels["PLETH"].state is ChannelState.RAILED
    assert r.pulse.failed == (PulseHurdle.NO_CHANNEL,)
    assert any("PLETH" in n for n in r.notes)


def test_pulse_that_stopped_is_not_regular():
    ppg = synthetic_alarm().signals["PLETH"].copy()
    ppg[-5 * FS:] = np.mean(ppg)                       # pulse disappears 5 s before the alarm
    r = sqi.assess(synthetic_alarm(PLETH=ppg))
    assert PulseHurdle.GAP in r.pulse.failed and not r.pulse.regular


def test_missing_ecg_is_unusable_and_noted():
    r = sqi.assess(synthetic_alarm(II=np.full(DURATION_S * FS, np.nan)))
    assert r.channels["II"].state is ChannelState.MISSING
    assert r.ecg(8).best_lead is None and "no usable ECG lead" in r.notes


def test_detector_error_marks_only_that_channel(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("detector failed")
    monkeypatch.setattr(signal_tools, "pulse_peaks", broken)
    r = sqi.assess(synthetic_alarm())
    assert r.channels["PLETH"].state is ChannelState.NOT_ASSESSED
    assert r.channels["II"].usable                     # the rest of the alarm is still assessed
    assert not r.pulse.regular


def test_short_alarm_does_not_crash():
    a = synthetic_alarm()
    short = Alarm("short", "Asystole", {c: s[: 3 * FS] for c, s in a.signals.items()})
    sqi.assess(short)


def test_only_the_last_seconds_matter():
    """Changing the signal well before what Signal Quality looks at must not change the result
    (beats: the detection context; pulse strength: PULSE_AMP_EARLY_S back)."""
    long_s = max(config.DETECTION_CONTEXT_S, config.PULSE_AMP_EARLY_S[0]) + 20
    base = synthetic_alarm(duration_s=long_s)
    early = {c: s.copy() for c, s in base.signals.items()}
    cut = (long_s - max(config.DETECTION_CONTEXT_S, config.PULSE_AMP_EARLY_S[0]) - 1) * FS
    for s in early.values():
        s[:cut] = 0.0
    assert sqi.assess(Alarm("e", "Asystole", early)) == sqi.assess(base)


# --- known training records (step 4c findings) ------------------------------------------
def test_b832s_pulse_is_interference():
    r = sqi.assess(load_alarm("b832s"))
    assert PulseHurdle.INTERFERENCE in r.pulse.failed


def test_a103l_false_asystole_shows_a_regular_pulse():
    r = sqi.assess(load_alarm("a103l"))
    assert r.pulse.regular


def test_v159l_real_vt_has_a_fast_lead():
    """The real VT closest to the rule's limit: some lead must stay above 90 bpm."""
    r = sqi.assess(load_alarm("v159l"))
    assert max(r.ecg(w).fastest_rate_bpm for w in config.ECG_WINDOWS_S) >= 100
