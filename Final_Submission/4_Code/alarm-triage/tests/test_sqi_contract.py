"""The Signal Quality contracts (schema.py) reject inconsistent evidence.

These matter for safety: a "regular pulse" is what lets the rules demote an alarm, so the contract
must never report one that fails a hurdle, and must never draw evidence from an unusable channel.
"""

import math

import pytest

from builders import PW, W5, W8, beats, ecg_lead, evidence_from, pulse_channel, result
from triage import config
from triage.schema import (
    BeatStats, ChannelQuality, ChannelState, PulseEvidence, PulseHurdle, SQIResult,
)

# --- BeatStats --------------------------------------------------------------
@pytest.mark.parametrize("args", [
    (8, 1, 60.0, 0.1, 2.0),            # rate with a single beat
    (8, 5, None, 0.1, 2.0),            # 5 beats but no rate
    (8, 5, math.nan, 0.1, 2.0),        # NaN rate
    (8, 5, 60.0, 0.1, 9.0),            # gap longer than the window
    (8, 5, 60.0, 0.1, 0.0),            # zero gap
    (8, -1, None, None, 8.0),          # negative beat count
])
def test_beat_stats_rejects_inconsistent_values(args):
    with pytest.raises(ValueError):
        BeatStats(*args)


def test_no_beats_means_the_whole_window_is_a_gap():
    BeatStats(8, 0, None, None, 8.0)


# --- ChannelQuality ---------------------------------------------------------
def test_usable_channel_needs_every_window():
    with pytest.raises(ValueError, match="needs windows"):
        ChannelQuality("II", ChannelState.OK, {W8: beats(W8, quality=0.9)})    # 5 s window missing


def test_unusable_channel_may_have_no_measurements():
    q = ChannelQuality("PLETH", ChannelState.RAILED, note="railed")
    assert not q.usable


def test_quality_only_on_ecg():
    with pytest.raises(ValueError, match="ECG leads only"):
        ChannelQuality("PLETH", ChannelState.OK, {PW: beats(quality=0.9)})
    with pytest.raises(ValueError, match="ECG leads only"):
        ChannelQuality("II", ChannelState.OK, {W5: beats(W5), W8: beats(W8)})


def test_window_key_must_match_stats():
    with pytest.raises(ValueError):
        ChannelQuality("PLETH", ChannelState.OK, {PW: beats(window_s=5)})


# --- PulseEvidence: the "regular pulse" hurdles ------------------------------
def test_clean_pulse_is_regular():
    assert evidence_from(pulse_channel()).regular


@pytest.mark.parametrize("kw,hurdle", [
    (dict(cv=config.PULSE_MAX_CV), PulseHurdle.IRREGULAR),
    (dict(gap=config.PULSE_MAX_GAP_S), PulseHurdle.GAP),
    (dict(rate=config.PULSE_RATE_RANGE_BPM[1] + 1), PulseHurdle.RATE),
    (dict(rate=config.PULSE_RATE_RANGE_BPM[0] - 1, gap=1.2), PulseHurdle.RATE),
])
def test_each_hurdle_blocks_a_regular_pulse(kw, hurdle):
    ev = evidence_from(pulse_channel(**kw))
    assert ev.failed == (hurdle,) and not ev.regular


def test_pulse_matching_breathing_rhythm_is_interference():
    ch = pulse_channel(rate=124.0, gap=0.6)                 # like b832s
    assert evidence_from(ch, resp=120.0).failed == (PulseHurdle.INTERFERENCE,)
    assert evidence_from(ch, resp=18.0).regular             # a normal breathing rate does not interfere


def test_no_pulse_channel_is_never_regular():
    ev = PulseEvidence(None, None)
    assert ev.failed == (PulseHurdle.NO_CHANNEL,) and ev.rate_bpm is None


def test_pulse_evidence_rejects_wrong_channel_or_window():
    with pytest.raises(ValueError, match="not a pulse channel"):
        PulseEvidence("II", beats())
    with pytest.raises(ValueError, match="window"):
        PulseEvidence("PLETH", beats(window_s=5))
    with pytest.raises(ValueError):
        PulseEvidence("PLETH", None)


# --- SQIResult ----------------------------------------------------------------
def test_rejects_mismatched_channel_key():
    with pytest.raises(ValueError):
        SQIResult({"II": pulse_channel("PLETH")}, PulseEvidence(None, None))


def test_pulse_evidence_must_come_from_a_usable_channel():
    railed = ChannelQuality("PLETH", ChannelState.RAILED)
    with pytest.raises(ValueError, match="not a usable channel"):
        result(railed, pulse=PulseEvidence("PLETH", beats()))
    with pytest.raises(ValueError, match="not a usable channel"):
        result(ecg_lead("II"), pulse=PulseEvidence("ABP", beats()))         # channel not present


def test_pulse_evidence_must_match_the_channel():
    ch = pulse_channel(rate=75.0)
    with pytest.raises(ValueError, match="match"):
        result(ch, pulse=PulseEvidence("PLETH", beats(rate=60.0)))


def test_ecg_summary_uses_usable_leads_only():
    sqi = result(
        ecg_lead("II", rate=70.0, gap=1.0, quality=0.9),
        ecg_lead("V", rate=110.0, gap=0.6, quality=0.4),
        ChannelQuality("III", ChannelState.FLAT),
    )
    e = sqi.ecg(W8)
    assert e.usable_leads == ("II", "V")
    assert (e.best_lead, e.best_rate_bpm, e.best_quality) == ("II", 70.0, 0.9)
    assert e.shortest_pause_s == 0.6 and e.fastest_rate_bpm == 110.0


def test_ecg_summary_without_usable_leads_is_empty():
    e = result(ChannelQuality("II", ChannelState.MISSING)).ecg(W5)
    assert e.best_lead is None and e.shortest_pause_s is None and e.fastest_rate_bpm is None


def test_ecg_summary_rejects_unmeasured_window():
    with pytest.raises(ValueError):
        result(ecg_lead("II")).ecg(16)


def test_headline_rates_and_agreement():
    ch = pulse_channel(rate=78.0)
    sqi = result(ecg_lead("II", rate=75.0), ch, pulse=evidence_from(ch))
    assert (sqi.ecg_rate_bpm, sqi.pulse_rate_bpm, sqi.rates_agree) == (75.0, 78.0, True)
    assert result(ecg_lead("II")).rates_agree is None


@pytest.mark.parametrize("field", ["vt_wave", "vf_wave"])
def test_wave_scores_only_on_ecg(field):
    with pytest.raises(ValueError, match="ECG leads only"):
        ChannelQuality("PLETH", ChannelState.OK, {PW: beats()}, **{field: 0.3})


def test_pulse_strength_only_on_pulse_channels_and_positive():
    with pytest.raises(ValueError, match="PLETH/ABP only"):
        ChannelQuality("II", ChannelState.OK, {W5: beats(W5, quality=0.8), W8: beats(W8, quality=0.8)}, amp_ratio=0.9)
    with pytest.raises(ValueError, match="positive"):
        ChannelQuality("PLETH", ChannelState.OK, {PW: beats()}, amp_ratio=0.0)
