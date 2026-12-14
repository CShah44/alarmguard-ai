"""Low-level signal functions, on synthetic signals where the right answer is known."""

import neurokit2 as nk
import numpy as np
import pytest

from triage import config
from triage.schema import ChannelState
from triage.signal_tools import (
    beat_stats, channel_state, dominant_rhythm, ecg_beats, fill_gaps, pulse_amplitude_ratio, pulse_peaks, rhythm_waves, vf_wave, vt_wave,
)

FS = config.SAMPLING_RATE_HZ
RNG = np.random.default_rng(0)


def seconds(s):
    return np.arange(int(s * FS)) / FS


# --- fill_gaps ----------------------------------------------------------------
def test_fill_gaps_interpolates_and_reports_share():
    filled, missing = fill_gaps(np.array([0.0, np.nan, np.nan, 3.0]))
    assert missing == 0.5 and np.allclose(filled, [0, 1, 2, 3])


def test_fill_gaps_leaves_input_untouched():
    x = np.array([1.0, np.nan, 3.0])
    fill_gaps(x)
    assert np.isnan(x[1])


def test_fill_gaps_all_missing_stays_missing():
    filled, missing = fill_gaps(np.full(5, np.nan))
    assert missing == 1.0 and np.isnan(filled).all()


# --- channel_state --------------------------------------------------------------
def test_real_waveform_is_ok():
    x = np.sin(2 * np.pi * 1.2 * seconds(8)) + 0.05 * RNG.standard_normal(8 * FS)
    assert channel_state(x) is ChannelState.OK


def test_mostly_missing_is_missing():
    x = np.sin(seconds(8))
    x[: int(0.6 * len(x))] = np.nan
    assert channel_state(x) is ChannelState.MISSING


def test_half_missing_is_still_assessed():
    x = np.sin(2 * np.pi * 1.2 * seconds(8))
    x[: len(x) // 2] = np.nan
    assert channel_state(x) is ChannelState.OK


def test_constant_is_flat():
    assert channel_state(np.full(8 * FS, 2.5)) is ChannelState.FLAT


def test_flipping_every_sample_is_railed():
    x = np.tile([0.0, 4.0], 4 * FS)                     # like the broken PLETH records
    assert channel_state(x) is ChannelState.RAILED


# --- beat_stats -------------------------------------------------------------------
def test_regular_beats():
    n = 8 * FS
    s = beat_stats(np.arange(FS // 2, n, FS), n, window_s=8)     # one beat per second
    assert s.beats == 8 and s.rate_bpm == pytest.approx(60) and s.cv == pytest.approx(0)
    assert s.longest_gap_s == pytest.approx(1.0) and s.quality is None


def test_heart_that_stopped_leaves_a_gap_at_the_end():
    n = 8 * FS
    s = beat_stats(np.arange(0, 3 * FS, FS // 2), n, window_s=8)  # beats for 3 s, then nothing
    assert s.rate_bpm == pytest.approx(120) and s.longest_gap_s == pytest.approx(5.5)


def test_gap_before_the_first_beat_counts():
    n = 8 * FS
    s = beat_stats(np.arange(4 * FS, n, FS // 2), n, window_s=8)  # nothing for 4 s, then beats
    assert s.longest_gap_s == pytest.approx(4.0)


def test_beats_before_the_window_are_ignored():
    n = 16 * FS
    s = beat_stats(np.arange(0, 8 * FS, FS // 4), n, window_s=8)  # all beats in the earlier 8 s
    assert s.beats == 0 and s.rate_bpm is None and s.longest_gap_s == pytest.approx(8.0)


def test_single_beat_has_no_rate():
    s = beat_stats(np.array([4 * FS]), 8 * FS, window_s=8)
    assert s.beats == 1 and s.rate_bpm is None and s.cv is None


def test_window_longer_than_the_signal_is_clamped():
    s = beat_stats(np.array([], int), 3 * FS, window_s=8)
    assert s.longest_gap_s == pytest.approx(3.0)


def test_quality_is_averaged_over_the_window_only():
    n = 8 * FS
    quality = np.r_[np.zeros(3 * FS), np.ones(5 * FS)]
    s = beat_stats(np.arange(0, n, FS), n, window_s=5, quality=quality)
    assert s.quality == pytest.approx(1.0)


def test_too_few_beats_cannot_vouch_for_quality():
    s = beat_stats(np.array([FS]), 8 * FS, window_s=8, quality=np.ones(8 * FS))
    assert s.quality == 0.0


# --- detectors (neurokit2) -----------------------------------------------------------
def test_ecg_beats_on_simulated_ecg():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=70, random_state=1)
    peaks, quality = ecg_beats(ecg)
    s = beat_stats(peaks, len(ecg), window_s=8, quality=quality)
    assert s.rate_bpm == pytest.approx(70, abs=5) and s.quality > config.MIN_CHANNEL_QUALITY
    assert len(quality) == len(ecg)


def test_pulse_peaks_on_simulated_pleth():
    # steady rate: the simulator's default rate drift (frequency_modulation) would move the target
    ppg = nk.ppg_simulate(duration=16, sampling_rate=FS, heart_rate=80, random_state=1,
                          frequency_modulation=0, ibi_randomness=0)
    s = beat_stats(pulse_peaks(ppg), len(ppg), window_s=8)
    assert s.rate_bpm == pytest.approx(80, abs=3) and s.cv < config.PULSE_MAX_CV
    assert s.longest_gap_s < config.PULSE_MAX_GAP_S


# --- dominant_rhythm -----------------------------------------------------------------
@pytest.mark.parametrize("per_minute", [15, 30, 120])
def test_dominant_rhythm_finds_the_rhythm(per_minute):
    x = np.sin(2 * np.pi * per_minute / 60 * seconds(16)) + 0.1 * RNG.standard_normal(16 * FS)
    resolution = 60 / config.RESP_SEGMENT_S                    # one Welch frequency bin, per minute
    assert dominant_rhythm(x) == pytest.approx(per_minute, abs=resolution)


def test_dominant_rhythm_none_without_a_signal():
    assert dominant_rhythm(np.full(16 * FS, 1.0)) is None
    assert dominant_rhythm(np.full(16 * FS, np.nan)) is None


# --- vt_wave ----------------------------------------------------------------------------------
def test_vt_wave_scores_a_rolling_wave_high():
    assert vt_wave(np.sin(2 * np.pi * 2.5 * seconds(16))) > 0.8          # 150 bpm sine: VT-like


def test_vt_wave_scores_fast_narrow_beats_near_zero():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=130, random_state=1)
    assert vt_wave(ecg) < config.VT_WAVE_MAX_FOR_NO_VT                    # narrow-complex tachycardia


def test_vt_wave_sees_a_short_burst():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=130, random_state=1)
    burst = ecg.copy()
    burst[-3 * FS:] = 2 * np.sin(2 * np.pi * 2.5 * seconds(3))           # 3 s of VT at the end
    assert vt_wave(burst) > 0.5


def test_vt_wave_of_flat_or_short_signal_is_zero():
    assert vt_wave(np.zeros(16 * FS)) == 0.0 and vt_wave(np.ones(FS)) == 0.0


# --- pulse_amplitude_ratio ------------------------------------------------------------------------
def steady_ppg(seconds_=60):
    return nk.ppg_simulate(duration=seconds_, sampling_rate=FS, heart_rate=80, random_state=1,
                           frequency_modulation=0, ibi_randomness=0, motion_amplitude=0, powerline_amplitude=0)


def test_steady_pulse_keeps_its_strength():
    assert pulse_amplitude_ratio(steady_ppg()) == pytest.approx(1.0, abs=0.15)


def test_pulse_that_weakens_at_the_end_is_noticed():
    ppg = steady_ppg()
    ppg = ppg - ppg.mean()
    ppg[-6 * FS:] *= 0.4                                    # pulse much weaker in the last seconds
    assert pulse_amplitude_ratio(ppg) < 0.6


def test_pulse_ratio_is_nan_without_a_pulse():
    assert np.isnan(pulse_amplitude_ratio(np.zeros(60 * FS)))


def test_vf_band_sees_a_fibrillation_rate_wave_the_vt_band_does_not():
    wave = np.sin(2 * np.pi * 5 * seconds(16))                             # 300 bpm
    assert vf_wave(wave) > 0.8 and vt_wave(wave) == 0.0


def test_rhythm_waves_matches_the_single_band_functions():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=150, random_state=2)
    both = rhythm_waves(ecg, {"vt": config.VT_WAVE_BAND_HZ, "vf": config.VF_WAVE_BAND_HZ})
    assert both == {"vt": vt_wave(ecg), "vf": vf_wave(ecg)}
