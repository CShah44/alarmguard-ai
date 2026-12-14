"""ML features: fixed shape, NaN for anything not measurable, never the label, sensible shape values."""

import dataclasses

import neurokit2 as nk
import numpy as np
import pytest

from triage import config, features, signal_tools, sqi
from triage.loader import load_alarm
from triage.schema import Alarm

FS = config.SAMPLING_RATE_HZ


@pytest.fixture(scope="module")
def real_vt():
    return load_alarm("v159l")


def test_vector_matches_the_names(real_vt):
    v = features.vector(real_vt, sqi.assess(real_vt))
    assert v.shape == (len(features.FEATURE_NAMES),) and len(set(features.FEATURE_NAMES)) == len(v)


def test_alarm_type_is_one_hot(real_vt):
    f = features.extract(real_vt, sqi.assess(real_vt))
    assert sum(f[f"type_{t}"] for t in config.ALARM_TYPES) == 1.0
    assert f["type_Ventricular_Tachycardia"] == 1.0


def test_missing_evidence_is_nan_not_zero():
    a = Alarm("x", "Asystole", {"II": np.full(30 * FS, np.nan), "PLETH": np.full(30 * FS, np.nan)})
    f = features.extract(a, sqi.assess(a))
    assert f["pulse_present"] == 0.0 and np.isnan(f["pulse_rate"]) and np.isnan(f["ecg_best_rate_w8"])
    assert np.isnan(f["widening_min"]) and f["n_missing"] == 2.0


def test_features_never_depend_on_the_label(real_vt):
    s = sqi.assess(real_vt)
    rows = [features.vector(dataclasses.replace(real_vt, is_true_alarm=label), s) for label in (True, False, None)]
    assert all(np.array_equal(rows[0], r, equal_nan=True) for r in rows[1:])




# --- signal_tools.ecg_shape on simulated beats ----------------------------------------------------
def test_shape_of_a_steady_normal_rhythm():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=70, random_state=1)
    s = signal_tools.ecg_shape(ecg)
    assert s["widening"] == pytest.approx(1.0, abs=0.3) and s["shape_change"] < 0.05


def test_beats_that_widen_in_the_last_seconds_are_noticed():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=70, random_state=1)
    widened = ecg.copy()
    widened[-8 * FS:] = np.convolve(ecg, np.hanning(25) / np.hanning(25).sum(), mode="same")[-8 * FS:]
    assert signal_tools.ecg_shape(widened)["widening"] > 1.2 > signal_tools.ecg_shape(ecg)["widening"]


def test_new_beat_shape_is_noticed():
    ecg = nk.ecg_simulate(duration=16, sampling_rate=FS, heart_rate=70, random_state=1)
    changed = ecg.copy()
    changed[-8 * FS:] = -changed[-8 * FS:]                 # beats flip in the last 8 s
    # Not an exact mirror (2.0): the detector anchors flipped beats elsewhere. A steady rhythm gives ~0.
    assert signal_tools.ecg_shape(changed)["shape_change"] > 0.3 > signal_tools.ecg_shape(ecg)["shape_change"]


def test_flat_or_short_lead_gives_nan():
    assert all(np.isnan(v) for v in signal_tools.ecg_shape(np.zeros(16 * FS)).values())
    assert all(np.isnan(v) for v in signal_tools.ecg_shape(np.ones(FS)).values())
