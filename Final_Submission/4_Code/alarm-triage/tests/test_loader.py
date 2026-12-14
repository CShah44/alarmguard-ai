"""The loader reads the dataset correctly and cuts every alarm at the alarm moment."""

import numpy as np
import pytest

from triage import config
from triage.loader import build_metadata_table, list_all_records, load_alarm, load_record


def test_metadata_counts_match_dataset():
    t = build_metadata_table()
    assert len(t) == 750
    assert t["is_true_alarm"].sum() == 294
    assert t["alarm_type"].value_counts().to_dict() == {
        "Ventricular_Tachycardia": 341,
        "Tachycardia": 140,
        "Asystole": 122,
        "Bradycardia": 89,
        "Ventricular_Flutter_Fib": 58,
    }
    assert t["channels"].nunique() == 30


def test_long_record_is_cut_at_the_alarm_moment(asystole_alarm):
    source = load_record("a103l").signals        # 82,500 samples incl. 30 s after the alarm
    assert len(source) == 82_500
    for channel, samples in asystole_alarm.signals.items():
        assert len(samples) == config.ALARM_SAMPLE_INDEX
        np.testing.assert_array_equal(samples, source[channel].to_numpy()[: config.ALARM_SAMPLE_INDEX])


@pytest.mark.slow
def test_every_alarm_is_exactly_75000_samples():
    for name in list_all_records():
        alarm = load_alarm(name)
        assert {len(v) for v in alarm.signals.values()} == {config.ALARM_SAMPLE_INDEX}, name
