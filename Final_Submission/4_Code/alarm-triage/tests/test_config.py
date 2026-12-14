"""Settings are consistent and agree with the dataset."""

import pytest

from triage import config
from triage.loader import PREFIX_TO_ALARM_TYPE


def test_config_validates():
    config._validate()


def test_alarm_types_match_loader():
    assert set(PREFIX_TO_ALARM_TYPE.values()) == set(config.ALARM_TYPES)


def test_protected_types_are_the_agreed_two():
    assert config.PROTECTED_ALARM_TYPES == {"Asystole", "Ventricular_Flutter_Fib"}


def test_alarm_moment_is_sample_75000():
    assert config.ALARM_SAMPLE_INDEX == 75_000


def test_validation_catches_misordered_thresholds(monkeypatch):
    monkeypatch.setattr(config, "P2_MIN_CONFIDENCE", 0.9)  # above P1
    with pytest.raises(AssertionError):
        config._validate()
