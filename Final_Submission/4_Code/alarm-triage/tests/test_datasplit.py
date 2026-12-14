"""The saved train/test split is complete, stratified, reproducible and locked."""

import math

import pytest

from triage import config
from triage.datasplit import load_split, make_split, records
from triage.loader import build_metadata_table


@pytest.fixture(scope="module")
def saved():
    return load_split()


def test_every_record_appears_exactly_once(saved):
    assert len(saved) == 750
    assert saved["name"].is_unique
    assert set(saved["split"]) == {"train", "test"}


def test_each_group_has_the_test_fraction(saved):
    """Every alarm type x true/false group is split ~30/70 (within one record of exact)."""
    for (atype, label), group in saved.groupby(["alarm_type", "is_true_alarm"]):
        n_test = (group["split"] == "test").sum()
        expected = config.TEST_FRACTION * len(group)
        assert math.floor(expected) - 1 <= n_test <= math.ceil(expected) + 1, (atype, label, n_test, len(group))


def test_every_group_is_present_in_both_sets(saved):
    for key, group in saved.groupby(["alarm_type", "is_true_alarm"]):
        assert set(group["split"]) == {"train", "test"}, key


def test_saved_split_is_reproducible(saved):
    regenerated = make_split(build_metadata_table())
    assert regenerated["split"].tolist() == saved["split"].tolist()


def test_seed_actually_controls_the_split():
    meta = build_metadata_table()
    assert make_split(meta, seed=1)["split"].tolist() != make_split(meta, seed=2)["split"].tolist()


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        records("test")


def test_train_and_test_are_disjoint_and_complete():
    train, test = records("train"), records("test", allow_test=True)
    assert len(train) == 525 and len(test) == 225
    assert not set(train) & set(test)


def test_unknown_split_name_is_rejected():
    with pytest.raises(ValueError):
        records("validation")
