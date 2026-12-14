"""The scoring formulas give the right numbers on cases with known answers."""

import math

import pandas as pd
import pytest

from triage.datasplit import load_split, records
from triage.evaluation import (
    OVERALL, Counts, all_targets_met, challenge_score, count, evaluate, false_alarm_reduction,
    is_kept, sensitivity,
)


def preds(rows):
    return pd.DataFrame(rows, columns=["alarm_type", "is_true_alarm", "priority"])


# --- formulas on hand-worked counts ---------------------------------------
def test_hand_worked_example():
    c = Counts(tp=8, tn=6, fp=4, fn=2)
    assert challenge_score(c) == pytest.approx((8 + 6) / (8 + 6 + 4 + 5 * 2))   # 14/28 = 0.5
    assert sensitivity(c) == pytest.approx(0.8)
    assert false_alarm_reduction(c) == pytest.approx(0.6)


def test_perfect_predictions_score_one():
    assert challenge_score(Counts(tp=5, tn=7, fp=0, fn=0)) == 1.0


def test_empty_groups_give_nan_not_errors():
    assert math.isnan(sensitivity(Counts(tp=0, tn=3, fp=1, fn=0)))            # no real alarms
    assert math.isnan(false_alarm_reduction(Counts(tp=3, tn=0, fp=0, fn=1)))  # no false alarms


# --- what counts as demoted --------------------------------------------------
@pytest.mark.parametrize("priority,kept", [("P1", True), ("P2", False), ("P3", False)])
def test_p2_and_p3_count_as_demoted(priority, kept):
    assert is_kept(priority) is kept


def test_unknown_priority_is_rejected():
    with pytest.raises(ValueError):
        is_kept("P4")


def test_count_from_series():
    is_true = pd.Series([True, True, False, False])
    kept = pd.Series([True, False, True, False])
    assert count(is_true, kept) == Counts(tp=1, tn=1, fp=1, fn=1)


# --- report and targets --------------------------------------------------------
def test_real_alarm_at_p2_is_a_miss():
    r = evaluate(preds([("Bradycardia", True, "P2"), ("Bradycardia", True, "P1")]))
    assert r.loc["Bradycardia", "FN"] == 1 and r.loc["Bradycardia", "sensitivity"] == 0.5


def test_one_demoted_real_asystole_fails_its_target():
    r = evaluate(preds([("Asystole", True, "P1")] * 9 + [("Asystole", True, "P2")]))
    assert r.loc["Asystole", "sensitivity"] == pytest.approx(0.9)
    assert not r.loc["Asystole", "meets_target"]
    assert not all_targets_met(r)


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError):
        evaluate(pd.DataFrame({"alarm_type": ["Asystole"], "priority": ["P1"]}))


# --- dummy baselines on the real training split ---------------------------------
@pytest.fixture(scope="module")
def train_labels():
    names = records("train")
    return load_split().set_index("name").loc[names, ["alarm_type", "is_true_alarm"]].reset_index()


def test_baseline_keep_everything(train_labels):
    """No triage system: every alarm kept. 206 real + 319 false alarms in train."""
    r = evaluate(train_labels.assign(priority="P1")).loc[OVERALL]
    assert (r.TP, r.FP, r.TN, r.FN) == (206, 319, 0, 0)
    assert r.sensitivity == 1.0 and r.false_alarm_reduction == 0.0
    assert r.challenge_score == pytest.approx(206 / 525)


def test_baseline_demote_everything(train_labels):
    r = evaluate(train_labels.assign(priority="P3")).loc[OVERALL]
    assert (r.TP, r.FP, r.TN, r.FN) == (0, 0, 319, 206)
    assert r.sensitivity == 0.0 and r.false_alarm_reduction == 1.0
    assert r.challenge_score == pytest.approx(319 / (319 + 5 * 206))
