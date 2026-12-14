"""ML Scorer, merge tuning and their safety properties."""


import numpy as np
import pandas as pd
import pytest

from triage import config, ml, pipeline, training, tuning
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState, priority_for
from triage.merge import weighted
from triage.schema import Priority, SafetyStatus

HAS_MODEL = training.MODEL_PATH.exists()


@pytest.fixture
def ml_on(monkeypatch):
    monkeypatch.setattr(config, "USE_ML", True)
    ml._model.cache_clear()
    yield
    ml._model.cache_clear()


# --- safety properties of the merge ----------------------------------------------------------
@pytest.mark.parametrize("w", tuning.weight_grid(may_add_demotions=False))
def test_veto_only_weights_can_never_demote_an_alarm_the_rules_keep(w):
    for p in np.linspace(0, 1, 101):
        conf = weighted(config.RULE_KEEP_CONFIDENCE, p, w)
        assert priority_for(conf, SafetyStatus.EVALUATE) is Priority.P1


@pytest.mark.parametrize("alarm_type", ["Asystole", "Ventricular_Flutter_Fib", "Tachycardia"])
def test_the_ml_may_never_demote_protected_or_never_demoted_types(monkeypatch, alarm_type):
    monkeypatch.setitem(config.RULE_WEIGHT, alarm_type, 0.4)
    with pytest.raises(AssertionError, match="could demote"):
        config._validate()


@pytest.mark.parametrize("alarm_type", sorted(config.ML_DEMOTE_TYPES))
def test_an_ml_demotion_lands_at_p2_never_p3(alarm_type):
    w = config.RULE_WEIGHT[alarm_type]
    for p in np.linspace(0, 1, 101):
        conf = weighted(config.RULE_KEEP_CONFIDENCE, p, w)
        assert priority_for(conf, SafetyStatus.EVALUATE) in (Priority.P1, Priority.P2)


def test_evidence_of_a_real_alarm_blocks_ml_demotion():
    from triage.merge import effective_weight
    t, keep = "Ventricular_Tachycardia", config.RULE_KEEP_CONFIDENCE
    assert effective_weight(t, keep, ml_may_demote=False) >= config.VETO_ONLY_MIN_WEIGHT > effective_weight(t, keep)


def test_rule_demotions_keep_the_same_p3_line_in_medium_mode():
    from triage.merge import effective_weight
    for t in config.ALARM_TYPES:
        w = effective_weight(t, config.RULE_DEMOTE_CONFIDENCE)
        assert weighted(config.RULE_DEMOTE_CONFIDENCE, config.ML_AGREES_FALSE_BELOW, w) == pytest.approx(config.P2_MIN_CONFIDENCE)


def test_ml_off_gives_no_probability_and_rules_alone_decide(tachy_alarm, monkeypatch):
    from triage import merge, sqi
    from triage.schema import Lean, RuleVerdict
    monkeypatch.setattr(config, "USE_ML", False)
    score = ml.score(tachy_alarm, sqi.assess(tachy_alarm))
    assert score.probability is None
    merged = merge.combine(tachy_alarm, RuleVerdict(Lean.TRUE_LEANING, 1.0), score)
    assert merged.confidence == 1.0 and not merged.used_ml


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_ml_cannot_change_a_locked_alarm(real_asystole_alarm, ml_on, monkeypatch, p):
    from triage.schema import MLScore
    monkeypatch.setattr(ml, "score", lambda *a: MLScore(p))
    d = pipeline.triage(real_asystole_alarm, ActiveAlarmsState(), AuditLog(None))
    assert d.safety_status is SafetyStatus.LOCKED and d.priority is Priority.P1 and d.confidence >= 0.5


def test_missing_model_fails_safe(tachy_alarm, ml_on, monkeypatch):
    monkeypatch.setattr(training, "load", lambda *a: (_ for _ in ()).throw(FileNotFoundError("no model")))
    d = pipeline.triage(tachy_alarm, ActiveAlarmsState(), AuditLog(None))
    assert d.priority is Priority.P1 and d.fail_safe


@pytest.mark.skipif(not HAS_MODEL, reason="no trained model (run scripts/train_ml.py)")
def test_saved_model_scores_a_probability(asystole_alarm, ml_on):
    log = AuditLog(None)
    d = pipeline.triage(asystole_alarm, ActiveAlarmsState(), log)
    p = next(e.details["probability"] for e in log.events if e.stage == "ml")
    assert 0.0 <= p <= 1.0 and not d.fail_safe


def test_model_trained_on_other_features_is_refused(tmp_path):
    import joblib
    joblib.dump({"model": None, "features": ["something_else"]}, tmp_path / "m.joblib")
    with pytest.raises(ValueError, match="different features"):
        training.load(tmp_path / "m.joblib")


# --- tuning ----------------------------------------------------------------------------------------
def table(alarm_type, rows):
    """rows: (rule_confidence, p_real, is_true_alarm)"""
    return pd.DataFrame([{"alarm_type": alarm_type, "safety_status": "evaluate", "rule_confidence": r,
                          "p_real": p, "is_true_alarm": y} for r, p, y in rows])


def test_tuning_keeps_every_real_alarm():
    # The real alarm has a low ML score: any weight that lets the ML demote it must be rejected.
    df = table("Bradycardia", [(1.0, 0.05, True), (1.0, 0.04, False), (1.0, 0.9, True)])
    w = tuning.best_weight(df, may_add_demotions=True)
    kept = tuning.priorities(df, {"Bradycardia": w})
    assert (kept[df.is_true_alarm] == "P1").all()


def test_tuning_uses_the_ml_when_it_is_safe():
    df = table("Bradycardia", [(1.0, 0.9, True), (1.0, 0.85, True), (1.0, 0.02, False), (1.0, 0.03, False)])
    assert tuning.best_weight(df, may_add_demotions=True) < config.VETO_ONLY_MIN_WEIGHT
    assert tuning.best_weight(df, may_add_demotions=False) >= config.VETO_ONLY_MIN_WEIGHT


@pytest.mark.parametrize("alarm_type,rows", [
    ("Tachycardia", [(1.0, 0.9, True), (1.0, 0.01, False)]),     # never demoted
    ("Asystole", [(1.0, 0.9, True), (1.0, 0.01, False)]),        # protected
    ("Bradycardia", [(1.0, 0.01, False), (1.0, 0.02, False)]),   # no real alarm: no evidence it is safe
])
def test_tuning_never_lets_the_ml_demote_when_it_must_not(alarm_type, rows):
    assert tuning.best_weight(table(alarm_type, rows), may_add_demotions=True) >= config.VETO_ONLY_MIN_WEIGHT


def test_locked_alarms_stay_p1_whatever_the_weight():
    df = table("Asystole", [(np.nan, 0.0, True)]).assign(safety_status="locked")
    assert tuning.priorities(df, {"Asystole": 0.0}).iloc[0] == "P1"
