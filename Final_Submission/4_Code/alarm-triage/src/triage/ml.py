"""Module 4 - ML Scorer: learned probability that the alarm is real (step 15).

STATUS: implemented. Design and results: docs/08_ml_design.md.

Scores the alarm's features (features.py: Signal Quality measurements, alarm type, beat shape) with
the model saved by scripts/train_ml.py (gradient-boosted trees, calibrated). How much the score
counts is set per type in config.RULE_WEIGHT (see merge.effective_weight). In the current "medium"
mode it can keep an alarm the rules would demote, and move a kept Bradycardia/VT alarm to P2 (never
P3); with config.ML_MAY_ADD_DEMOTIONS = False it could only keep alarms, never demote them.

Disabled while config.USE_ML is False. If the model is missing or broken, score() raises and the
pipeline's fail-safe gives the alarm top priority, so a failure is visible, never silent.
"""

from functools import lru_cache

import pandas as pd

from triage import config, features, training
from triage.schema import Alarm, MLScore, SQIResult


@lru_cache(maxsize=1)
def _model():
    return training.load()


def score(alarm: Alarm, sqi: SQIResult) -> MLScore:
    """Score one alarm with the ML model (no probability while USE_ML is off)."""
    if not config.USE_ML:
        return MLScore(probability=None)
    # Named columns, as in training: the model then checks the features by name, not by position.
    row = pd.DataFrame([features.extract(alarm, sqi)], columns=list(features.FEATURE_NAMES))
    return MLScore(probability=float(_model().predict_proba(row)[0, 1]))
