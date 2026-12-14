"""Shared test fixtures."""

import pytest

from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState
from triage.loader import load_alarm


@pytest.fixture(scope="session")
def tachy_alarm():
    """A non-protected alarm (Tachycardia, 5-minute record)."""
    return load_alarm("t106s")


@pytest.fixture(scope="session")
def asystole_alarm():
    """A protected alarm that is FALSE: regular pulse at 126 bpm, so the Safety Floor flags it.
    5.5-minute record: has 30 s of hindsight in the file."""
    return load_alarm("a103l")


@pytest.fixture(scope="session")
def real_asystole_alarm():
    """A protected alarm that is REAL: no regular pulse, so the Safety Floor locks it."""
    return load_alarm("a161l")


@pytest.fixture
def state():
    return ActiveAlarmsState()


@pytest.fixture
def audit():
    return AuditLog(None)  # in memory only
