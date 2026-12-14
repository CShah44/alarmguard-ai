"""The Streamlit demo runs headless without errors, and its controls work."""

import pytest
from streamlit.testing.v1 import AppTest

from triage import config

APP = str(config.PROJECT_ROOT / "app" / "dashboard.py")


def toggle(app, label):
    return next(t for t in app.toggle if t.label == label)


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_dashboard_renders_without_errors(app):
    assert not app.exception
    assert any("Interruptions" in m.label for m in app.metric)


def test_next_alarm_moves_the_clock_and_answer_key_shows(app):
    before = app.session_state["clock"]
    next(b for b in app.button if "Next alarm" in b.label).click().run()
    assert app.session_state["clock"] > before and not app.exception
    toggle(app, "Show answer key").set_value(True).run()
    assert not app.exception
    assert any("Answer key" in str(c.value) for c in app.caption)


def test_another_ward_renders(app):
    app.number_input[0].set_value(5).run()
    assert not app.exception


def test_score_tab_shows_the_bands_for_the_whole_scenario(app):
    toggle(app, "Whole scenario").set_value(True).run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert any(l.startswith("P1") for l in labels) and any(l.startswith("P2") for l in labels)
