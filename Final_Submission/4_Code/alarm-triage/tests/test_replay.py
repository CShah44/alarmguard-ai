"""Ward replay (demo logic): reproducible, training data only, and both views show every alarm."""

import pytest

from triage import config
from triage.datasplit import records
from triage.replay import build_scenario, run_scenario
from triage.schema import Priority


@pytest.fixture(scope="module")
def run():
    return run_scenario(build_scenario(n_beds=6, n_nurses=2, n_alarms=10, duration_s=300, seed=3))


def test_same_seed_same_ward():
    a, b = build_scenario(seed=7), build_scenario(seed=7)
    assert [x.alarm_id for x in a.alarms] == [x.alarm_id for x in b.alarms]


def test_scenario_shape(run):
    sc = run.scenario
    assert len(sc.alarms) == 10 and len({a.alarm_id for a in sc.alarms}) == 10
    assert sorted(b for beds in sc.nurses.values() for b in beds) == sorted(sc.beds)   # each bed once
    assert all(type(b) is str for beds in sc.nurses.values() for b in beds)
    assert [a.fired_at for a in sc.alarms] == sorted(a.fired_at for a in sc.alarms)
    assert all(0 <= a.fired_at <= 300 and a.bed_id in sc.beds for a in sc.alarms)


def test_uses_training_records_only(run):
    train = set(records("train"))
    assert all(a.alarm_id.split("@")[0] in train for a in run.scenario.alarms)


def test_alarm_types_are_taken_in_turn(run):
    types = [a.alarm_type for a in sorted(run.scenario.alarms, key=lambda a: a.alarm_id)]
    assert set(types) == set(config.ALARM_TYPES)


def test_every_alarm_is_decided_once_with_a_full_audit(run):
    assert len(run.triaged) == 10 and not any(x.decision.fail_safe for x in run.triaged)
    for x in run.triaged:
        stages = [e.stage for e in run.events_for(x.decision.alarm_id)]
        assert stages[0] == "received" and stages[-1] == "decision"


def test_both_views_show_the_same_alarms_only_ordered_differently(run):
    for t in (0, 100, 200, 299):
        without, with_ = run.without_system(t), run.with_system(t)
        assert {x.alarm.alarm_id for x in without} == {x.alarm.alarm_id for x in with_}  # nothing silenced
        assert [x.fired_at for x in without] == sorted((x.fired_at for x in without), reverse=True)
        order = {Priority.P1: 0, Priority.P2: 1, Priority.P3: 2}
        assert [order[x.decision.priority] for x in with_] == sorted(order[x.decision.priority] for x in with_)


def test_alarms_leave_the_list_after_the_active_period(run):
    first = run.triaged[0]
    assert first in run.active_at(first.fired_at)
    assert first not in run.active_at(first.fired_at + config.ALARM_ACTIVE_S)


def test_nurse_sees_only_her_or_his_beds(run):
    for nurse, beds in run.scenario.nurses.items():
        assert all(x.alarm.bed_id in beds for x in run.nurse_view(nurse, 299))


def test_interruptions_never_more_with_the_system(run):
    for t in (0, 150, 300):
        assert run.interruptions(t, with_system=True) <= run.interruptions(t, with_system=False)


def test_scores_table_matches_the_decisions(run):
    table = run.scores()
    assert len(table) == len(run.triaged)
    for x in run.triaged:
        row = table.set_index("alarm_id").loc[x.decision.alarm_id]
        assert row.priority == x.decision.priority.value
        if row.priority != "P1":
            assert row.rule == "false_leaning" and row.score < config.P1_MIN_CONFIDENCE
    assert len(run.scores(t=0)) <= len(table)
