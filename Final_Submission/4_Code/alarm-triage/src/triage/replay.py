"""Multi-bed ward replay for the demo: the same alarms seen with and without the triage system.

No user interface here (that is app/dashboard.py), so the logic can be tested like any module.

    scenario = build_scenario(seed=0)        # beds, nurses, alarms on a replay clock
    run = run_scenario(scenario)             # every alarm through the real pipeline, in firing order
    run.without_system(t)                    # IBE alone: every alarm at top priority, newest first
    run.with_system(t)                       # our ranking: P1/P2/P3, protected types first
    run.nurse_view("Nurse A", t)             # one nurse's device: only her/his beds
    run.scores(t)                            # rule outcome, ML probability and triage score per alarm

Records come from the training split only (the test set stays locked). Alarms are picked in turn
by alarm type, never by label; the label is shown only if the dashboard's answer key is switched on.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from triage import config, pipeline
from triage.audit import AuditLog
from triage.combiner import ActiveAlarmsState
from triage.datasplit import records
from triage.loader import PREFIX_TO_ALARM_TYPE, load_alarm
from triage.schema import Alarm, AuditEvent, Decision, Priority


@dataclass(frozen=True)
class Scenario:
    beds: tuple[str, ...]
    nurses: dict[str, tuple[str, ...]]     # nurse -> the beds she/he covers (every bed exactly once)
    alarms: tuple[Alarm, ...]              # in firing order; alarm_id = "<record>@<bed>"
    duration_s: int

    def nurse_of(self, bed: str) -> str:
        return next(nurse for nurse, beds in self.nurses.items() if bed in beds)


@dataclass(frozen=True)
class TriagedAlarm:
    alarm: Alarm
    decision: Decision

    @property
    def fired_at(self) -> float:
        return self.alarm.fired_at


def build_scenario(n_beds: int = config.DEMO_BEDS, n_nurses: int = config.DEMO_NURSES,
                   n_alarms: int = config.DEMO_ALARMS, duration_s: int = config.DEMO_DURATION_S,
                   seed: int = 0) -> Scenario:
    """A reproducible ward: alarm types taken in turn, records, beds and firing times at random."""
    if not 1 <= n_nurses <= n_beds:
        raise ValueError("need at least one nurse and no more nurses than beds")
    rng = np.random.default_rng(seed)
    beds = tuple(f"Bed {i}" for i in range(1, n_beds + 1))
    nurses = {f"Nurse {chr(ord('A') + i)}": tuple(str(bed) for bed in chunk)
              for i, chunk in enumerate(np.array_split(np.array(beds), n_nurses))}

    by_type: dict[str, list[str]] = {t: [] for t in config.ALARM_TYPES}
    for name in records("train"):
        by_type[PREFIX_TO_ALARM_TYPE[name[0]]].append(name)
    for names in by_type.values():
        rng.shuffle(names)
    picked = [by_type[config.ALARM_TYPES[i % len(config.ALARM_TYPES)]].pop() for i in range(n_alarms)]

    times = np.sort(rng.uniform(0, duration_s, n_alarms)).round()
    alarms = []
    for name, t in zip(picked, times):
        bed = str(rng.choice(beds))
        alarms.append(load_alarm(name, bed_id=bed, fired_at=float(t),
                                 alarm_id=f"{name}@{bed.replace(' ', '').lower()}"))
    return Scenario(beds, nurses, tuple(alarms), duration_s)


@dataclass(frozen=True)
class ReplayRun:
    scenario: Scenario
    triaged: tuple[TriagedAlarm, ...]      # in firing order
    audit: AuditLog

    def active_at(self, t: float) -> list[TriagedAlarm]:
        """Alarms on the list at replay time t: fired, and not yet acknowledged."""
        return [x for x in self.triaged if x.fired_at <= t < x.fired_at + config.ALARM_ACTIVE_S]

    def without_system(self, t: float) -> list[TriagedAlarm]:
        """IBE alone: every alarm is top priority, shown newest first."""
        return sorted(self.active_at(t), key=lambda x: -x.fired_at)

    def with_system(self, t: float) -> list[TriagedAlarm]:
        """Our ranking (the Combiner's Active-Alarms State ordering)."""
        active = {x.decision.alarm_id: x for x in self.active_at(t)}
        state = ActiveAlarmsState()
        for x in active.values():
            state.add(x.decision)
        return [active[d.alarm_id] for d in state.ranked()]

    def nurse_view(self, nurse: str, t: float, with_system: bool = True) -> list[TriagedAlarm]:
        beds = self.scenario.nurses[nurse]
        view = self.with_system(t) if with_system else self.without_system(t)
        return [x for x in view if x.alarm.bed_id in beds]

    def interruptions(self, t: float, with_system: bool = True) -> int:
        """Alarms so far that interrupt the nurse: all of them without the system, P1 only with it."""
        fired = [x for x in self.triaged if x.fired_at <= t]
        return len(fired) if not with_system else sum(x.decision.priority is Priority.P1 for x in fired)

    def events_for(self, alarm_id: str) -> list[AuditEvent]:
        return [e for e in self.audit.events if e.alarm_id == alarm_id]

    def scores(self, t: float | None = None) -> pd.DataFrame:
        """One row per alarm fired by time t (all if None): the rule outcome, the ML probability and
        the triage score behind its priority, from the audit log. For the 0-to-1 chart."""
        rows = []
        for x in self.triaged:
            if t is not None and x.fired_at > t:
                continue
            events = {e.stage: e.details for e in self.events_for(x.decision.alarm_id)}
            rule = events.get("rules", {}).get("lean", "locked" if x.decision.safety_status == "locked" else None)
            rows.append({
                "alarm_id": x.decision.alarm_id, "bed": x.alarm.bed_id, "alarm_type": x.alarm.alarm_type,
                "fired_at": x.fired_at, "rule": rule, "ml_probability": events.get("ml", {}).get("probability"),
                "score": x.decision.confidence, "priority": x.decision.priority.value,
                "reason": x.decision.reason, "real": x.alarm.is_true_alarm,
            })
        return pd.DataFrame(rows, columns=["alarm_id", "bed", "alarm_type", "fired_at", "rule", "ml_probability",
                                           "score", "priority", "reason", "real"])


def run_scenario(scenario: Scenario) -> ReplayRun:
    """Send every alarm through the real pipeline, in firing order, sharing one ward state."""
    state, audit = ActiveAlarmsState(), AuditLog(None)
    triaged = tuple(TriagedAlarm(a, pipeline.triage(a, state, audit)) for a in scenario.alarms)
    return ReplayRun(scenario, triaged, audit)
