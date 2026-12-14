"""Streamlit demo: a replayed ward, the nurses' devices with vs without our system.

    ./.venv/bin/streamlit run app/dashboard.py

Layout only: the scenario and both views come from triage.replay, the drawing from components.py.
"""

import json

import streamlit as st

import components as ui
from triage import config
from triage.replay import ReplayRun, build_scenario, run_scenario

st.set_page_config(page_title="ICU Alarm Triage", page_icon="🚨", layout="wide")


@st.cache_resource(show_spinner="Running the alarms through the triage pipeline...")
def get_run(seed: int, beds: int, nurses: int, alarms: int, duration: int) -> ReplayRun:
    return run_scenario(build_scenario(beds, nurses, alarms, duration, seed))


# --- sidebar: the ward -----------------------------------------------------------------------
with st.sidebar:
    st.header("Ward")
    seed = st.number_input("Scenario", min_value=0, value=0, step=1, help="Each number gives a different ward")
    beds = st.slider("Beds", 2, 16, config.DEMO_BEDS)
    nurses = st.slider("Nurses", 1, min(4, beds), min(config.DEMO_NURSES, beds))
    alarms = st.slider("Alarms", 3, 30, config.DEMO_ALARMS)
    show_truth = st.toggle("Show answer key", help="Real/false labels, for the audience only. "
                                                   "The system never sees them.")
    st.divider()
    st.markdown(f"💓 **Layer 3 heartbeat** every {config.HEARTBEAT_INTERVAL_S} s: **alive**")
    st.caption("If the heartbeat stops, IBE routes alarms unchanged (fail-open): the ward falls back "
               "to the 'without' view, never to silence.")

run = get_run(int(seed), beds, nurses, alarms, config.DEMO_DURATION_S)
times = [x.fired_at for x in run.triaged]

# --- replay clock --------------------------------------------------------------------------------
if "clock" not in st.session_state:
    st.session_state.clock = int(times[min(len(times) - 1, len(times) // 2)])


def jump(direction: int) -> None:
    now = st.session_state.clock
    later = [t for t in times if t > now] if direction > 0 else [t for t in times if t < now][::-1]
    if later:
        st.session_state.clock = int(later[0])


st.title("🚨 ICU Alarm Triage: replayed ward")
c1, c2, c3 = st.columns([1, 6, 1])
c1.button("◀ Previous alarm", on_click=jump, args=(-1,), width="stretch")
c2.slider("Replay clock (seconds)", 0, config.DEMO_DURATION_S, key="clock")
c3.button("Next alarm ▶", on_click=jump, args=(1,), width="stretch")
t = st.session_state.clock

m1, m2, m3, m4 = st.columns(4)
m1.metric("Time", ui.clock(t))
m2.metric("Alarms on the list now", len(run.active_at(t)))
without, with_ = run.interruptions(t, with_system=False), run.interruptions(t, with_system=True)
m3.metric("Interruptions so far (without → with)", f"{without} → {with_}",
          delta=f"{with_ - without}" if without else None, delta_color="inverse")
m4.metric("Moved down so far", without - with_, help="Still on the list, just lower: nothing is silenced")

tab_devices, tab_scores, tab_ward, tab_detail, tab_about = st.tabs(
    ["📱 Nurse devices", "📊 All alarms, 0 to 1", "📋 Ward list", "🔍 Alarm detail", "ℹ️ How it works"])

# --- nurse devices: the same alarms, with and without -------------------------------------------
with tab_devices:
    st.caption("Each nurse's device shows only her/his beds. Left: IBE alone, every alarm the same. "
               "Right: our system's priority, action and reason.")
    for nurse, nurse_beds in run.scenario.nurses.items():
        st.subheader(f"{nurse} · {', '.join(nurse_beds)}")
        left, right = st.columns(2)
        with left:
            ui.device("Without our system", run.nurse_view(nurse, t, with_system=False), False, show_truth)
        with right:
            ui.device("With our system", run.nurse_view(nurse, t, with_system=True), True, show_truth)

# --- every alarm on the 0-1 triage score ----------------------------------------------------------
with tab_scores:
    whole = st.toggle("Whole scenario", help="Off: only alarms fired so far (follows the replay clock)")
    scores = run.scores(None if whole else t)
    st.caption("Each dot is one alarm. The rules decide the side of 0.5 (kept → P1, likely false → below); "
               "the ML model decides how far. P3 only when the rules AND the ML both say false. "
               "Hover a dot for the bed, scores and reason.")
    if scores.empty:
        st.info("No alarms yet: move the replay clock forward.")
    else:
        ui.score_chart(scores, show_truth)
        counts = scores.priority.value_counts().reindex(["P1", "P2", "P3"], fill_value=0)
        c1, c2, c3 = st.columns(3)
        for col, band in zip((c1, c2, c3), counts.index):
            col.metric(f"{band}: {config.PRIORITY_LEVELS[band]}", int(counts[band]))
        with st.expander("Table view"):
            table = scores.sort_values("score", ascending=False)[
                ["bed", "alarm_type", "priority", "score", "ml_probability", "rule", "reason"]
                + (["real"] if show_truth else [])]
            st.dataframe(table.round(3), hide_index=True, width="stretch")

# --- whole ward ---------------------------------------------------------------------------------
with tab_ward:
    left, right = st.columns(2)
    with left:
        ui.device("Without our system (newest first)", run.without_system(t), False, show_truth)
    with right:
        ui.device("With our system (most urgent first)", run.with_system(t), True, show_truth)

# --- one alarm in detail -------------------------------------------------------------------------
with tab_detail:
    fired = [x for x in run.triaged if x.fired_at <= t] or list(run.triaged[:1])
    labels = {f"{ui.clock(x.fired_at)} · {x.alarm.bed_id} · {ui.SHORT_TYPE[x.alarm.alarm_type]} "
              f"({x.decision.priority.value})": x for x in reversed(fired)}
    x = labels[st.selectbox("Alarm", list(labels))]
    d = x.decision
    st.markdown(f"{ui.badge(d.priority.value, ui.DEVICE_ACTION[d.priority][0])} &nbsp; "
                f"**{x.alarm.bed_id}** ({run.scenario.nurse_of(x.alarm.bed_id)}) · "
                f"{ui.SHORT_TYPE[x.alarm.alarm_type]} · record `{x.alarm.alarm_id.split('@')[0]}`",
                unsafe_allow_html=True)
    st.info(d.reason)
    ui.score_breakdown(run.scores().set_index("alarm_id").loc[d.alarm_id])
    left, right = st.columns([3, 2])
    with left:
        ui.signals(x)
    with right:
        ui.evidence(run, d.alarm_id)
        if show_truth:
            st.markdown("**Answer key:** " + ("real alarm" if x.alarm.is_true_alarm else "false alarm"))
    with st.expander("Audit log for this alarm"):
        st.code("\n".join(json.dumps({"stage": e.stage, **e.details}, default=str)
                          for e in run.events_for(d.alarm_id)), language="json")

# --- explanation ----------------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**What the system does.** Every alarm from the monitors reaches our Layer 3 engine through IBE
(Layer 2). The engine checks the signals around the alarm and gives it a priority and a reason.
IBE then routes it to the assigned nurse's device. **No alarm is ever silenced:** a likely false
alarm stays on the list, lower down, with the evidence.

**Pipeline:** Signal Quality → Safety Floor → Rule Engine → Combiner → Audit Log.
- *Signal Quality*: which channels carry a real signal; beats on ECG and pulse; breathing rhythm.
- *Safety Floor*: Asystole and V-Fib/Flutter stay at top priority unless every check of their rule
  shows an artifact.
- *Rule Engine*: one rule per alarm type; an alarm is moved down only if every check passes.
- *ML Scorer*: a trained model gives each alarm a probability that it is real (a second opinion).
- *Combiner*: merges both into a **triage score from 0 to 1** and the plain-language reason; ranks the ward.

**The triage score:** score = ½ × rules + ½ × ML. The rules decide the side of 0.5, the ML the
position on it, so the ML can never move an alarm the rules keep.
- **P1 (≥ 0.5):** the rules keep it, or the Safety Floor locks it.
- **P2:** the rules call it false, but the ML is not convinced → still vibrates.
- **P3:** the rules call it false **and** the ML agrees (score below P2_LINE, i.e. ML P(real) below
  about ML_LINE) → silent list. **Asystole and V-Fib never go to P3:** at worst they vibrate (P2).

**What the nurse's device can do with the extra information**

| Priority | Device action | Shown with |
|---|---|---|
| P1 | Interrupt: sound + vibrate | reason, bed, signals |
| P2 | Vibrate, no sound | reason |
| P3 | Silent: stays on the list | reason and evidence ("regular pulse on PLETH at 72 bpm") |

**Fail-safe:** any error inside the engine gives P1. **Fail-open:** if the engine stops (no
heartbeat), IBE routes alarms as it does today.
""".replace("P2_LINE", f"{config.P2_MIN_CONFIDENCE:.2f}").replace("ML_LINE", f"{config.ML_AGREES_FALSE_BELOW:.2f}"))
