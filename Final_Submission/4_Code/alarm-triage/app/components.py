"""Small display pieces for the dashboard. Each takes plain data and draws one thing."""

import zlib

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from triage import config
from triage.plotting import OUTLINE, PRIORITY_COLOUR, SHORT_TYPE, alarm_grid
from triage.replay import ReplayRun, TriagedAlarm
from triage.schema import Priority

# What the nurse's device does with each priority (the extra information our system adds).
DEVICE_ACTION = {
    Priority.P1: (PRIORITY_COLOUR["P1"], "Interrupt: sound + vibrate"),
    Priority.P2: (PRIORITY_COLOUR["P2"], "Vibrate, no sound"),
    Priority.P3: (PRIORITY_COLOUR["P3"], "Silent: on the list, review when free"),
}
NO_SYSTEM = (PRIORITY_COLOUR["P1"], "ALARM")          # IBE alone: every alarm looks the same
DARK_TEXT_ON = {PRIORITY_COLOUR["P2"]}                # amber is too light for white text


def clock(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def badge(text: str, colour: str) -> str:
    ink = "#0b0b0b" if colour in DARK_TEXT_ON else "white"
    return (f"<span style='background:{colour};color:{ink};padding:2px 8px;border-radius:10px;"
            f"font-size:0.8em;font-weight:600'>{text}</span>")


def alarm_card(x: TriagedAlarm, with_system: bool, show_truth: bool, now: bool = False) -> None:
    """One alarm as it would appear on a device or the ward list."""
    a, d = x.alarm, x.decision
    colour, label = (DEVICE_ACTION[d.priority][0], d.priority.value) if with_system else NO_SYSTEM
    with st.container(border=True):
        head = f"{badge(label, colour)} &nbsp;**{a.bed_id}** · {SHORT_TYPE[a.alarm_type]} · {clock(a.fired_at)}"
        if now:
            head += " &nbsp;⬅ **now**"
        st.markdown(head, unsafe_allow_html=True)
        if with_system:
            score = f" · triage score **{d.confidence:.2f}**" if d.confidence is not None else ""
            st.caption(f"{DEVICE_ACTION[d.priority][1]}{score}. {d.reason}")
        if show_truth:
            st.caption("Answer key: " + ("**real alarm**" if a.is_true_alarm else "false alarm"))


def device(title: str, items: list[TriagedAlarm], with_system: bool, show_truth: bool) -> None:
    """A nurse's device: alarms in the order it shows them, the first one is what she/he goes to."""
    st.markdown(f"**{title}**")
    if not items:
        st.caption("No active alarms.")
    for i, x in enumerate(items):
        alarm_card(x, with_system, show_truth, now=(i == 0))


def evidence(run: ReplayRun, alarm_id: str) -> None:
    """The checks behind a decision, from the audit log."""
    events = {e.stage: e.details for e in run.events_for(alarm_id)}
    safety, rules = events.get("safety_floor", {}), events.get("rules")
    checks = (rules or {}).get("checks") or safety.get("evidence") or []
    if safety.get("status") != "evaluate":
        st.markdown(f"**Safety Floor:** {safety.get('status', '?').replace('_', ' ')}: {safety.get('reason', '')}")
    if checks:
        st.markdown("**Checks** (all must pass to move an alarm down):")
        for c in checks:
            st.markdown(f"{'✅' if c['passed'] else '❌'} {c['detail']}")
    notes = events.get("sqi", {}).get("notes", [])
    if notes:
        st.markdown("**Signal Quality notes:** " + "; ".join(notes))


def signals(x: TriagedAlarm, window_s: float = 20.0) -> None:
    """The channels in the last seconds before the alarm (grey band = the 8 s evidence window)."""
    fig = alarm_grid([x.alarm], [f"{x.alarm.bed_id} · {SHORT_TYPE[x.alarm.alarm_type]}"], window_s=window_s)
    st.pyplot(fig)
    plt.close(fig)


def score_breakdown(row: pd.Series) -> None:
    """Rules, ML and the merged triage score of one alarm, with the band it falls in."""
    rule = {"true_leaning": "keep (1.0)", "insufficient_evidence": "keep (1.0)", "locked": "locked (1.0)",
            "false_leaning": f"likely false ({config.RULE_DEMOTE_CONFIDENCE})"}.get(row.rule, "?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rules", rule)
    c2.metric("ML: P(real)", "-" if pd.isna(row.ml_probability) else f"{row.ml_probability:.2f}")
    c3.metric("Triage score → band", "-" if pd.isna(row.score) else f"{row.score:.2f} → {row.priority}")
    st.caption(f"Score = {config.RULE_WEIGHT[row.alarm_type]} × rules + "
               f"{1 - config.RULE_WEIGHT[row.alarm_type]:.1f} × ML. Bands: P1 ≥ {config.P1_MIN_CONFIDENCE}, "
               f"P2 ≥ {config.P2_MIN_CONFIDENCE:.3f}, P3 below (P3 = the ML alone would also call it false).")


def score_chart(scores: pd.DataFrame, show_truth: bool) -> None:
    """Every alarm on the 0-1 triage score, one row per type, over the shaded P3 / P2 / P1 bands.

    Colour = priority (always also written: band labels, tooltip). With the answer key, real alarms
    are triangles and false ones circles (shape, not colour).
    """
    data = scores.dropna(subset=["score"]).assign(
        type=lambda d: d.alarm_type.map(SHORT_TYPE),
        truth=lambda d: d.real.map({True: "real alarm", False: "false alarm"}),
        ml=lambda d: d.ml_probability.round(2), score2=lambda d: d.score.round(3),
        # fixed spread within each row (a dot must not jump when the clock moves)
        jitter=lambda d: d.alarm_id.map(lambda i: zlib.crc32(i.encode()) % 1000 / 1000 - 0.5))
    edges = [0.0, config.P2_MIN_CONFIDENCE, config.P1_MIN_CONFIDENCE, 1.0]
    bands = pd.DataFrame({"band": ["P3", "P2", "P1"], "lo": edges[:3], "hi": edges[1:],
                          "mid": [(a + b) / 2 for a, b in zip(edges[:3], edges[1:])]})
    colour = alt.Scale(domain=list(PRIORITY_COLOUR), range=list(PRIORITY_COLOUR.values()))
    x = alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="triage score (0 = surely false, 1 = surely real)")
    shade = alt.Chart(bands).mark_rect(opacity=0.14).encode(
        x="lo:Q", x2="hi:Q", color=alt.Color("band:N", scale=colour, legend=None))
    labels = alt.Chart(bands).mark_text(dy=-8, fontWeight="bold", baseline="bottom").encode(
        x="mid:Q", y=alt.value(0), text="band:N")
    order = [SHORT_TYPE[t] for t in config.ALARM_TYPES]
    dots = alt.Chart(data).mark_point(filled=True, size=110, stroke=OUTLINE, strokeWidth=0.8, opacity=0.95).encode(
        x=x,
        y=alt.Y("type:N", sort=order, title=None),
        yOffset=alt.YOffset("jitter:Q"),
        color=alt.Color("priority:N", scale=colour, title="priority"),
        shape=(alt.Shape("truth:N", scale=alt.Scale(domain=["false alarm", "real alarm"],
                                                    range=["circle", "triangle-up"]), title="answer key")
               if show_truth else alt.value("circle")),
        tooltip=[alt.Tooltip("bed:N"), alt.Tooltip("type:N", title="alarm"), alt.Tooltip("priority:N"),
                 alt.Tooltip("score2:Q", title="triage score"), alt.Tooltip("ml:Q", title="ML P(real)"),
                 alt.Tooltip("reason:N")] + ([alt.Tooltip("truth:N", title="answer key")] if show_truth else []),
    )
    st.altair_chart((shade + labels + dots).properties(height=320), width="stretch")
