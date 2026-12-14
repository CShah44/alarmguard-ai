"""Plotting helpers for alarms. Used by data exploration, and later by the dashboard and report.

Time is shown relative to the alarm moment: 0 s is when the alarm fired, negative is before it.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from triage import config
from triage.schema import Alarm, ChannelKind

# Priority colours, shared by the report figures and the dashboard. Status colours (severity):
# P1 critical red, P2 warning amber, P3 neutral grey (routine, not a warning). Amber is low-contrast
# on white, so priorities are always labelled in text too, and marks get a dark outline.
PRIORITY_COLOUR = {"P1": "#d03b3b", "P2": "#fab219", "P3": "#8a8984"}
OUTLINE = "#52514e"
SHORT_TYPE = {
    "Asystole": "Asystole", "Bradycardia": "Bradycardia", "Tachycardia": "Tachycardia",
    "Ventricular_Tachycardia": "V-Tach", "Ventricular_Flutter_Fib": "V-Fib/Flutter",
}

# One colour per kind of channel, so ECG / pulse / respiration are easy to tell apart.
KIND_COLOUR = {ChannelKind.ECG: "#1E88E5", ChannelKind.PULSATILE: "#D93025", ChannelKind.RESP: "#1E8E3E"}


def plot_alarm(alarm: Alarm, axes: list[Axes], window_s: float = 20.0) -> None:
    """Draw the last `window_s` seconds before the alarm, one channel per axis.

    `axes` must have at least as many entries as the alarm has channels; spare axes are hidden.
    Missing samples (NaN) show as gaps in the line.
    """
    if len(axes) < len(alarm.channels):
        raise ValueError(f"need {len(alarm.channels)} axes, got {len(axes)}")
    n = int(window_s * alarm.fs)
    t = np.arange(-n, 0) / alarm.fs

    for ax, name in zip(axes, alarm.channels):
        samples = alarm.signals[name][-n:]
        ax.plot(t, samples, lw=0.6, color=KIND_COLOUR[ChannelKind.of(name)])
        ax.axvspan(-config.PULSE_WINDOW_S, 0, color="0.92", zorder=0)   # 8 s evidence window
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(t[0], 0)
        ax.set_yticks([])
        if np.isnan(samples).all():
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="0.4")
    for ax in axes[len(alarm.channels):]:
        ax.set_visible(False)


def alarm_grid(alarms: list[Alarm], titles: list[str], window_s: float = 20.0, suptitle: str = ""):
    """Side-by-side columns, one alarm per column, channels stacked. Returns the figure."""
    rows = max(len(a.channels) for a in alarms)
    fig, grid = plt.subplots(rows, len(alarms), figsize=(4.2 * len(alarms), 1.25 * rows + 1.2),
                             squeeze=False, sharex=True)
    for col, (alarm, title) in enumerate(zip(alarms, titles)):
        column = [grid[r][col] for r in range(rows)]
        plot_alarm(alarm, column, window_s)
        column[0].set_title(title, fontsize=9)
        visible = [ax for ax in column if ax.get_visible()]
        visible[-1].set_xlabel("seconds before alarm", fontsize=8)
        visible[-1].tick_params(labelbottom=True)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def score_strip(ax: Axes, scores: "pd.DataFrame", title: str = "") -> None:
    """Every alarm as a dot on the 0-1 triage score, one row per alarm type, over the P1/P2/P3 bands.
    Protected types (Asystole, V-Fib) have no P3: their low band is shaded as P2.

    `scores` needs columns score, priority, alarm_type; with a boolean `real` column, real alarms are
    triangles and false ones circles (shape, not colour, so it survives colour blindness and print).
    """
    bands = [("P3", 0.0, config.P2_MIN_CONFIDENCE), ("P2", config.P2_MIN_CONFIDENCE, config.P1_MIN_CONFIDENCE),
             ("P1", config.P1_MIN_CONFIDENCE, 1.0)]
    for name, lo, hi in bands:
        ax.axvspan(lo, hi, color=PRIORITY_COLOUR[name], alpha=0.12, lw=0, zorder=0)
        ax.text((lo + hi) / 2, 1.01, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#0b0b0b")
    types = [t for t in config.ALARM_TYPES if t in set(scores.alarm_type)]
    rng = np.random.default_rng(0)
    has_truth = "real" in scores and scores.real.notna().all()
    for row, t in enumerate(types):
        if t in config.PROTECTED_ALARM_TYPES:            # no P3 for protected types: their low band is P2
            lowest = config.PROTECTED_LOWEST_PRIORITY
            ax.fill_between([0.0, config.P2_MIN_CONFIDENCE], row - 0.5, row + 0.5, color="white", lw=0, zorder=0.5)
            ax.fill_between([0.0, config.P2_MIN_CONFIDENCE], row - 0.5, row + 0.5,
                            color=PRIORITY_COLOUR[lowest], alpha=0.12, lw=0, zorder=0.6)
            ax.text(0.004, row - 0.42, f"never P3: lowest is {lowest}", fontsize=6.5, color="#5a5a5a",
                    va="top", zorder=4)
        group = scores[scores.alarm_type == t]
        y = row + rng.uniform(-0.28, 0.28, len(group))
        for real, marker in ((False, "o"), (True, "^")) if has_truth else ((None, "o"),):
            m = (group.real == real).to_numpy() if has_truth else np.ones(len(group), bool)
            ax.scatter(group.score[m], y[m], s=26, marker=marker, c=[PRIORITY_COLOUR[p] for p in group.priority[m]],
                       edgecolors=OUTLINE, linewidths=0.6, zorder=3)
    ax.set_yticks(range(len(types)), [SHORT_TYPE[t] for t in types], fontsize=9)
    ax.set_ylim(len(types) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("triage score (0 = surely false, 1 = surely real)", fontsize=9)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if has_truth:
        ax.scatter([], [], marker="^", c="white", edgecolors=OUTLINE, label="real alarm")
        ax.scatter([], [], marker="o", c="white", edgecolors=OUTLINE, label="false alarm")
        # In the middle of the P2 band, which demoted alarms only reach when the ML is very unsure.
        ax.legend(loc="center", bbox_to_anchor=(0.3, 0.5), fontsize=8, frameon=True, framealpha=0.9)
    if title:
        ax.set_title(title, fontsize=10, pad=18)
