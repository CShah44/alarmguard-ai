"""Data contracts passed between modules.

One type per arrow in the Layer 3 architecture diagram:

    Signal Stream + Alarm Event  ->  Alarm
    1 Signal Quality             ->  SQIResult      (ChannelQuality per channel + PulseEvidence)
    2 Safety Floor               ->  SafetyDecision
    3 Rule Engine                ->  RuleVerdict
    4 ML Scorer                  ->  MLScore
    5 Weighted Merge             ->  MergedScore
    6 Active-Alarms State        ->  holds Decision objects
    7 Combiner                   ->  Decision       (priority + reason, the final output)
    8 Audit Log                  ->  AuditEvent

Every type checks its own values when created, so a bad value fails here instead of
silently producing a wrong priority later.

No peeking: build alarms ONLY with loader.load_alarm(), which cuts every channel at the alarm
moment. The length check in Alarm is a backstop; it cannot tell where a window starts.

"Confidence" means: how strongly the evidence says the alarm is REAL (0-1). For the rules and the
ML it is a probability; the final triage score (Decision.confidence) is their weighted merge, where
the rules decide the side of 0.5 and the ML the position on it (config, "Weighted Merge").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum

import numpy as np

from triage import config


# ---------------------------------------------------------------------------
# Small helpers and enums
# ---------------------------------------------------------------------------
def _check_unit_interval(name: str, value: float | None) -> None:
    if value is not None and not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


class Priority(StrEnum):
    """Final priority shown to the nurse. Meanings are in config.PRIORITY_LEVELS."""
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"

    @property
    def description(self) -> str:
        return config.PRIORITY_LEVELS[self.value]


class ChannelKind(StrEnum):
    ECG = "ecg"
    PULSATILE = "pulsatile"   # PLETH or ABP
    RESP = "resp"

    @staticmethod
    def of(channel_name: str) -> "ChannelKind":
        if channel_name in config.ECG_CHANNELS:
            return ChannelKind.ECG
        if channel_name in config.PULSATILE_CHANNELS:
            return ChannelKind.PULSATILE
        if channel_name in config.RESP_CHANNELS:
            return ChannelKind.RESP
        raise ValueError(f"unknown channel name: {channel_name!r}")


class SafetyStatus(StrEnum):
    """Outcome of the Safety Floor."""
    EVALUATE = "evaluate"                  # not protected: normal evaluation
    EVALUATE_FLAGGED = "evaluate_flagged"  # protected, every artifact check passed: may be evaluated
    LOCKED = "locked"                      # protected, any doubt: top priority, skip evaluation


class Lean(StrEnum):
    """Direction of the Rule Engine's verdict."""
    TRUE_LEANING = "true_leaning"
    FALSE_LEANING = "false_leaning"
    INSUFFICIENT = "insufficient_evidence"


# ---------------------------------------------------------------------------
# Input: one alarm (Alarm Event + Signal Stream from Layer 2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Alarm:
    alarm_id: str                      # record name, e.g. "a103l"
    alarm_type: str                    # one of config.ALARM_TYPES
    signals: dict[str, np.ndarray]     # channel name -> samples in physical units, up to the alarm only
    fs: int = config.SAMPLING_RATE_HZ
    bed_id: str | None = None          # used by the demo for nurse assignment
    fired_at: float | None = None      # when the alarm fired (seconds, replay clock); demo ordering
    is_true_alarm: bool | None = None  # ground truth - EVALUATION ONLY, no module may decide with it
    # alarm_id must be unique per alarm instance (in the multi-bed replay, e.g. "a103l@bed3").

    def __post_init__(self) -> None:
        if self.alarm_type not in config.ALARM_TYPES:
            raise ValueError(f"unknown alarm type: {self.alarm_type!r}")
        if not self.signals:
            raise ValueError("an alarm needs at least one channel")
        if self.fs != config.SAMPLING_RATE_HZ:
            raise ValueError(f"expected {config.SAMPLING_RATE_HZ} Hz, got {self.fs}")
        lengths = {len(samples) for samples in self.signals.values()}
        if len(lengths) != 1:
            raise ValueError(f"all channels must have the same length, got {sorted(lengths)}")
        n = lengths.pop()
        if n == 0:
            raise ValueError("channels must not be empty")
        if n > config.ALARM_SAMPLE_INDEX:
            raise ValueError(
                f"channels have {n} samples; data after the alarm moment "
                f"(sample {config.ALARM_SAMPLE_INDEX}) must never reach the pipeline"
            )
        for name in self.signals:
            ChannelKind.of(name)  # raises on an unknown channel
        # Read-only copies: no module can change what the next module sees.
        frozen = {}
        for name, samples in self.signals.items():
            arr = np.array(samples, dtype=float, copy=True)
            arr.setflags(write=False)
            frozen[name] = arr
        object.__setattr__(self, "signals", frozen)

    @property
    def is_protected(self) -> bool:
        return self.alarm_type in config.PROTECTED_ALARM_TYPES

    @property
    def channels(self) -> list[str]:
        return list(self.signals)


# ---------------------------------------------------------------------------
# 1 Signal Quality
# ---------------------------------------------------------------------------
class ChannelState(StrEnum):
    """Whether a channel carries a real signal. Only OK channels may be used as evidence."""
    OK = "ok"
    MISSING = "missing"            # more than config.MISSING_MAX_FRACTION of samples are NaN
    FLAT = "flat"                  # no variation (lead off, sensor disconnected)
    RAILED = "railed"              # flips between extremes every sample: noise that can look like a pulse
    NOT_ASSESSED = "not_assessed"  # could not be analysed (e.g. an error); treated as unusable


class PulseHurdle(StrEnum):
    """Reasons a pulse does NOT count as a regular pulse (docs/07_rule_design.md).

    Values are plain language, so they can go straight into the reason the nurse sees.
    """
    NO_CHANNEL = "no usable pulse channel"
    IRREGULAR = "pulse is irregular"
    GAP = "pulse has a long gap"
    RATE = "pulse rate is implausible"
    INTERFERENCE = "pulse rhythm matches the breathing channel (interference)"


@dataclass(frozen=True)
class BeatStats:
    """Beats found on one channel in the last `window_s` seconds before the alarm."""
    window_s: int
    beats: int                         # R-peaks (ECG) or pulse peaks (PLETH/ABP)
    rate_bpm: float | None             # 60 / median beat interval; None with fewer than 2 beats
    cv: float | None                   # regularity: std / mean of beat intervals; None with fewer than 2 beats
    longest_gap_s: float               # longest beat interval, incl. last beat -> alarm (whole window if no beats)
    quality: float | None = None       # ECG only: neurokit2 'averageQRS' 0-1 (0 if too few beats to judge)

    def __post_init__(self) -> None:
        if self.window_s <= 0 or self.beats < 0:
            raise ValueError("window must be positive and the beat count non-negative")
        has_intervals = self.beats >= 2
        if (self.rate_bpm is not None) != has_intervals or (self.cv is not None) != has_intervals:
            raise ValueError("rate and regularity exist exactly when there are 2 or more beats")
        if self.rate_bpm is not None and not (math.isfinite(self.rate_bpm) and self.rate_bpm > 0):
            raise ValueError(f"rate must be a positive number, got {self.rate_bpm}")
        if self.cv is not None and not (math.isfinite(self.cv) and self.cv >= 0):
            raise ValueError(f"regularity must be a non-negative number, got {self.cv}")
        if not (0 < self.longest_gap_s <= self.window_s + 1e-9):
            raise ValueError(f"longest gap must be within the {self.window_s} s window, got {self.longest_gap_s}")
        _check_unit_interval("quality", self.quality)


# Windows each channel kind is measured over (only RESP has none: it is used for its rhythm only).
EXPECTED_WINDOWS = {
    ChannelKind.ECG: frozenset(config.ECG_WINDOWS_S),
    ChannelKind.PULSATILE: frozenset({config.PULSE_WINDOW_S}),
    ChannelKind.RESP: frozenset(),
}


@dataclass(frozen=True)
class ChannelQuality:
    channel: str
    state: ChannelState
    windows: dict[int, BeatStats] = field(default_factory=dict)   # window length (s) -> beats found
    missing_fraction: float = 0.0      # share of NaN samples (filled by interpolation before analysis)
    note: str = ""                     # short human-readable finding, e.g. "flat line"
    vt_wave: float | None = None       # ECG only: how much the lead looks like VT's rolling wave (0-1)
    vf_wave: float | None = None       # ECG only: how much the lead looks like a V-Fib/flutter wave (0-1)
    amp_ratio: float | None = None     # PLETH/ABP only: pulse height now / before (below 1 = weaker)

    def __post_init__(self) -> None:
        kind = ChannelKind.of(self.channel)
        _check_unit_interval("missing_fraction", self.missing_fraction)
        for name, value in (("vt_wave", self.vt_wave), ("vf_wave", self.vf_wave)):
            _check_unit_interval(name, value)
            if value is not None and kind is not ChannelKind.ECG:
                raise ValueError(f"the {name} score is measured on ECG leads only")
        if self.amp_ratio is not None:
            if kind is not ChannelKind.PULSATILE:
                raise ValueError("the pulse-strength change is measured on PLETH/ABP only")
            if not (math.isfinite(self.amp_ratio) and self.amp_ratio > 0):
                raise ValueError(f"pulse-strength change must be a positive number, got {self.amp_ratio}")
        for w, stats in self.windows.items():
            if w != stats.window_s:
                raise ValueError(f"windows[{w}] holds stats for {stats.window_s} s")
            if (stats.quality is not None) != (kind is ChannelKind.ECG):
                raise ValueError("beat quality is measured on ECG leads only")
        # A usable channel must carry every measurement the rules rely on.
        if self.usable and set(self.windows) != EXPECTED_WINDOWS[kind]:
            raise ValueError(f"usable {kind.value} channel needs windows {sorted(EXPECTED_WINDOWS[kind])}, "
                             f"got {sorted(self.windows)}")

    @property
    def kind(self) -> ChannelKind:
        return ChannelKind.of(self.channel)

    @property
    def usable(self) -> bool:
        return self.state is ChannelState.OK


@dataclass(frozen=True)
class PulseEvidence:
    """The best PLETH/ABP channel and whether it shows a regular pulse.

    The hurdles are applied HERE, from config, so every module sees the same definition of
    "regular pulse" and no module can claim one that fails a hurdle.
    """
    channel: str | None                # chosen pulse channel; None if no usable one
    stats: BeatStats | None            # its beats over config.PULSE_WINDOW_S
    resp_rhythm_bpm: float | None = None   # breathing-channel rhythm, for the interference hurdle

    def __post_init__(self) -> None:
        if (self.channel is None) != (self.stats is None):
            raise ValueError("a pulse channel and its stats come together")
        if self.channel is not None and ChannelKind.of(self.channel) is not ChannelKind.PULSATILE:
            raise ValueError(f"{self.channel!r} is not a pulse channel")
        if self.stats is not None and self.stats.window_s != config.PULSE_WINDOW_S:
            raise ValueError(f"pulse evidence must use the {config.PULSE_WINDOW_S} s window")
        if self.resp_rhythm_bpm is not None and not (math.isfinite(self.resp_rhythm_bpm)
                                                     and self.resp_rhythm_bpm > 0):
            raise ValueError(f"RESP rhythm must be a positive number, got {self.resp_rhythm_bpm}")

    @property
    def rate_bpm(self) -> float | None:
        return self.stats.rate_bpm if self.stats else None

    @property
    def failed(self) -> tuple[PulseHurdle, ...]:
        """Hurdles this pulse fails; empty means it is a regular pulse."""
        s = self.stats
        if s is None or s.rate_bpm is None:
            return (PulseHurdle.NO_CHANNEL,)
        lo, hi = config.PULSE_RATE_RANGE_BPM
        failed = []
        if not s.cv < config.PULSE_MAX_CV:
            failed.append(PulseHurdle.IRREGULAR)
        if not s.longest_gap_s < config.PULSE_MAX_GAP_S:
            failed.append(PulseHurdle.GAP)
        if not lo <= s.rate_bpm <= hi:
            failed.append(PulseHurdle.RATE)
        if (self.resp_rhythm_bpm is not None
                and abs(self.resp_rhythm_bpm - s.rate_bpm) <= config.INTERFERENCE_TOLERANCE * s.rate_bpm):
            failed.append(PulseHurdle.INTERFERENCE)
        return tuple(failed)

    @property
    def regular(self) -> bool:
        return not self.failed


@dataclass(frozen=True)
class EcgSummary:
    """What the usable ECG leads show over one window. Built by SQIResult.ecg(), never by hand."""
    window_s: int
    usable_leads: tuple[str, ...]
    best_lead: str | None              # usable lead with the highest beat quality
    best_quality: float | None
    best_rate_bpm: float | None
    shortest_pause_s: float | None     # smallest "longest gap" over usable leads: does ANY lead show regular beats?
    fastest_rate_bpm: float | None     # highest rate on any usable lead (VT: does ANY lead run fast?)
    unrated_leads: tuple[str, ...]     # usable leads with too few beats for a rate (their speed is unknown)


@dataclass(frozen=True)
class SQIResult:
    channels: dict[str, ChannelQuality]
    pulse: PulseEvidence
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for key, q in self.channels.items():
            if key != q.channel:
                raise ValueError(f"channels[{key!r}] holds quality for {q.channel!r}")
        if self.pulse.channel is not None:
            chosen = self.channels.get(self.pulse.channel)
            if chosen is None or not chosen.usable:
                raise ValueError(f"pulse evidence uses {self.pulse.channel!r}, which is not a usable channel")
            if chosen.windows[config.PULSE_WINDOW_S] != self.pulse.stats:
                raise ValueError("pulse evidence must match the chosen channel's measurements")

    @property
    def usable_channels(self) -> list[str]:
        return [name for name, q in self.channels.items() if q.usable]

    def ecg(self, window_s: int) -> EcgSummary:
        """Summary of the usable ECG leads over one of config.ECG_WINDOWS_S."""
        if window_s not in config.ECG_WINDOWS_S:
            raise ValueError(f"ECG is measured over {config.ECG_WINDOWS_S} s, not {window_s}")
        leads = {name: q.windows[window_s] for name, q in self.channels.items()
                 if q.kind is ChannelKind.ECG and q.usable}
        best = max(leads, key=lambda name: leads[name].quality, default=None)
        rates = [s.rate_bpm for s in leads.values() if s.rate_bpm is not None]
        return EcgSummary(
            window_s=window_s,
            usable_leads=tuple(leads),
            best_lead=best,
            best_quality=leads[best].quality if best else None,
            best_rate_bpm=leads[best].rate_bpm if best else None,
            shortest_pause_s=min((s.longest_gap_s for s in leads.values()), default=None),
            fastest_rate_bpm=max(rates, default=None),
            unrated_leads=tuple(name for name, st in leads.items() if st.rate_bpm is None),
        )

    # Headline numbers, for the audit log and the nurse-facing reason.
    @property
    def ecg_rate_bpm(self) -> float | None:
        return self.ecg(max(config.ECG_WINDOWS_S)).best_rate_bpm

    @property
    def pulse_rate_bpm(self) -> float | None:
        return self.pulse.rate_bpm

    @property
    def rates_agree(self) -> bool | None:
        """ECG and pulse rates within config.HR_AGREEMENT_TOLERANCE_BPM; None if either is unknown."""
        if self.ecg_rate_bpm is None or self.pulse_rate_bpm is None:
            return None
        return abs(self.ecg_rate_bpm - self.pulse_rate_bpm) <= config.HR_AGREEMENT_TOLERANCE_BPM


# ---------------------------------------------------------------------------
# 2 Safety Floor
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleCheck:
    """One check of a rule, e.g. "regular pulse": passed or not, with what was seen.

    Made by the Rule Engine; the Safety Floor also keeps them as its evidence.
    """
    name: str                               # short id, e.g. "regular_pulse"
    passed: bool                            # True = this check supports demoting the alarm
    detail: str                             # plain language, e.g. "regular pulse on PLETH at 72 bpm"


@dataclass(frozen=True)
class SafetyDecision:
    status: SafetyStatus
    reason: str
    evidence: tuple[RuleCheck, ...] = ()     # protected types: the checks behind the decision

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("every safety decision needs a reason")
        # A protected alarm is released for evaluation only on full evidence of an artifact.
        if self.status is SafetyStatus.EVALUATE_FLAGGED and not (
                self.evidence and all(c.passed for c in self.evidence)):
            raise ValueError("a flagged protected alarm needs evidence where every check passed")

    @property
    def locked(self) -> bool:
        return self.status is SafetyStatus.LOCKED

    @property
    def flagged(self) -> bool:
        return self.status is SafetyStatus.EVALUATE_FLAGGED


# ---------------------------------------------------------------------------
# 3 Rule Engine, 4 ML Scorer, 5 Weighted Merge
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleVerdict:
    lean: Lean
    confidence: float                       # probability the alarm is real
    checks: tuple[RuleCheck, ...] = ()      # every check the rule ran (audit log and reason)
    reason: str = ""
    ml_may_demote: bool = True              # False when a check found evidence the alarm is real

    def __post_init__(self) -> None:
        _check_unit_interval("confidence", self.confidence)
        if self.lean is Lean.TRUE_LEANING and self.confidence < 0.5:
            raise ValueError(f"true-leaning verdict needs confidence >= 0.5, got {self.confidence}")
        if self.lean is Lean.FALSE_LEANING and self.confidence > 0.5:
            raise ValueError(f"false-leaning verdict needs confidence <= 0.5, got {self.confidence}")
        # Safety: an alarm is called false only when every check of its rule passed.
        if self.lean is Lean.FALSE_LEANING and not (self.checks and all(c.passed for c in self.checks)):
            raise ValueError("a false-leaning verdict needs at least one check, and every check passed")

    @property
    def failed_checks(self) -> tuple[RuleCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)


@dataclass(frozen=True)
class MLScore:
    probability: float | None               # None when the ML Scorer is disabled (config.USE_ML)

    def __post_init__(self) -> None:
        _check_unit_interval("probability", self.probability)


@dataclass(frozen=True)
class MergedScore:
    confidence: float                       # combined probability the alarm is real
    rule_weight: float                      # w actually used: w*rule + (1-w)*ML
    used_ml: bool

    def __post_init__(self) -> None:
        _check_unit_interval("confidence", self.confidence)
        _check_unit_interval("rule_weight", self.rule_weight)


# ---------------------------------------------------------------------------
# 7 Combiner -> final output (also what the Active-Alarms State stores)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    alarm_id: str
    alarm_type: str
    priority: Priority
    reason: str                              # plain-language sentence for the nurse
    confidence: float | None = None          # triage score 0-1; None if not scored (fail-safe, ML off + locked)
    safety_status: SafetyStatus = SafetyStatus.EVALUATE
    fail_safe: bool = False                  # True if produced by the error path
    bed_id: str | None = None
    decided_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.alarm_type not in config.ALARM_TYPES:
            raise ValueError(f"unknown alarm type: {self.alarm_type!r}")
        _check_unit_interval("confidence", self.confidence)
        if not self.reason:
            raise ValueError("every decision needs a reason")
        # Safety contract: a locked or fail-safe alarm can never be below top priority.
        top = Priority(config.FAIL_SAFE_PRIORITY)
        if (self.safety_status is SafetyStatus.LOCKED or self.fail_safe) and self.priority is not top:
            raise ValueError(f"locked or fail-safe alarms must be {top.value}, got {self.priority.value}")
        # A protected type must have gone through the Safety Floor (locked or flagged), never plain evaluate.
        if (self.alarm_type in config.PROTECTED_ALARM_TYPES and not self.fail_safe
                and self.safety_status is SafetyStatus.EVALUATE):
            raise ValueError(f"{self.alarm_type} is protected: it must be locked or flagged, not plain evaluate")
        if self.alarm_type in config.PROTECTED_ALARM_TYPES and self.priority is Priority.P3:
            raise ValueError(f"{self.alarm_type} is protected: it can never be P3")
        evaluated = self.safety_status is not SafetyStatus.LOCKED and not self.fail_safe
        if evaluated and self.confidence is None:
            raise ValueError("an evaluated alarm needs a confidence")
        # A locked alarm may carry a display score (for ranking), but it must sit in the P1 band.
        if (self.safety_status is SafetyStatus.LOCKED and self.confidence is not None
                and self.confidence < config.P1_MIN_CONFIDENCE):
            raise ValueError(f"a locked alarm's score must be >= {config.P1_MIN_CONFIDENCE}, got {self.confidence}")


# ---------------------------------------------------------------------------
# 8 Audit Log
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditEvent:
    alarm_id: str
    stage: str                               # e.g. "sqi", "safety_floor", "rules", "combiner", "error"
    details: dict                            # JSON-serialisable summary of what the stage decided
    logged_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
