"""Rule Engine: each rule demotes only when every check passes, and each check can block on its own."""

import numpy as np
import pytest

from builders import ecg_lead, noisy_ecg, pulse_channel, pulse_with_strength, sqi_with
from triage import config, rules, sqi
from triage.loader import load_alarm
from triage.schema import Alarm, ChannelQuality, ChannelState, Lean, RuleCheck, RuleVerdict


def verdict(alarm_type, evidence) -> RuleVerdict:
    alarm = Alarm("x", alarm_type, {"II": np.zeros(10)})   # rules read only the SQI result
    return rules.evaluate(alarm, evidence)


def demoted(alarm_type, evidence) -> bool:
    return verdict(alarm_type, evidence).lean is Lean.FALSE_LEANING


CLEAN = dict(pulse=pulse_channel(rate=75.0))


# --- Asystole: regular pulse -----------------------------------------------------------
def test_asystole_with_regular_pulse_is_demoted():
    v = verdict("Asystole", sqi_with(ecg_lead(), **CLEAN))
    assert v.lean is Lean.FALSE_LEANING and v.confidence == config.RULE_DEMOTE_CONFIDENCE
    assert "regular pulse on PLETH at 75 bpm" in v.reason


@pytest.mark.parametrize("pulse,resp", [
    (pulse_channel(cv=0.3), None),                     # irregular
    (pulse_channel(gap=2.0), None),                    # pulse stopped
    (pulse_channel(rate=124.0, gap=0.6), 120.0),       # interference with RESP (b832s)
])
def test_asystole_without_a_trustworthy_pulse_is_kept(pulse, resp):
    v = verdict("Asystole", sqi_with(noisy_ecg(), pulse=pulse, resp=resp))
    assert v.lean is Lean.TRUE_LEANING and v.confidence == config.RULE_KEEP_CONFIDENCE


def test_no_pulse_channel_means_insufficient_evidence():
    v = verdict("Asystole", sqi_with(noisy_ecg()))
    assert v.lean is Lean.INSUFFICIENT and v.confidence == config.RULE_KEEP_CONFIDENCE
    assert "no usable pulse channel" in v.reason


# --- Asystole, second path: a clean ECG lead keeps beating ---------------------------------------
def test_asystole_with_steady_clean_ecg_beats_is_demoted_even_without_pulse():
    v = verdict("Asystole", sqi_with(ecg_lead("II", cv=0.03, gap=0.9)))
    assert v.lean is Lean.FALSE_LEANING and "steady beats at 75 bpm" in v.reason


@pytest.mark.parametrize("lead", [
    ecg_lead("II", cv=0.23),                       # irregular, like noise on a stopped heart (real: >= 0.23)
    ecg_lead("II", cv=0.03, gap=2.0),              # a 2 s gap: half the asystole definition
    ecg_lead("II", cv=0.03, quality=0.4),          # not clean
    ecg_lead("II", cv=0.03, rate=30.0, gap=1.9),   # implausible rate
])
def test_asystole_ecg_path_needs_clean_steady_beats(lead):
    assert not demoted("Asystole", sqi_with(lead, pulse=pulse_channel(cv=0.4)))


# --- Bradycardia: regular pulse >= 60, our ECG not below 50 ------------------------------
def test_brady_with_normal_pulse_and_ecg_is_demoted():
    assert demoted("Bradycardia", sqi_with(ecg_lead(rate=72.0), pulse=pulse_channel(rate=72.0)))


def test_brady_pulse_must_be_at_least_60():
    assert not demoted("Bradycardia", sqi_with(ecg_lead(rate=72.0), pulse=pulse_channel(rate=55.0, gap=1.2)))


def test_brady_kept_when_our_ecg_also_reads_slow():
    v = verdict("Bradycardia", sqi_with(ecg_lead(rate=45.0, gap=1.4), pulse=pulse_channel(rate=72.0)))
    assert v.lean is Lean.TRUE_LEANING and "slow heart (45 bpm)" in v.reason


def test_brady_without_ecg_rests_on_the_pulse():
    lead_off = ChannelQuality("II", ChannelState.FLAT)
    assert demoted("Bradycardia", sqi_with(extra=[lead_off], pulse=pulse_channel(rate=72.0)))


# --- Tachycardia: never --------------------------------------------------------------------
def test_tachycardia_is_never_demoted():
    v = verdict("Tachycardia", sqi_with(ecg_lead(), **CLEAN))
    assert v.lean is Lean.TRUE_LEANING and "never demoted" in v.reason


# --- VT: regular pulse < 90, every lead < 90 in 5 s and 8 s ----------------------------------
def test_vt_with_slow_regular_pulse_and_slow_leads_is_demoted():
    assert demoted("Ventricular_Tachycardia", sqi_with(ecg_lead("II"), ecg_lead("V", rate=80.0), **CLEAN))


@pytest.mark.parametrize("leads,pulse", [
    ([ecg_lead("II"), ecg_lead("V", rate=95.0)], pulse_channel()),             # one fast lead (8 s)
    ([ecg_lead("II"), ecg_lead("V", rate5=102.0)], pulse_channel()),           # fast only in the last 5 s
    ([ecg_lead("II")], pulse_channel(rate=92.0, gap=0.7)),                     # pulse too fast
    ([ecg_lead("II"), ecg_lead("V", rate=None, gap=8.0)], pulse_channel()),    # a lead's rate is unknown
    ([ChannelQuality("II", ChannelState.MISSING)], pulse_channel()),           # no usable ECG at all
    ([ecg_lead("II"), ChannelQuality("V", ChannelState.NOT_ASSESSED)], pulse_channel()),  # lead not analysed
])
def test_vt_needs_every_lead_known_and_slow(leads, pulse):
    assert not demoted("Ventricular_Tachycardia", sqi_with(*leads, pulse=pulse))


# --- VT, second path: no ECG lead shows a VT-like wave ------------------------------------------
IRREGULAR_FAST = dict(pulse=pulse_channel(rate=110.0, cv=0.3))      # path 1 fails on its own


def test_vt_with_only_narrow_beats_on_two_leads_is_demoted():
    v = verdict("Ventricular_Tachycardia",
                sqi_with(ecg_lead("II", rate=120.0, vt_wave=0.0), ecg_lead("V", rate=120.0, vt_wave=0.02), **IRREGULAR_FAST))
    assert v.lean is Lean.FALSE_LEANING and [c.name for c in v.checks] == ["no_vt_wave", "pulse_not_collapsed"]
    assert "no ECG lead shows a VT-like wave" in v.reason


@pytest.mark.parametrize("leads", [
    [ecg_lead("II", vt_wave=0.0), ecg_lead("V", vt_wave=0.4)],              # one lead looks like VT
    [ecg_lead("II", vt_wave=0.0)],                                          # only one usable lead (untested)
    [ecg_lead("II", vt_wave=0.0), ChannelQuality("V", ChannelState.FLAT)],  # second lead unusable
    [ecg_lead("II", vt_wave=0.0), ChannelQuality("V", ChannelState.NOT_ASSESSED)],  # could not be analysed
    [ecg_lead("II"), ecg_lead("V")],                                        # no score measured
])
def test_vt_wave_path_needs_two_leads_and_no_wave(leads):
    assert not demoted("Ventricular_Tachycardia", sqi_with(*leads, **IRREGULAR_FAST))


def test_kept_vt_reason_names_both_paths():
    v = verdict("Ventricular_Tachycardia",
                sqi_with(ecg_lead("II", vt_wave=0.5), ecg_lead("V", vt_wave=0.1), **IRREGULAR_FAST))
    assert "VT-like wave (0.50)" in v.reason and "pulse is irregular" in v.reason


# --- VT safety check: a collapsing pulse keeps the alarm ------------------------------------------
@pytest.mark.parametrize("evidence", [
    sqi_with(ecg_lead("II"), ecg_lead("V"), pulse=pulse_with_strength(amp_ratio=0.5)),            # path 1
    sqi_with(ecg_lead("II", vt_wave=0.0), ecg_lead("V", vt_wave=0.0),
             pulse=pulse_with_strength(amp_ratio=0.6, cv=0.3)),                                      # path 2
])
def test_vt_with_a_collapsing_pulse_is_kept(evidence):
    v = verdict("Ventricular_Tachycardia", evidence)
    assert v.lean is not Lean.FALSE_LEANING and "supports real VT" in v.reason


def test_vt_with_a_steady_pulse_strength_can_still_be_demoted():
    assert demoted("Ventricular_Tachycardia",
                   sqi_with(ecg_lead("II"), ecg_lead("V"), pulse=pulse_with_strength(amp_ratio=0.95)))


# --- V-Fib: regular pulse, a clean lead with regular beats -------------------------------------
def test_vf_with_pulse_and_a_clean_regular_lead_is_demoted():
    v = verdict("Ventricular_Flutter_Fib", sqi_with(ecg_lead("II"), **CLEAN))
    assert v.lean is Lean.FALSE_LEANING and "lead II" in v.reason


@pytest.mark.parametrize("leads", [
    [ecg_lead("II", gap=2.6)],                                           # long pauses (real V-Fib >= 2.56 s)
    [ecg_lead("II", quality=0.4)],                                       # not clean
    [ecg_lead("II", gap=2.6, quality=0.9), ecg_lead("V", gap=0.8, quality=0.3)],  # clean and regular on DIFFERENT leads
])
def test_vf_needs_one_lead_both_clean_and_regular(leads):
    assert not demoted("Ventricular_Flutter_Fib", sqi_with(*leads, **CLEAN))


def test_vf_without_regular_pulse_is_kept():
    assert not demoted("Ventricular_Flutter_Fib", sqi_with(ecg_lead("II"), pulse=pulse_channel(cv=0.4)))


# --- V-Fib, second path: no lead shows a V-Fib wave -------------------------------------------------
NO_PULSE = dict(pulse=pulse_channel(cv=0.4))                          # path 1 fails on its own


def test_vf_without_any_vf_wave_on_two_leads_is_demoted():
    v = verdict("Ventricular_Flutter_Fib",
                sqi_with(ecg_lead("II", cv=0.35, vf_wave=0.0), ecg_lead("V", cv=0.35, vf_wave=0.05), **NO_PULSE))
    assert v.lean is Lean.FALSE_LEANING and "no ECG lead shows a V-Fib-like wave" in v.reason


@pytest.mark.parametrize("leads", [
    [ecg_lead("II", vf_wave=0.0), ecg_lead("V", vf_wave=0.67)],              # one lead shows V-Fib
    [ecg_lead("II", vf_wave=0.0)],                                          # only one usable lead
    [ecg_lead("II", vf_wave=0.0), ChannelQuality("V", ChannelState.NOT_ASSESSED)],
])
def test_vf_wave_path_needs_two_leads_and_no_wave(leads):
    assert not demoted("Ventricular_Flutter_Fib", sqi_with(*leads, **NO_PULSE))


# --- Contract backstop and shape --------------------------------------------------------------
def test_false_verdict_requires_every_check_passed():
    with pytest.raises(ValueError):
        RuleVerdict(Lean.FALSE_LEANING, 0.02, (RuleCheck("a", True, ""), RuleCheck("b", False, "")))
    with pytest.raises(ValueError):
        RuleVerdict(Lean.FALSE_LEANING, 0.02, ())


def test_every_alarm_type_has_a_rule():
    for t in config.ALARM_TYPES:
        assert rules.checks(t, sqi_with(ecg_lead(), **CLEAN))


def test_verdict_lists_every_check_it_ran():
    v = verdict("Ventricular_Tachycardia", sqi_with(ecg_lead(), **CLEAN))
    assert [c.name for c in v.checks] == ["regular_pulse", "pulse_rate", "every_lead_slow", "pulse_not_collapsed"]


# --- Known training records ---------------------------------------------------------------------
@pytest.mark.parametrize("name,expect_demoted", [
    ("a103l", True),     # false Asystole, regular pulse at 126 bpm
    ("b832s", False),    # real Brady: "pulse" is interference, ECG reads 40 bpm
    ("t106s", False),    # Tachycardia: never
    ("v159l", False),    # real VT closest to the limit: lead at 103 bpm
    ("f697l", False),    # real V-Fib
])
def test_known_records(name, expect_demoted):
    a = load_alarm(name)
    assert (rules.evaluate(a, sqi.assess(a)).lean is Lean.FALSE_LEANING) == expect_demoted
