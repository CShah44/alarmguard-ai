"""Step 4c deep dive: measure per-record evidence on the training set, to design the rules.

    python scripts/deep_dive.py          # writes results/deep_dive/features_train.csv

PROTOTYPE: this is exploration code. The parts that prove useful are rebuilt properly in the
Signal Quality module (step 5). Training set only; the test set is never touched.

For each alarm and each window (last 5, 8 and 16 s before the alarm) it measures:
  ECG (every lead): beats, heart rate, longest pause, signal quality (neurokit2 'averageQRS')
  Pulse (PLETH/ABP): channel state (ok / railed noise / flat / missing), pulse rate, longest gap,
                     regularity
  ECG shape (for VT / V-Fib): dominant frequency, share of power in the 1-7 Hz band, beat-shape
                     change between the last seconds and earlier
"""

import sys
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import welch

from triage import config
from triage.datasplit import records
from triage.loader import load_alarm

warnings.filterwarnings("ignore")
FS = config.SAMPLING_RATE_HZ
WINDOWS = (5, 8, 16)
OUT_DIR = config.RESULTS_DIR / "deep_dive"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def fill_gaps(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Linearly fill NaN samples. Returns the filled signal and the share that was missing."""
    missing = np.isnan(x)
    frac = float(missing.mean())
    if 0 < frac < 1:
        idx = np.arange(len(x))
        x = x.copy()
        x[missing] = np.interp(idx[missing], idx[~missing], x[~missing])
    return x, frac


def channel_state(x: np.ndarray) -> str:
    """ok / missing / railed (flips between extremes every sample) / flat."""
    if np.isnan(x).mean() > 0.5:
        return "missing"
    y = x[~np.isnan(x)]
    if np.mean(np.diff(np.sign(y - np.median(y))) != 0) > 0.3:
        return "railed"
    spread = np.subtract(*np.percentile(y, [95, 5]))
    if spread < 1e-6 or np.std(np.diff(y)) < 1e-4 * (spread + 1e-9):
        return "flat"
    return "ok"


def peaks_summary(peaks: np.ndarray, n: int) -> dict:
    """Rate, regularity and longest gap (including the gap from the last peak to the alarm)."""
    if len(peaks) < 2:
        gap = n / FS if len(peaks) == 0 else max(peaks[0], n - peaks[-1]) / FS
        return {"n": len(peaks), "rate": np.nan, "cv": np.nan, "maxgap": gap}
    rr = np.diff(peaks) / FS
    return {
        "n": len(peaks),
        "rate": 60.0 / np.median(rr),
        "cv": float(np.std(rr) / np.mean(rr)),
        "maxgap": float(max(rr.max(), (n - peaks[-1]) / FS)),
    }


def ecg_lead(x: np.ndarray) -> dict:
    n = len(x)
    if np.isnan(x).mean() > 0.5:
        return {"state": "missing", "q": 0.0, **peaks_summary(np.array([], int), n)}
    y, _ = fill_gaps(x)
    state = channel_state(x)
    try:
        clean = nk.ecg_clean(y, sampling_rate=FS)
        _, info = nk.ecg_peaks(clean, sampling_rate=FS)
        r = np.asarray(info["ECG_R_Peaks"], int)
        q = float(np.nanmean(nk.ecg_quality(clean, rpeaks=r, sampling_rate=FS, method="averageQRS"))) \
            if len(r) >= 3 else 0.0
    except Exception:
        r, q = np.array([], int), 0.0
    return {"state": state, "q": q, **peaks_summary(r, n)}


def pulse_channel(x: np.ndarray) -> dict:
    n = len(x)
    state = channel_state(x)
    if state != "ok":
        return {"state": state, **peaks_summary(np.array([], int), n)}
    y, _ = fill_gaps(x)
    try:
        pk = np.asarray(nk.ppg_findpeaks(nk.ppg_clean(y, sampling_rate=FS), sampling_rate=FS)["PPG_Peaks"], int)
    except Exception:
        pk = np.array([], int)
    return {"state": state, **peaks_summary(pk, n)}


def shape_features(x: np.ndarray) -> dict:
    """ECG shape over the last 5 s versus the 16-6 s before: frequency content and beat-shape change."""
    y, _ = fill_gaps(x[-16 * FS:])
    if np.isnan(y).any() or np.std(y) == 0:
        return {"domfreq": np.nan, "lowband": np.nan, "shape_change": np.nan}
    last = y[-5 * FS:]
    f, p = welch(last - last.mean(), fs=FS, nperseg=2 * FS)
    band = (f >= 1) & (f <= 30)
    domfreq = float(f[band][np.argmax(p[band])])
    lowband = float(p[(f >= 1) & (f <= 7)].sum() / (p[band].sum() + 1e-12))
    # beat-shape change: correlation between the average 0.4 s segment around beats, early vs late
    try:
        clean = nk.ecg_clean(y, sampling_rate=FS)
        r = np.asarray(nk.ecg_peaks(clean, sampling_rate=FS)[1]["ECG_R_Peaks"], int)
        h = int(0.2 * FS)
        segs = lambda rs: np.array([clean[i - h:i + h] for i in rs if h <= i < len(clean) - h])
        early, late = segs(r[r < 10 * FS]), segs(r[r >= 11 * FS])
        if len(early) >= 2 and len(late) >= 2:
            change = 1.0 - float(np.corrcoef(early.mean(0), late.mean(0))[0, 1])
        else:
            change = np.nan
    except Exception:
        change = np.nan
    return {"domfreq": domfreq, "lowband": lowband, "shape_change": change}


# ---------------------------------------------------------------------------
# one record
# ---------------------------------------------------------------------------
def features_for(name: str) -> dict:
    a = load_alarm(name)
    row = {"name": name, "type": a.alarm_type, "true": a.is_true_alarm}
    ecg = [c for c in a.channels if c in config.ECG_CHANNELS]
    pulse = [c for c in a.channels if c in config.PULSATILE_CHANNELS]

    for w in WINDOWS:
        seg = {c: a.signals[c][-w * FS:] for c in a.channels}

        leads = {c: ecg_lead(seg[c]) for c in ecg}
        usable = {c: d for c, d in leads.items() if d["state"] == "ok"}
        best = max(usable or leads, key=lambda c: (usable or leads)[c]["q"])
        row[f"ecg_q_w{w}"] = leads[best]["q"]
        row[f"ecg_rate_w{w}"] = leads[best]["rate"]
        row[f"ecg_n_w{w}"] = leads[best]["n"]
        # shortest "longest pause" over usable leads: does ANY lead still show regular beats?
        row[f"ecg_minmaxgap_w{w}"] = min((d["maxgap"] for d in (usable or leads).values()), default=np.nan)
        row[f"ecg_maxmaxgap_w{w}"] = max((d["maxgap"] for d in (usable or leads).values()), default=np.nan)
        row[f"ecg_usable_leads_w{w}"] = len(usable)
        # rate on every usable lead, for lead agreement
        rates = [d["rate"] for d in usable.values() if not np.isnan(d["rate"])]
        row[f"ecg_rate_min_w{w}"] = min(rates, default=np.nan)
        row[f"ecg_rate_max_w{w}"] = max(rates, default=np.nan)

        chans = {c: pulse_channel(seg[c]) for c in pulse}
        ok = {c: d for c, d in chans.items() if d["state"] == "ok" and d["n"] >= 2}
        for c, d in chans.items():
            row[f"{c}_state_w{w}"] = d["state"]
        if ok:
            bp = min(ok, key=lambda c: ok[c]["cv"] if not np.isnan(ok[c]["cv"]) else 9)
            row[f"pulse_rate_w{w}"] = ok[bp]["rate"]
            row[f"pulse_cv_w{w}"] = ok[bp]["cv"]
            row[f"pulse_maxgap_w{w}"] = ok[bp]["maxgap"]
            row[f"pulse_n_w{w}"] = ok[bp]["n"]
        else:
            row[f"pulse_rate_w{w}"] = row[f"pulse_cv_w{w}"] = row[f"pulse_maxgap_w{w}"] = np.nan
            row[f"pulse_n_w{w}"] = 0
        row[f"pulse_ok_w{w}"] = bool(ok)

    shapes = [shape_features(a.signals[c]) for c in ecg]
    for k in ("domfreq", "lowband", "shape_change"):
        vals = [s[k] for s in shapes if not np.isnan(s[k])]
        row[f"{k}_min"] = min(vals, default=np.nan)
        row[f"{k}_max"] = max(vals, default=np.nan)
    return row


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = records("train")
    rows = []
    for i, name in enumerate(names, 1):
        rows.append(features_for(name))
        if i % 100 == 0:
            print(f"  {i}/{len(names)}")
    df = pd.DataFrame(rows)
    out = OUT_DIR / "features_train.csv"
    df.to_csv(out, index=False)
    print(f"saved {len(df)} records x {df.shape[1]} columns to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
