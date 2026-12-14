"""Low-level signal functions used by Signal Quality (sqi.py).

Pure functions on plain numpy arrays: no alarm types, no decisions. Each answers one question:

    fill_gaps          which samples are missing, and a gap-free copy for the detectors
    channel_state      does the channel carry a real signal? (ok / missing / flat / railed)
    ecg_beats          where are the R-peaks, and how clean is each beat? (neurokit2)
    pulse_peaks        where are the pulse peaks on PLETH/ABP? (neurokit2)
    beat_stats         what do those beats show over the last N seconds? (rate, regularity, gaps)
    dominant_rhythm    the strongest rhythm on a channel, in cycles per minute (RESP interference)
    ecg_shape          what the beats look like: widening, shape change, frequency content (ML, VT)
    rhythm_waves       does an ECG lead look like a VT or V-Fib wave? (beat-free; Rule Engine)
    pulse_amplitude_ratio  did the pulse get weaker just before the alarm? (ML; circulation check)

Detectors may raise on unusual input; sqi.py decides what an error means for the channel.
"""

import warnings

import neurokit2 as nk
import numpy as np
from scipy.signal import welch

from triage import config
from triage.schema import BeatStats, ChannelState


def fill_gaps(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Linearly fill missing (NaN) samples. Returns the filled copy and the share that was missing.

    An all-missing signal is returned unchanged (still NaN): there is nothing to fill from.
    """
    x = np.asarray(x, dtype=float)
    missing = np.isnan(x)
    fraction = float(missing.mean()) if len(x) else 1.0
    if 0 < fraction < 1:
        idx = np.arange(len(x))
        x = x.copy()
        x[missing] = np.interp(idx[missing], idx[~missing], x[~missing])
    return x, fraction


def channel_state(x: np.ndarray) -> ChannelState:
    """Whether a channel carries a real signal (thresholds in config).

    missing - more than MISSING_MAX_FRACTION of samples are NaN
    railed  - crosses its own median on most samples: noise flipping between extremes, which a
              peak detector would happily read as a fast pulse
    flat    - no spread, or no sample-to-sample movement (lead off, sensor disconnected)
    ok      - none of the above
    """
    x = np.asarray(x, dtype=float)
    present = x[~np.isnan(x)]
    if len(x) == 0 or 1 - len(present) / len(x) > config.MISSING_MAX_FRACTION:
        return ChannelState.MISSING
    if len(present) < 2:
        return ChannelState.FLAT
    crossings = np.diff(np.sign(present - np.median(present))) != 0
    if crossings.mean() > config.RAILED_MIN_CROSSING_RATE:
        return ChannelState.RAILED
    spread = np.subtract(*np.percentile(present, [95, 5]))
    if spread < config.FLAT_MIN_SPREAD or np.std(np.diff(present)) < config.FLAT_MIN_STEP_RATIO * spread:
        return ChannelState.FLAT
    return ChannelState.OK


def ecg_beats(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> tuple[np.ndarray, np.ndarray]:
    """R-peak positions and a per-sample beat quality (0-1) for one gap-free ECG lead.

    Quality is neurokit2's 'averageQRS': how closely each beat matches the average beat. It needs
    config.MIN_BEATS_FOR_QUALITY beats; with fewer, quality is 0 everywhere ("cannot vouch for it").
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(x, sampling_rate=fs)
        _, info = nk.ecg_peaks(clean, sampling_rate=fs)
        peaks = np.unique(np.asarray(info["ECG_R_Peaks"], dtype=int))
        if len(peaks) < config.MIN_BEATS_FOR_QUALITY:
            return peaks, np.zeros(len(x))
        quality = np.asarray(nk.ecg_quality(clean, rpeaks=peaks, sampling_rate=fs, method="averageQRS"),
                             dtype=float)
    return peaks, np.clip(np.nan_to_num(quality, nan=0.0), 0.0, 1.0)


def pulse_peaks(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> np.ndarray:
    """Pulse peak positions for one gap-free PLETH or ABP channel."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = nk.ppg_findpeaks(nk.ppg_clean(x, sampling_rate=fs), sampling_rate=fs)
    return np.unique(np.asarray(found["PPG_Peaks"], dtype=int))


def beat_stats(peaks: np.ndarray, n_samples: int, window_s: int, fs: int = config.SAMPLING_RATE_HZ,
               quality: np.ndarray | None = None) -> BeatStats:
    """Summarise the beats in the last `window_s` seconds of a signal that ends at the alarm.

    `peaks` are sample positions in that signal (length `n_samples`); beats before the window are
    ignored. The longest gap is the longest stretch of the window without a beat, counting both
    edges: window start -> first beat, and last beat -> alarm (a heart that just stopped leaves a
    gap at the end, not between beats). Pass `quality` (per-sample, ECG only) to get the mean beat
    quality over the window.
    """
    start = max(0, n_samples - window_s * fs)
    peaks = np.asarray(peaks, dtype=int)
    inside = np.unique(peaks[(peaks >= start) & (peaks < n_samples)])
    gaps = np.diff(np.concatenate(([start], inside, [n_samples]))) / fs

    rate = cv = None
    if len(inside) >= 2:
        intervals = np.diff(inside) / fs
        rate = float(60.0 / np.median(intervals))
        cv = float(np.std(intervals) / np.mean(intervals))

    mean_quality = None
    if quality is not None:
        enough = len(inside) >= config.MIN_BEATS_FOR_QUALITY
        mean_quality = float(np.clip(np.mean(quality[start:n_samples]), 0.0, 1.0)) if enough else 0.0

    return BeatStats(window_s=window_s, beats=len(inside), rate_bpm=rate, cv=cv,
                     longest_gap_s=float(gaps.max()), quality=mean_quality)


def dominant_rhythm(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> float | None:
    """Strongest rhythm on a channel within config.RESP_BAND_HZ, in cycles per minute.

    Used on RESP: if the "pulse" on PLETH/ABP runs at the same rhythm as the breathing channel, it
    is likely interference, not a heartbeat. None if the channel is mostly missing or constant.
    """
    x, missing = fill_gaps(x)
    if missing > config.MISSING_MAX_FRACTION or np.std(x) == 0:
        return None
    freqs, power = welch(x - np.mean(x), fs=fs, nperseg=min(len(x), config.RESP_SEGMENT_S * fs))
    lo, hi = config.RESP_BAND_HZ
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any() or power[band].max() <= 0:
        return None
    return float(60.0 * freqs[band][np.argmax(power[band])])


def ecg_shape(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ, window_s: int = 8) -> dict[str, float]:
    """Beat-shape measurements on one gap-free ECG lead that ends at the alarm (for the ML Scorer).

    widening      how much wider the widest recent beats are than this lead's earlier beats:
                  90th-percentile width (at half height) in the last `window_s` s / median width
                  before. Ventricular beats (VT) are wide; comparing with the patient's own earlier
                  beats removes lead and patient differences (absolute width did not separate VT)
    shape_change  1 - correlation between the average beat of the last `window_s` s and of the
                  seconds before: a new rhythm (e.g. VT starting) changes the beat's shape
    dom_freq_hz   strongest frequency in 1-30 Hz over the last 5 s (V-Fib/flutter: a steady 3-7 Hz wave)
    low_band      share of 1-30 Hz power that lies in 1-7 Hz (wide, slow complexes push it up)
    Values that cannot be measured (too few beats, flat signal) are NaN.
    """
    nan = float("nan")
    out = {"widening": nan, "shape_change": nan, "dom_freq_hz": nan, "low_band": nan}
    if len(x) < 2 * fs or np.std(x) == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(x, sampling_rate=fs)
        peaks = np.unique(np.asarray(nk.ecg_peaks(clean, sampling_rate=fs)[1]["ECG_R_Peaks"], dtype=int))

    last = clean[-5 * fs:]
    freqs, power = welch(last - last.mean(), fs=fs, nperseg=min(len(last), 2 * fs))
    band = (freqs >= 1) & (freqs <= 30)
    if power[band].sum() > 0:
        out["dom_freq_hz"] = float(freqs[band][np.argmax(power[band])])
        out["low_band"] = float(power[(freqs >= 1) & (freqs <= 7)].sum() / power[band].sum())

    half = int(0.15 * fs)                                   # look 150 ms either side of each beat
    usable = peaks[(peaks >= half) & (peaks < len(clean) - half)]
    recent = usable[usable >= len(clean) - window_s * fs]
    earlier = usable[usable < len(clean) - window_s * fs]
    width = lambda ps: np.array([_width_at_half_height(np.abs(clean[p - half:p + half + 1]), half) for p in ps])
    if len(recent) >= config.MIN_BEATS_FOR_QUALITY and len(earlier) >= 2:
        out["widening"] = float(np.percentile(width(recent), 90) / np.median(width(earlier)))
    if len(recent) >= 2 and len(earlier) >= 2:
        template = lambda ps: np.mean([clean[p - half:p + half + 1] for p in ps], axis=0)
        a, b = template(earlier), template(recent)
        if np.std(a) > 0 and np.std(b) > 0:
            out["shape_change"] = float(1.0 - np.corrcoef(a, b)[0, 1])
    return out


def _width_at_half_height(segment: np.ndarray, centre: int) -> int:
    """Samples around `centre` where the segment stays above half the centre's height."""
    level = segment[centre] / 2
    left = centre
    while left > 0 and segment[left - 1] >= level:
        left -= 1
    right = centre
    while right < len(segment) - 1 and segment[right + 1] >= level:
        right += 1
    return right - left + 1


def rhythm_waves(x: np.ndarray, bands: dict[str, tuple[float, float]],
                 fs: int = config.SAMPLING_RATE_HZ) -> dict[str, float]:
    """For each named band: how much one gap-free ECG lead looks like a steady rolling wave in that
    band at any moment (0 = not at all). One pass over the signal serves every band.

    In VT_WAVE_WINDOW_S windows (step VT_WAVE_STEP_S): if the strongest frequency lies in the band,
    the share of 0.5-40 Hz power close to it (and to its second harmonic); the maximum over windows,
    so one burst is enough. Needs no beat detection, so it still sees wide VT complexes or a V-Fib
    wave that a QRS detector misses; narrow beats put their power in sharp spikes and score about 0.
    """
    best = {name: 0.0 for name in bands}
    win, step = int(config.VT_WAVE_WINDOW_S * fs), int(config.VT_WAVE_STEP_S * fs)
    if len(x) < win or np.std(x) == 0:
        return best
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(x, sampling_rate=fs)
    near = config.VT_WAVE_PEAK_HALF_WIDTH_HZ
    for end in range(len(clean), win - 1, -step):
        seg = clean[end - win:end]
        freqs, power = welch(seg - seg.mean(), fs=fs, nperseg=win, nfft=8 * fs)
        band = (freqs >= 0.5) & (freqs <= 40)
        total = power[band].sum()
        if total <= 0:
            continue
        f, pw = freqs[band], power[band]
        f0 = f[np.argmax(pw)]
        share = None
        for name, (lo, hi) in bands.items():
            if lo <= f0 <= hi:
                if share is None:
                    close = (np.abs(f - f0) <= near) | (np.abs(f - 2 * f0) <= near)
                    share = float(pw[close].sum() / total)
                best[name] = max(best[name], share)
    return best


def vt_wave(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> float:
    """How much one ECG lead looks like VT's rolling wave (rhythm_waves in VT_WAVE_BAND_HZ, 100-240 bpm)."""
    return rhythm_waves(x, {"vt": config.VT_WAVE_BAND_HZ}, fs)["vt"]


def vf_wave(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> float:
    """How much one ECG lead looks like a V-Fib/flutter wave (rhythm_waves in VF_WAVE_BAND_HZ, 150-500 bpm)."""
    return rhythm_waves(x, {"vf": config.VF_WAVE_BAND_HZ}, fs)["vf"]


def pulse_amplitude_ratio(x: np.ndarray, fs: int = config.SAMPLING_RATE_HZ) -> float:
    """Pulse beat height in the last PULSE_AMP_LATE_S s / before (PULSE_AMP_EARLY_S), on one
    PLETH/ABP channel that ends at the alarm. Below 1 = the pulse got weaker.

    Real VT often weakens the circulation; artifact leaves the pulse unchanged. Too unreliable to be
    a rule (short VT bursts may not change the pulse), so it is an ML feature. NaN if too few beats.
    """
    x, missing = fill_gaps(x)
    if missing > config.MISSING_MAX_FRACTION or np.std(x) == 0:
        return float("nan")
    peaks = pulse_peaks(x, fs)
    n, look_back = len(x), int(0.6 * fs)                # trough: lowest point in the 0.6 s before a peak

    def heights(start_s: float, end_s: float) -> np.ndarray:
        inside = peaks[(peaks >= n - start_s * fs) & (peaks < n - end_s * fs)]
        return np.array([x[p] - x[max(0, p - look_back):p + 1].min() for p in inside])

    early, late = heights(*config.PULSE_AMP_EARLY_S), heights(config.PULSE_AMP_LATE_S, 0)
    if len(early) < 5 or len(late) < 2 or np.median(early) <= 0:
        return float("nan")
    return float(np.median(late) / np.median(early))
