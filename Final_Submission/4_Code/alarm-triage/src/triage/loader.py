"""
Loader for the PhysioNet/CinC Challenge 2015 dataset.

This is the one module everything else in the pipeline depends on. It reads a record's
signals and its ground truth, and builds the full metadata table used for every later split,
plot, and evaluation.

Every fact this module assumes about the dataset (alarm-type letters, true/false convention,
sampling rate, channel variability) was verified directly against the actual downloaded files
before being hard-coded here — see reports/06-dataset-details.tex for how each was confirmed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import wfdb

from triage.config import DATA_DIR as _DATA_DIR

# Single source of truth for the data location is config.py.
DATA_DIR = str(_DATA_DIR)

# Filename prefix -> alarm type, confirmed against ALARMS/*.hea comments.
PREFIX_TO_ALARM_TYPE = {
    "a": "Asystole",
    "b": "Bradycardia",
    "t": "Tachycardia",
    "v": "Ventricular_Tachycardia",
    "f": "Ventricular_Flutter_Fib",
}


@dataclass
class Record:
    """One loaded alarm record: signals in physical units, plus its ground truth."""

    name: str
    alarm_type: str
    is_true_alarm: bool
    fs: int
    channel_names: list[str]
    signals: "pd.DataFrame"  # index = time in seconds, one column per channel, physical units
    duration_s: float
    is_retrospective: bool  # True for 'l' (long, +30s post-alarm), False for 's' (real-time only)


@lru_cache(maxsize=1)
def _read_alarms_table() -> dict[str, int]:
    """name -> 1 (true alarm) or 0 (false alarm), from the ALARMS index file (read once, then cached)."""
    path = os.path.join(DATA_DIR, "ALARMS")
    labels: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, _alarm_type, label = line.split(",")
            labels[name] = int(label)
    return labels


def load_record(name: str) -> Record:
    """Load one record by name (e.g. 'a103l') into physical units with its ground truth.

    Uses wfdb.rdrecord, which applies each channel's gain/baseline from the .hea file
    automatically -- do not read the .mat file directly with a bare loadmat, since that
    returns raw ADC counts, not physical units (see reports/06-dataset-details.tex, Section 5.2).
    """
    record_path = os.path.join(DATA_DIR, name)
    rec = wfdb.rdrecord(record_path)

    alarms = _read_alarms_table()
    if name not in alarms:
        raise ValueError(f"{name} not found in ALARMS index")
    is_true_alarm = bool(alarms[name])

    prefix = name[0]
    if prefix not in PREFIX_TO_ALARM_TYPE:
        raise ValueError(f"Unrecognised alarm-type prefix '{prefix}' in record name '{name}'")
    alarm_type = PREFIX_TO_ALARM_TYPE[prefix]

    is_retrospective = name.endswith("l")

    n_samples = rec.p_signal.shape[0]
    fs = rec.fs
    duration_s = n_samples / fs

    df = pd.DataFrame(
        rec.p_signal,
        columns=rec.sig_name,
        index=np.arange(n_samples) / fs,
    )
    df.index.name = "time_s"

    return Record(
        name=name,
        alarm_type=alarm_type,
        is_true_alarm=is_true_alarm,
        fs=fs,
        channel_names=list(rec.sig_name),
        signals=df,
        duration_s=duration_s,
        is_retrospective=is_retrospective,
    )


def load_alarm(
    name: str,
    bed_id: str | None = None,
    fired_at: float | None = None,
    alarm_id: str | None = None,
) -> "Alarm":
    """Load a record as a pipeline-ready Alarm. THE ONLY way alarms should be created.

    Every channel is cut at the alarm moment (config.ALARM_SAMPLE_INDEX = sample 75000), so the
    30 s of hindsight in 'l' records can never reach the pipeline.
    """
    from triage.config import ALARM_SAMPLE_INDEX
    from triage.schema import Alarm

    rec = load_record(name)
    signals = {c: rec.signals[c].to_numpy()[:ALARM_SAMPLE_INDEX] for c in rec.channel_names}
    return Alarm(
        alarm_id=alarm_id or name,
        alarm_type=rec.alarm_type,
        signals=signals,
        fs=rec.fs,
        bed_id=bed_id,
        fired_at=fired_at,
        is_true_alarm=rec.is_true_alarm,
    )


def list_all_records() -> list[str]:
    """All 750 record names, from the RECORDS index file, in file order."""
    path = os.path.join(DATA_DIR, "RECORDS")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def build_metadata_table() -> "pd.DataFrame":
    """One row per record: name, alarm_type, label, channel set, duration -- without loading
    full signal data for all 750 records (channel names and duration come straight from the
    .hea header, which is cheap to read).

    This table is what every later step filters and splits on.
    """
    alarms = _read_alarms_table()
    rows = []
    for name in list_all_records():
        header = wfdb.rdheader(os.path.join(DATA_DIR, name))
        prefix = name[0]
        rows.append(
            {
                "name": name,
                "alarm_type": PREFIX_TO_ALARM_TYPE[prefix],
                "is_true_alarm": bool(alarms[name]),
                "channels": tuple(header.sig_name),
                "fs": header.fs,
                "duration_s": header.sig_len / header.fs,
                "is_retrospective": name.endswith("l"),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Definition of done, per reports/04-implementation-plan.md Step 1:
    # load all 750 records' metadata without error, and the counts must match
    # the numbers verified in reports/06-dataset-details.tex exactly.
    table = build_metadata_table()

    print(f"Total records loaded: {len(table)}")
    assert len(table) == 750, f"expected 750 records, got {len(table)}"

    print("\nTrue/false alarm counts:")
    print(table["is_true_alarm"].value_counts().rename({True: "true", False: "false"}))

    print("\nPer alarm-type counts:")
    print(table["alarm_type"].value_counts())

    print("\nDistinct channel combinations found:", table["channels"].nunique())

    print("\nSample full-signal load (record 'a103l'):")
    r = load_record("a103l")
    print(f"  alarm_type={r.alarm_type}, is_true_alarm={r.is_true_alarm}, "
          f"fs={r.fs}, channels={r.channel_names}, duration_s={r.duration_s}")
    print(r.signals.head())
