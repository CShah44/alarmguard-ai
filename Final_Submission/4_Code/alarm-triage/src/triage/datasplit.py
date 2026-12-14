"""Train/test split of the 750 records.

Stratified by (alarm type x true/false), so both sets keep the same mix of every alarm type and
of true and false alarms. Reproducible: the same seed always gives the same split.

The test set is "locked": records("test") refuses unless allow_test=True is passed. Use it only
for the final numbers, never while building or tuning the system.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from triage import config

SPLITS = ("train", "test")
_COLUMNS = ["name", "alarm_type", "is_true_alarm", "split"]


def make_split(
    metadata: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Assign every record to 'train' or 'test', stratified by alarm type x true/false.

    `metadata` needs columns: name, alarm_type, is_true_alarm (as from loader.build_metadata_table()).
    Returns one row per record with columns: name, alarm_type, is_true_alarm, split.
    """
    strata = metadata["alarm_type"] + "|" + metadata["is_true_alarm"].astype(str)
    train_idx, test_idx = train_test_split(
        metadata.index, test_size=test_fraction, random_state=seed, stratify=strata
    )
    out = metadata[["name", "alarm_type", "is_true_alarm"]].copy()
    out["split"] = "train"
    out.loc[test_idx, "split"] = "test"
    return out.sort_values("name").reset_index(drop=True)


def save_split(split: pd.DataFrame, path: Path = config.SPLIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split[_COLUMNS].to_csv(path, index=False)


def load_split(path: Path = config.SPLIT_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/split.py first")
    return pd.read_csv(path)


def records(split_name: str, *, allow_test: bool = False, path: Path = config.SPLIT_PATH) -> list[str]:
    """Record names in one split. The test split is locked unless allow_test=True."""
    if split_name not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split_name!r}")
    if split_name == "test" and not allow_test:
        raise PermissionError(
            "the test set is locked: use it only for final results, with records('test', allow_test=True)"
        )
    df = load_split(path)
    return df.loc[df["split"] == split_name, "name"].tolist()


def summary(split: pd.DataFrame) -> pd.DataFrame:
    """Counts per alarm type, true/false and split, with the test share of each group."""
    counts = (
        split.groupby(["alarm_type", "is_true_alarm", "split"]).size()
        .unstack("split", fill_value=0)
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    counts["total"] = counts.sum(axis=1)
    counts["test_share"] = (counts["test"] / counts["total"]).round(2)
    return counts
