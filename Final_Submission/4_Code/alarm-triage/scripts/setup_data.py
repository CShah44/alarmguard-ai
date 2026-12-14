"""Point `data/` at the PhysioNet/CinC Challenge 2015 training set (run once after cloning).

The code reads the dataset from `alarm-triage/data/`, a link to the copy of the dataset in
`4_Code/physionet.org/files/challenge-2015/1.0.0/training/`. The link is not stored in the
repository (git on Windows cannot recreate it), so this script makes it on any system:

    python scripts/setup_data.py                 # use the copy of the dataset inside the repository
    python scripts/setup_data.py D:/physionet/training    # or a copy somewhere else

On Windows it makes a directory junction, which needs no administrator rights.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # 4_Code/alarm-triage
DATA_LINK = PROJECT_ROOT / "data"
DEFAULT_TARGET = PROJECT_ROOT.parent / "physionet.org" / "files" / "challenge-2015" / "1.0.0" / "training"


def is_dataset(folder: Path) -> bool:
    return (folder / "RECORDS").is_file() and (folder / "ALARMS").is_file()


def main() -> int:
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_TARGET.resolve()
    if not is_dataset(target):
        print(f"No dataset at {target} (expected RECORDS and ALARMS files there).")
        print("Download it from https://physionet.org/content/challenge-2015/1.0.0/ and pass its training/ folder.")
        return 1

    if DATA_LINK.is_dir() and is_dataset(DATA_LINK):
        print(f"data/ already works -> {DATA_LINK.resolve()}")
        return 0

    # A placeholder left by git on Windows (a text file holding the link target), or a broken link.
    if DATA_LINK.is_symlink() or DATA_LINK.is_file():
        DATA_LINK.unlink()
    elif DATA_LINK.exists():
        print(f"{DATA_LINK} exists and is not the dataset; move it away and run again.")
        return 1

    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(DATA_LINK), str(target)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        DATA_LINK.symlink_to(os.path.relpath(target, PROJECT_ROOT), target_is_directory=True)

    n_records = len((DATA_LINK / "RECORDS").read_text().split())
    print(f"data/ -> {target} ({n_records} records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
