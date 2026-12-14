# ICU Alarm Triage Engine (Layer 3)

Re-ranks ICU bedside heart-rhythm alarms (Asystole, Bradycardia, Tachycardia, VT, V-Fib/Flutter) into
P1 (ring) / P2 (vibrate) / P3 (review when free) with a plain-language reason. Every alarm is kept;
nothing is ever silenced. Built on the PhysioNet/CinC Challenge 2015 dataset.

**Final result (225 held-out test alarms):** Challenge score 0.699 (no system: 0.391), 87 of 88 real
alarms at P1, 53% of false alarms moved off P1. Details: `docs/09_exam_results.md`.

## Start here

| Want to | Read / run |
|---|---|
| Install, run, test | `docs/03_running_and_testing.md` |
| Understand the modules | `docs/01_module_overview.md`, `docs/02_data_contracts.md` |
| The rules and the ML | `docs/07_rule_design.md`, `docs/08_ml_design.md` |
| Data split and scoring | `docs/04_data_split.md`, `docs/05_evaluation.md` |
| See the demo | `streamlit run app/dashboard.py` |
| Use the system (screenshots, every tab) | `../../3_User_Manual/User_Manual.pdf` |

The code is in `src/triage/` (one module per pipeline stage, all settings in `config.py`); command-line
tools in `scripts/`; the demo in `app/`; tests in `tests/`. The dataset is expected at `data/`, a link
to `../physionet.org/files/challenge-2015/1.0.0/training`. After cloning, make it once with
`python scripts/setup_data.py` (a junction on Windows, a symlink elsewhere).

On Windows the environment's programs are in `.venv\Scripts\` instead of `.venv/bin/`; with the
environment activated, the docs' `./.venv/bin/python` is simply `python`.
