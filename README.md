# ICU Alarm Fatigue Reduction System

**Krish Patel (IMT2023134) · Chaitya Shah (IMT2023055) · IIIT Bangalore**

A Layer 3 **alarm triage engine** for ICU bedside monitors. For every heart-rhythm alarm (Asystole,
Bradycardia, Tachycardia, VT, V-Fib/Flutter) it reads the monitor signals, gives the alarm a priority
(**P1** ring, **P2** vibrate, **P3** review when free) and a plain-language reason. **No alarm is ever
silenced.** Built and evaluated on the PhysioNet/CinC Challenge 2015 dataset.

**Result on 225 held-out test alarms:** Challenge score **0.699** (no system: 0.391) · **87 of 88** real
alarms still ring, the other vibrates · **53%** of false alarms no longer ring · **one third** fewer
interruptions.

## Deliverables

Everything to be evaluated is in [`Final_Submission/`](Final_Submission).

| # | Deliverable | Files |
|---|---|---|
| 1 | **Presentation** | [`Final_Submission/1_Presentation/ICU_Alarm_Triage_Final_Presentation.pptx`](Final_Submission/1_Presentation/ICU_Alarm_Triage_Final_Presentation.pptx) (17 slides, speaker notes) and a PDF copy |
| 2 | **Demo videos** | [`Final_Submission/2_Demo_Videos/Dashboard_Walkthrough.mp4`](Final_Submission/2_Demo_Videos/Dashboard_Walkthrough.mp4): captioned walkthrough of the working dashboard (2 min) · [`Explainer_Video.mp4`](Final_Submission/2_Demo_Videos/Explainer_Video.mp4): narrated explainer of the problem, design and results (1 min 45 s) · [`Pipeline_Animation.mp4`](Final_Submission/2_Demo_Videos/Pipeline_Animation.mp4): how one alarm flows through the pipeline (22 s) |
| 3 | **User manual** | [`Final_Submission/3_User_Manual/User_Manual.pdf`](Final_Submission/3_User_Manual/User_Manual.pdf): installation (Windows, macOS, Linux), every dashboard tab, command-line tools, troubleshooting |
| 4 | **Code** | [`Final_Submission/4_Code/alarm-triage/`](Final_Submission/4_Code/alarm-triage/README.md): engine (`src/triage/`), scripts, Streamlit dashboard (`app/`), 307 tests, design docs (`docs/`), results and exam evidence (`results/`) · [`Final_Submission/4_Code/physionet.org/`](Final_Submission/4_Code/physionet.org): the dataset |
| 5 | **Report and references** | [`Final_Submission/5_Report/Final_Report.pdf`](Final_Submission/5_Report/Final_Report.pdf): problem, related work, design, results, limitations, 38 references, appendices · [`References_and_Market_Survey.pdf`](Final_Submission/5_Report/References_and_Market_Survey.pdf) · [`Supporting_Documents/`](Final_Submission/5_Report/Supporting_Documents): SRS (submitted and revised), progress report, midterm report, dataset details, Layer 3 architecture report and diagram, results write-up, architecture diagrams |

## Run it

```bash
cd Final_Submission/4_Code/alarm-triage
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e ".[dev]"
python scripts/setup_data.py        # links data/ to the dataset in Final_Submission/4_Code/physionet.org
python -m pytest                    # 307 tests
streamlit run app/dashboard.py      # the demo at http://localhost:8501
```

Full steps and troubleshooting are in the [User Manual](Final_Submission/3_User_Manual/User_Manual.pdf).

## Data and licence

The dataset is the [PhysioNet/CinC Challenge 2015](https://physionet.org/content/challenge-2015/1.0.0/)
training set, released under the Open Data Commons Attribution License v1.0. G. Clifford et al., "The
PhysioNet/Computing in Cardiology Challenge 2015: Reducing False Arrhythmia Alarms in the ICU,"
*Computing in Cardiology*, 2015.

This is a research prototype, not a certified medical device.
