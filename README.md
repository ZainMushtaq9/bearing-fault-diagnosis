# Bearing Fault Diagnosis from Vibration Signals

Classify rolling-element bearing health — Normal, Ball fault, Inner race fault, Outer race fault — from vibration recordings, using 21 time-domain, spectral and envelope features per window.

## Results

| Model | Train accuracy | CV accuracy (5-fold) | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| RandomForest | 1.0 | 1.000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| XGBoost | 1.0 | 0.984 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

- Test set: **52 held-out windows** (13 per class), 52/52 correct for both models.
- Most-frequent-class baseline: **0.25** — the models are doing real work.
- Quality gate verdict: **ok** (train–test gap 0.0, CV and test agree within 0.016).
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test windows.

## The split protocol — read this before quoting the 1.0

The 1.0000 is honest **only under this protocol**. Each 4-second recording is split on its own timeline: the first 70% is training, the last 30% is testing, with a **one-window (1,024-sample) guard gap** between them and non-overlapping windows throughout. No sample is shared between any train and test window — zero leakage by construction. The split is a mask on the `split` column, never a random shuffle. The score therefore means these spectral features separate these four conditions cleanly on this data (4 recordings, one operating point, one fault size); it does not claim generalisation to other speeds, loads or machines. Full discussion in `REPORT.md`.

## Data

Vibration recordings from the Case Western Reserve University (CWRU) Bearing Data Center: drive-end accelerometer, 12 kHz sampling, about 1770 rpm, 1 HP load, 0.007-inch faults. Four 4-second excerpts (48,000 samples each) shipped as local CSV files — `normal.csv`, `ball_fault_007.csv`, `inner_race_007.csv`, `outer_race_007.csv` — cut into 180 non-overlapping 1,024-sample windows (128 train / 52 test, 32/13 per class).

Raw vibration levels differ sharply by class (RMS: Normal 0.0659, Ball fault 0.1408, Inner race fault 0.2813, Outer race fault 1.0598), and spectral centroid is the most informative feature (XGBoost gain 0.267), followed by RMS (0.156) and crest factor (0.114).

![Vibration amplitude distribution by fault class](figures/amplitude-distribution.png)

![Mean FFT spectrum by fault class](figures/fft-spectrum.png)

![Confusion matrices, RandomForest (left) and XGBoost (right)](figures/confusion-matrices.png)

![ROC curves, one-vs-rest, test set](figures/roc-curves.png)

![XGBoost feature importance (top 10)](figures/feature-importance.png)

![Learning curve — RandomForest](figures/learning-curve.png)

## Files

- `52-bearing-fault-diagnosis-github.ipynb` — the full analysis, 35 code cells, executed with stored outputs (0 errors). Loads the four local CSV files, builds the 21 features, trains both models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: amplitude distribution, boxplot, FFT spectrum, RMS by class, confusion matrices, ROC curves, feature importance, learning curve.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, SciPy, scikit-learn and XGBoost. Place the four recording CSV files in the same folder as the notebook and run it top to bottom — it regenerates `features.csv` (180 rows) and `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
