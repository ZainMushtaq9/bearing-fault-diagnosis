# Bearing Fault Diagnosis — Explainable Time-Frequency Classification
## Complete Report
**Notebook:** `bearing-fault-diagnosis.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**Method:** drive-end vibration recordings from a motor test rig at 12 kHz — one 4-second excerpt per class (Normal, Ball fault 0.007 in, Inner race fault 0.007 in, Outer race fault 0.007 in at 6 o'clock). Each excerpt is cut into 1,024-sample windows with 50% overlap, 21 time-domain and frequency-domain features are computed per window, and XGBoost and RandomForest classify the fault. SHAP explains the XGBoost model. The headline numbers are high, and §5 and §8 say plainly why they must not be read as generalisation to new bearings.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the results below are the measured test-set numbers.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | CWRU bearing vibration recordings — drive-end accelerometer, 12 kHz sampling, ~1,770 rpm, 1 HP load; 4 classes, one 4-second excerpt (48,000 samples) per class |
| Windows | 1,024 samples, 512-sample hop → **368 windows** (92 per class) |
| Features (21) | Time-domain: mean, std, RMS, peak, peak-to-peak, crest factor, kurtosis, skewness, zero-crossing rate, energy; frequency-domain: FFT band shares (0–1, 1–2, 2–3, 3–4, 4–6 kHz), dominant frequency, spectral centroid, spectral entropy; Hilbert envelope: RMS, peak, kurtosis |
| Models | XGBoost (n_estimators=300, max_depth=5, learning_rate=0.1) and RandomForest (n_estimators=300), both `random_state=42` |
| Split | Stratified 80/20, seed 42 → train **294** windows, test **74** windows (19 Normal, 19 Ball, 18 Inner, 18 Outer) |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, loads the 4 vibration excerpts, defines the window feature function, builds the 368-window feature frame.
- **Cells 1–30:** EDA 1–30 (see §3).
- **Cell 31:** stratified split; majority baseline computed.
- **Cell 32:** XGBoost training, classification report, confusion matrix.
- **Cell 33:** RandomForest training, classification report, confusion matrix.
- **Cell 34:** model comparison table and per-class report.
- **Cell 35:** 5-fold cross-validation on the training set.
- **Cell 36:** SHAP explanations for the XGBoost model.
- **Cell 37:** learning curve (XGBoost, 3-fold).
- **Cell 38:** one-vs-rest ROC curves and XGBoost feature importance.
- **Cell 39:** run summary written to `outputs/models/run_summary.txt`.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | CWRU bearing vibration recordings (drive-end accelerometer) |
| Local copies in this repo | `data/normal.csv`, `data/ball_fault_007.csv`, `data/inner_race_007.csv`, `data/outer_race_007.csv` — 48,000 samples (4 s at 12 kHz) each, ~1.2 MB per file |
| Full recordings | 483,903–487,384 samples per file; only the first 4 seconds of each are shipped (see §8) |
| Rows (windows) | **368** — 92 per class |
| Columns | 21 features + `fault` + `window_start` |
| Sampling | 12,000 Hz; shaft speed ~1,772–1,797 rpm |
| Missing values | **0** in every column |
| Duplicated rows | 0 |
| Train / test split | Stratified 80/20, seed 42 → train **294**, test **74** |
### Signal behaviour
The four excerpts differ hugely in amplitude: window RMS is 0.066 (Normal), 0.141 (Ball), 0.280 (Inner race) and 1.052 (Outer race). Inner-race and outer-race faults are impulsive (kurtosis 4.44 and 3.67 vs −0.12 normal), while the ball fault is not (kurtosis −0.04) and differs from normal mainly in RMS and envelope level. Fault impacts concentrate FFT energy below 1 kHz (87–99% of power, vs 52% for normal, which spreads energy up to 3 kHz).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart).
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 368 windows × 23 columns (21 features + fault + window_start) |
| 2 | First 10 rows | `head(10)` | Real window features, normal class first |
| 3 | Last 10 rows | `tail(10)` | Outer-race windows at the end, RMS near 1.0 |
| 4 | Feature summary | Descriptive statistics | RMS spans 0.06–1.30; kurtosis spans −0.76 to 7.52 |
| 5 | Class balance | Counts, % and bar chart | Exactly 92 windows per class (balanced by design) |
| 6 | Missing values and duplicates | Literal NaNs and duplicate counts | 0 missing, 0 duplicates |
| 7 | Normal waveform | Raw signal, first 2,000 samples | Small, even vibration, range −0.25 to 0.23 |
| 8 | Waveforms by class | Raw signal per class | Fault swings grow with severity; outer race largest (−5.22 to 5.30) |
| 9 | RMS by class | Mean/std/min/max + bar chart | Normal 0.066, Ball 0.141, Inner 0.280, Outer 1.052 — a 16× spread |
| 10 | Peak by class | Mean/std/max + bar chart | Same ordering as RMS; outer race peaks above 5 |
| 11 | Kurtosis by class | Mean/std/min/max | Inner 4.44, Outer 3.67, Ball −0.04, Normal −0.12 — ball fault is not impulsive |
| 12 | Normal spectrum | Mean FFT magnitude | Broad, low-level spectrum up to 3 kHz |
| 13 | Ball fault spectrum | Mean FFT magnitude | Energy concentrated below 1 kHz, peak near 744 Hz |
| 14 | Inner race spectrum | Mean FFT magnitude | Strong low-frequency energy, peak near 663 Hz |
| 15 | Outer race spectrum | Mean FFT magnitude | Largest spectrum, peak near 838 Hz |
| 16 | Spectral centroid by class | Mean/std + bar chart | Ball 708 Hz, Inner 711 Hz, Normal 799 Hz, Outer 803 Hz |
| 17 | FFT band shares | Mean power share per band | Faults put 87–99% of power in 0–1 kHz; normal only 52% |
| 18 | Band shares chart | Stacked bar chart | Same finding, visual |
| 19 | Crest factor by class | Mean/std/max | Inner 5.01 highest, Normal 3.13 lowest |
| 20 | Zero-crossing rate by class | Mean/std | Faults cross zero less often than normal (smoother, larger swings) |
| 21 | Correlation heatmap | Feature correlations | RMS, peak, envelope RMS and std move together (r > 0.95); band shares oppose them |
| 22 | Feature means by class | Full 21-feature table | Every feature differs across classes; RMS and envelope RMS differ most |
| 23 | Skewness by class | Mean/std/min/max | Near zero for all classes — vibration is symmetric |
| 24 | Envelope features by class | Envelope RMS/peak/kurtosis | Envelope RMS: Normal 0.092, Ball 0.198, Inner 0.396, Outer 1.487 |
| 25 | Dominant frequency by class | Mean/std/min/max | Outer 838 Hz, Ball 744 Hz, Normal 707 Hz (std 472 — unstable), Inner 663 Hz |
| 26 | RMS distribution | Histogram | Four humps visible, one per class, with little overlap |
| 27 | RMS spread within class | Std of window RMS | Outer race varies most (std 0.125); normal is steadiest (std 0.003) |
| 28 | RMS by class (histogram) | Overlaid histograms | RMS alone separates normal from outer race; ball and inner overlap normal slightly |
| 29 | Signal files table | Excerpt length, range, std | All 48,000 samples, 4 s, 12 kHz, ~1,770 rpm |
| 30 | EDA summary table | RMS, peak, kurtosis, centroid means | One-row-per-class summary of the four most telling features |
**Main EDA conclusions:** the classes are far apart in simple amplitude features — window RMS alone spans a 16× range from normal to outer-race fault — so a classifier has an easy job on these excerpts. The ball fault is the subtle one: near-normal kurtosis and spectrum, differing mainly in level. The inner-race fault is the most impulsive (kurtosis 4.44, crest factor 5.01).
---
## 4. Models
| Step | Settings |
|---|---|
| Features | 21 time-frequency features per 1,024-sample window (§1) |
| Target | `fault`: Normal / Ball fault / Inner race fault / Outer race fault |
| Train / test split | Stratified 80/20, `random_state=42` → train 294, test 74 |
| XGBoost | `XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, random_state=42)`; fault names encoded 0–3 in the order Normal, Ball, Inner, Outer |
| RandomForest | `RandomForestClassifier(n_estimators=300, random_state=42)` |
| Explanation | SHAP TreeExplainer on the XGBoost model, mean |SHAP| averaged over the 4 classes |
---
## 5. Results — accuracy, test set n=74 windows
"Verified" is what this project measured by running the code (stratified test set, seed 42). **The verified result: RandomForest scores 1.0000 (74/74) and XGBoost 0.9865 (73/74) on the test windows.**
| Model | Accuracy | Balanced accuracy | F1 (macro) | F1 (weighted) |
|---|---|---|---|---|
| RandomForest | **1.0000** | 1.0000 | 1.0000 | 1.0000 |
| XGBoost | 0.9865 | 0.9861 | 0.9861 | 0.9865 |
| Majority-class baseline | 0.2568 | 0.2500 | 0.0000 | 0.2568 |
Full table: `outputs/tables/model_comparison.csv`. Per-class report: `outputs/tables/classification_report.csv`.
Per-class results, XGBoost (test set, n=74):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Ball fault | 1.00 | 1.00 | 1.00 | 19 |
| Inner race fault | 0.95 | 1.00 | 0.97 | 18 |
| Normal | 1.00 | 1.00 | 1.00 | 19 |
| Outer race fault | 1.00 | 0.94 | 0.97 | 18 |
The single XGBoost error is one outer-race window predicted as inner-race. RandomForest makes no errors. The majority-class baseline (always predict the most common test class) scores **0.2568**, so both models are far above it.
**Read plainly:** these are near-perfect scores on a tiny test set (74 windows) drawn from the same four 4-second excerpts as the training windows, with 50% window overlap — neighbouring windows share half their samples. The models have effectively memorised four recordings, not learned to diagnose unseen bearings. The 100% is a verified measurement of window classification on these excerpts, not evidence the model would work on a new machine. See Limitations (§8).
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set, n=294)
Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| XGBoost | 1.0000 | 0.9831 | 1.0000 | 1.0000 | 1.0000 | **0.9966** | 0.0068 |
| RandomForest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **1.0000** | 0.0000 |
CV agrees with the test result — but the folds shuffle windows from the same excerpts, so CV inherits the same optimism as the test split.
### 6.2 Confusion matrices (test set, n=74; rows = true, columns = predicted; order Normal, Ball, Inner, Outer)
XGBoost: [[19, 0, 0, 0], [0, 19, 0, 0], [0, 0, 18, 0], [0, 0, 1, 17]]. RandomForest: perfect diagonal [[19, 0, 0, 0], [0, 19, 0, 0], [0, 0, 18, 0], [0, 0, 0, 18]].
Charts: `outputs/figures/confusion_matrix_xgb.png`, `outputs/figures/confusion_matrix_rf.png`.
### 6.3 ROC curves, one-vs-rest (XGBoost, test set)
| Class | ROC-AUC |
|---|---|
| Normal | 1.000 |
| Ball fault | 1.000 |
| Inner race fault | 0.999 |
| Outer race fault | 0.999 |
| **Macro average** | **0.9995** |
Full table: `outputs/tables/roc_auc.csv`. Chart: `outputs/figures/roc_curves.png`. Near-perfect ranking, as expected when the classes are this far apart in RMS.
### 6.4 SHAP explanations (XGBoost, test set)
Full table: `outputs/tables/shap_importance.csv`. Chart: `outputs/figures/shap_importance.png`.
| Rank | Feature | Mean |SHAP| |
|---|---|---|
| 1 | std | 1.3281 |
| 2 | envelope_kurtosis | 0.5126 |
| 3 | zero_crossing_rate | 0.3027 |
| 4 | rms | 0.2479 |
| 5 | spectral_entropy | 0.1735 |
| 6 | peak | 0.1613 |
| 7 | band_0_1k | 0.1303 |
The model leans on overall vibration level (`std`, `rms`, `peak`) plus impulsiveness (`envelope_kurtosis`) and the low-frequency band share — matching the EDA story in §3. XGBoost gain importance (full table `outputs/tables/feature_importance.csv`, chart `outputs/figures/feature_importance.png`) ranks the same level features at the top.
### 6.5 Learning curve (XGBoost, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`. Chart: `outputs/figures/learning_curve.png`.
| Training windows | Training accuracy | Validation accuracy |
|---|---|---|
| 39 | 1.0000 | 0.9082 |
| 78 | 1.0000 | 0.9694 |
| 117 | 1.0000 | 0.9932 |
| 156 | 1.0000 | 0.9932 |
| 196 | 1.0000 | 0.9966 |
Validation accuracy is already 0.91 with 39 training windows — the classes separate with very little data, which again reflects how far apart the four excerpts are.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (21 files)
| File | Content |
|---|---|
| `eda05_class_balance.png` | Windows per fault class |
| `eda07_normal_waveform.png` | Normal raw vibration, first 2,000 samples |
| `eda08_waveforms_by_class.png` | Raw vibration per class |
| `eda09_rms_by_class.png` | RMS by fault class |
| `eda10_peak_by_class.png` | Peak vibration by fault class |
| `eda12_spectrum_normal.png` | Normal mean spectrum |
| `eda13_spectrum_ball.png` | Ball fault mean spectrum |
| `eda14_spectrum_inner.png` | Inner race fault mean spectrum |
| `eda15_spectrum_outer.png` | Outer race fault mean spectrum |
| `eda16_centroid_by_class.png` | Spectral centroid by fault class |
| `eda18_band_shares.png` | FFT band energy shares by class |
| `eda21_correlation_heatmap.png` | Feature correlation heatmap |
| `eda24_envelope_by_class.png` | Hilbert envelope RMS by class |
| `eda26_rms_hist.png` | Distribution of window RMS |
| `eda28_rms_by_class.png` | RMS distribution by fault class |
| `confusion_matrix_xgb.png` | Confusion matrix — XGBoost (test set, n=74) |
| `confusion_matrix_rf.png` | Confusion matrix — RandomForest (test set, n=74) |
| `shap_importance.png` | SHAP feature importance — XGBoost |
| `learning_curve.png` | Learning curve — XGBoost |
| `roc_curves.png` | ROC curves, one-vs-rest — XGBoost |
| `feature_importance.png` | XGBoost gain feature importance |
### Tables — `outputs/tables/` (24 files)
| File | Content |
|---|---|
| `eda04_feature_describe.csv` | Descriptive statistics of the 21 features |
| `eda05_class_counts.csv` | Windows per fault class |
| `eda06_missing_values.csv` | Missing values per column |
| `eda09_rms_by_class.csv` | RMS stats by class |
| `eda10_peak_by_class.csv` | Peak stats by class |
| `eda11_kurtosis_by_class.csv` | Kurtosis stats by class |
| `eda16_centroid_by_class.csv` | Spectral centroid stats by class |
| `eda17_band_shares.csv` | FFT band energy shares by class |
| `eda19_crest_by_class.csv` | Crest factor stats by class |
| `eda20_zcr_by_class.csv` | Zero-crossing rate stats by class |
| `eda21_correlation_matrix.csv` | Feature correlation matrix |
| `eda22_feature_means_by_class.csv` | Mean of every feature by class |
| `eda23_skewness_by_class.csv` | Skewness stats by class |
| `eda24_envelope_by_class.csv` | Envelope feature means by class |
| `eda25_dominant_freq_by_class.csv` | Dominant frequency stats by class |
| `eda29_signal_files.csv` | Signal file summary (length, range, std) |
| `eda30_summary.csv` | EDA summary (RMS, peak, kurtosis, centroid by class) |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1 — both models + baseline |
| `cv_table.csv` | 5-fold CV accuracy per fold |
| `classification_report.csv` | Precision, recall, F1 per class (XGBoost) |
| `shap_importance.csv` | Mean |SHAP| per feature |
| `learning_curve.csv` | Training / validation accuracy by training size |
| `roc_auc.csv` | One-vs-rest ROC-AUC per class |
| `feature_importance.csv` | XGBoost gain importance per feature |
### Other files in this folder
| File | Content |
|---|---|
| `bearing-fault-diagnosis.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/normal.csv` | Normal vibration excerpt (48,000 samples) |
| `data/ball_fault_007.csv` | Ball fault 0.007 in excerpt (48,000 samples) |
| `data/inner_race_007.csv` | Inner race fault 0.007 in excerpt (48,000 samples) |
| `data/outer_race_007.csv` | Outer race fault 0.007 in at 6 o'clock excerpt (48,000 samples) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Same-excerpt split (the main caveat).** Train and test windows come from the same four 4-second excerpts, and neighbouring windows overlap by 50%, sharing half their samples. The 100% / 98.65% scores measure window classification within these recordings, not diagnosis of unseen bearings. A clean evaluation would split by recording (train on one recording per class, test on a different one).
2. **One recording per class.** Each fault class is a single 4-second excerpt from one test rig at one speed and load. Nothing here shows the model works at other speeds, loads, or on other machines.
3. **Tiny test set.** The test set has 74 windows — one window changing sides moves accuracy by ~1.4 points, and a 100% on 74 windows is weak evidence.
4. **Only the 0.007 in fault size.** The rig also has 0.014 in and 0.021 in faults; this notebook uses only the smallest fault size, so severity generalisation is untested.
5. **Only 4 seconds shipped per class.** The full recordings are ~40 seconds each; the notebook uses the first 4 seconds, so later parts of each recording (and any drift within them) are not covered.
6. **RMS dominates.** The classes differ 16× in RMS, so the models mostly learn level. A fault that does not change vibration level would be much harder, and the SHAP ranking reflects level features first.
7. **Not a diagnostic tool.** This is a learning / portfolio notebook. It must not be used to diagnose real bearings or to make maintenance decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 52-bearing-fault-diagnosis
# 2. Use the project Python environment (pandas, matplotlib, scikit-learn, xgboost, shap, scipy)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
bearing-fault-diagnosis.ipynb \
--output bearing-fault-diagnosis.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads the four CSV excerpts in `data/` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---
