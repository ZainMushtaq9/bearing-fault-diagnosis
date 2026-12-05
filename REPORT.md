# Bearing Fault Diagnosis from Vibration Signals

## 1. Title

Bearing Fault Diagnosis from Vibration Signals: Time-Domain, Spectral and Envelope Features with a Leakage-Free Timeline Split

## 2. Abstract

This project classifies rolling-element bearing health from vibration recordings into four classes — Normal, Ball fault, Inner race fault and Outer race fault. Four 4-second vibration excerpts (48,000 samples each, 12 kHz sampling, drive-end accelerometer, about 1770 rpm, 1 HP load) are cut into 180 non-overlapping 1,024-sample windows. Each window is described by 21 time-domain, spectral and envelope features. Two models are trained — Random Forest (300 trees) and XGBoost (300 trees, depth 5) — and evaluated on 52 held-out test windows that share no sample with any training window.

Random Forest reaches test accuracy **1.0000** (52/52 windows correct), 5-fold cross-validation accuracy **1.0000**, macro precision, recall and F1 of **1.0000** and macro ROC-AUC **1.0000**. XGBoost also reaches test accuracy **1.0000**, with cross-validation accuracy **0.984**. A most-frequent-class baseline scores only 0.25, so the models are doing real work — but the headline 1.0000 must be read with its protocol: it is honest only under the per-excerpt timeline split described in Section 4, on 52 independent test windows from four recordings. It is a statement about how separable these spectral features are on this data, not a claim that bearing diagnosis is solved in general.

## 3. Gap

Most windowed vibration-classification work splits data the naive way: cut a long recording into windows, then shuffle the windows and split them at random. That is a leakage flaw, and it is exactly what the first version of this notebook did.

The four recordings here are only 4 seconds long each. Windows drawn from the same recording are near-duplicates of each other — neighbouring windows share most of their samples and the same fault signature, the same sensor, the same operating point. A random stratified split therefore puts near-identical windows on both sides of the split: in the original random split, 368 overlapping windows came from only 4 recordings and 94.6% of test windows shared 50% of their samples with training windows. A model evaluated that way is not recognising a fault; it is recognising a recording it has already seen. The reported accuracy measures memorisation, not generalisation.

What was missing was a split that respects time: train on one part of each recording's timeline and test on a later part, with a guard gap between them so no sample — and no window — can appear on both sides.

## 4. Innovation

The fix is a **per-excerpt timeline split with a guard gap**, applied separately to each of the four recordings:

- Each 4-second excerpt (48,000 samples) is split on its own timeline: the **first 70%** (samples 0–33,599) is the training portion and the **last 30%** is the testing portion.
- A **one-window guard gap of 1,024 samples** sits between them: the test portion starts at sample 34,624, so the last training window (ending at sample 32,768) and the first test window (starting at sample 34,624) are separated by a full window that belongs to neither side.
- Windows are **non-overlapping** (window 1,024 samples, hop 1,024) inside each portion, so no two windows share a sample at all.

The split is a mask on the `split` column of the window table (`train` / `test`), not a random shuffle — `train_test_split` is never called. Zero shared samples between train and test holds by construction, and every class keeps the same 32/13 train/test window counts, so the split is both leakage-free and balanced.

## 5. Methodology

1. **Load** the four local CSV files (`normal.csv`, `ball_fault_007.csv`, `inner_race_007.csv`, `outer_race_007.csv`), each with columns `sample` and `vibration`, 48,000 rows.
2. **Explore** the raw signals: per-class descriptive statistics, missing-value and duplicate checks, amplitude histograms, boxplots, full-excerpt FFT spectra, RMS by class, spectral centroid and dominant frequency, Hilbert-envelope statistics, crest factor, zero-crossing rate, peak-to-peak and energy.
3. **Window** each excerpt into non-overlapping 1,024-sample windows and compute 21 features per window: mean, std, RMS, peak, peak-to-peak, crest factor, kurtosis, skewness, zero-crossing rate, energy, five FFT band-energy shares (0–1 kHz, 1–2 kHz, 2–3 kHz, 3–4 kHz, 4–6 kHz), dominant frequency, spectral centroid, spectral entropy, envelope RMS, envelope peak and envelope kurtosis.
4. **Split** by the per-excerpt timeline rule in Section 4 (first 70% train, one-window guard gap, last 30% test), giving 128 training and 52 test windows. The window table is saved as `features.csv` (180 rows).
5. **Clean** the window table: replace infinities, drop rows with missing feature values (0 found, 0 rows removed), confirm 0 duplicate window rows.
6. **Encode** the four fault labels (Ball fault = 0, Inner race fault = 1, Normal = 2, Outer race fault = 3).
7. **Baseline**: a most-frequent-class dummy classifier (test accuracy 0.25).
8. **Train** Random Forest (300 trees, `random_state=42`) and XGBoost (300 trees, max depth 5, learning rate 0.1, subsample 0.9, colsample_bytree 0.9, `random_state=42`).
9. **Validate** with 5-fold stratified cross-validation on the training windows only, plus a learning curve (3-fold, 5 training sizes).
10. **Evaluate** on the 52 held-out test windows: accuracy, macro precision, recall, F1, macro one-vs-rest ROC-AUC, classification report, confusion matrices, ROC curves, XGBoost feature importance, learning curve and permutation importance on the test set. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are vibration recordings from the Case Western Reserve University (CWRU) Bearing Data Center — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| Recordings (excerpts) | 4 — Normal, Ball fault, Inner race fault, Outer race fault |
| Fault size | 0.007 inch (ball, inner race, outer race) |
| Sensor | Drive-end accelerometer |
| Sampling rate | 12 kHz |
| Speed / load | About 1770 rpm, 1 HP load |
| Length per excerpt | 4 seconds, 48,000 samples |
| Combined raw rows | 192,000 (4 × 48,000) |
| Missing values (raw) | 0 |
| Duplicate rows (raw) | 0 |
| Window size / hop | 1,024 / 1,024 samples (non-overlapping) |
| Windows total | 180 (45 per class) |
| Train windows | 128 (32 per class) |
| Test windows | 52 (13 per class) |
| Features per window | 21 |
| Guard gap | 1,024 samples between train and test timelines |

Raw vibration levels differ sharply by class, which is why the features separate so well. RMS vibration: Normal 0.0659, Ball fault 0.1408, Inner race fault 0.2813, Outer race fault 1.0598. Peak-to-peak: 0.48, 1.24, 3.11, 10.53. Signal energy: 208.77, 952.12, 3798.51, 53916.42. Spectral centroid (Hz): Normal 1165.7, Ball fault 782.5, Inner race fault 947.4, Outer race fault 891.2. Dominant frequency (Hz): Normal 90.0, Ball fault 762.8, Inner race fault 645.0, Outer race fault 717.5.

![Vibration amplitude distribution by fault class](figures/amplitude-distribution.png)

![Vibration amplitude boxplot by fault class](figures/amplitude-boxplot.png)

![Mean FFT spectrum by fault class](figures/fft-spectrum.png)

![RMS vibration by fault class](figures/rms-by-class.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 52)

| Model | Train accuracy | CV accuracy (5-fold, train only) | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) |
|---|---|---|---|---|---|---|---|
| RandomForest | 1.0 | 1.000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| XGBoost | 1.0 | 0.984 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Best model by test accuracy: **RandomForest**. The most-frequent-class dummy baseline scores **0.25** on the test set.

### Cross-validation folds

| Model | CV accuracy per fold | CV mean | CV std |
|---|---|---|---|
| RandomForest | 1.0, 1.0, 1.0, 1.0, 1.0 | 1.000 | 0.0000 |
| XGBoost | 1.0, 1.0, 1.0, 0.96, 0.96 | 0.984 | 0.0196 |

### Classification report — RandomForest, test set (n = 52)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Ball fault | 1.0000 | 1.0000 | 1.0000 | 13 |
| Inner race fault | 1.0000 | 1.0000 | 1.0000 | 13 |
| Normal | 1.0000 | 1.0000 | 1.0000 | 13 |
| Outer race fault | 1.0000 | 1.0000 | 1.0000 | 13 |
| **Accuracy** | | | **1.0000** | **52** |
| Macro avg | 1.0000 | 1.0000 | 1.0000 | 52 |
| Weighted avg | 1.0000 | 1.0000 | 1.0000 | 52 |

Both confusion matrices are perfectly diagonal (13 correct per class, 0 off-diagonal), and both models reach macro ROC-AUC 1.0.

![Confusion matrices, RandomForest (left) and XGBoost (right)](figures/confusion-matrices.png)

![ROC curves, one-vs-rest, test set](figures/roc-curves.png)

### Feature importance (XGBoost, gain)

| Feature | Importance |
|---|---|
| spectral_centroid | 0.267 |
| rms | 0.156 |
| crest_factor | 0.114 |
| std | 0.103 |
| envelope_kurtosis | 0.089 |
| zero_crossing_rate | 0.076 |
| band_0_1k | 0.070 |
| peak | 0.034 |
| mean | 0.034 |
| kurtosis | 0.031 |
| band_1_2k | 0.009 |
| peak_to_peak | 0.008 |
| envelope_peak | 0.006 |
| dominant_freq | 0.002 |
| band_2_3k | 0.001 |
| energy, skewness, band_3_4k, band_4_6k, envelope_rms, spectral_entropy | 0.000 each |

Spectral centroid is the single most informative feature, followed by RMS and crest factor — the fault classes separate mainly in the frequency domain and in overall vibration level.

![XGBoost feature importance (top 10)](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 128 training windows only. Random Forest scores 1.0 on every fold (mean 1.000, std 0.0000); XGBoost scores 1.0, 1.0, 1.0, 0.96, 0.96 (mean 0.984, std 0.0196). CV and test accuracy agree within 0.016 for both models, so the test result is not a lucky split.
- **Train/test gap:** Random Forest train 1.0, test 1.0, gap 0.0. XGBoost train 1.0, test 1.0, gap 0.0. Quality-gate verdict printed by the notebook: **ok**.
- **Overfit / underfit verdict:** neither. Train, CV and test accuracy are all at (or within 0.016 of) 1.0, the learning curve's validation accuracy climbs steadily from 0.2499 (8 windows) to 1.0 (85 windows) while training accuracy stays at 1.0, and there is no train–validation divergence. The models are not overfitting — the 21 features genuinely separate these four classes on this data.
- **Honest reading of 1.0000:** the score is real under the stated protocol, and its limits are the protocol's limits. The test set is 52 windows from the same four recordings the training windows came from (later in time, sharing no samples), a single operating point (~1770 rpm, 1 HP), a single fault size (0.007 inch) and a single sensor position. A perfect score here means these spectral features separate these four conditions cleanly; it does not prove the model would generalise to other speeds, loads, fault sizes or machines. The small test set (n = 52) also means the confidence interval around 1.0 is wide.
- **Permutation importance caveat:** on the test set, permuting any single feature leaves Random Forest test accuracy at 1.0, so all 21 permutation importances print as 0.0. That does not mean the features are useless — it means the classes are so separable that no single feature is a single point of failure. Read it together with the XGBoost gain ranking above, not on its own.
- **Data quality:** 0 missing values and 0 duplicate rows in both the raw signals and the window table; cleaning removed 0 rows.

![Learning curve — RandomForest](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (RandomForest, test accuracy 1.0) live on the first 3 held-out test windows, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Normal | Normal | CORRECT |
| 2 | Normal | Normal | CORRECT |
| 3 | Normal | Normal | CORRECT |

**Correct: 3 / 3.** (The first three test windows in order are all Normal — test windows are grouped by class, Normal first — so this demo checks the model on three consecutive Normal windows from the later part of the Normal recording's timeline.)

## 10. Future plan

1. **More recordings:** add further excerpts per class, other fault sizes (0.014 and 0.021 inch), other speeds and loads, and the fan-end accelerometer, so the test set measures generalisation across operating conditions rather than across time within four recordings.
2. **Leave-one-recording-out validation:** hold out an entire recording as the test set, the strictest version of the timeline-split idea.
3. **Raw-signal models:** compare the 21 hand-built features against a 1-D convolutional model on raw windows, keeping the same timeline split so the comparison is fair.
4. **Window-size study:** test 512, 2048 and 4096-sample windows and overlapping vs non-overlapping hops, measuring the accuracy / guard-gap trade-off.
5. **Feature pruning:** drop the six zero-gain features and re-check CV and test accuracy; keep only what the model uses.
6. **Severity and remaining-life estimation:** move from classification to fault-size regression and remaining-useful-life prediction once more recordings exist.

## 11. References

- Case Western Reserve University Bearing Data Center — drive-end accelerometer vibration recordings, 12 kHz sampling, 0.007-inch seeded faults, about 1770 rpm, 1 HP load. (Data provenance; the four excerpts used here are shipped as local CSV files alongside the notebook.)
- Scikit-learn — RandomForestClassifier, StratifiedKFold cross-validation, learning curves, permutation importance, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- SciPy — Hilbert transform for envelope features; kurtosis and skewness statistics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `52-bearing-fault-diagnosis-github.ipynb` — 35 code cells, all executed with stored outputs (execution counts 1–35, 0 errors). Run top to bottom; it regenerates `features.csv` (180 rows) and `results_summary.csv` from the four recording CSVs.
- **Files needed in the same folder:** `normal.csv`, `ball_fault_007.csv`, `inner_race_007.csv`, `outer_race_007.csv` (each 48,000 rows, columns `sample` and `vibration`). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, SciPy, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the forest, XGBoost, cross-validation folds and permutation importance, so a rerun gives the same numbers.
- **Split rule (exact):** window 1,024 samples, hop 1,024; per excerpt, train = windows fully inside the first 70% of the timeline (samples 0–33,599), test = windows starting at or after sample 34,624 (one-window guard gap of 1,024 samples). Train 128 windows, test 52 windows, 32/13 per class.
- **Expected outputs:** Random Forest test accuracy 1.0000 with CV 1.0; XGBoost test accuracy 1.0 with CV 0.984; dummy baseline 0.25; quality-gate verdict `ok`; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
