# Bearing Fault Diagnosis — Explainable Time-Frequency Classification
An ML notebook, with a full 30-cell EDA,
time-frequency fault diagnosis on bearing vibration and SHAP explanations.
- **Dataset:** CWRU bearing vibration recordings — drive-end accelerometer, 12 kHz, ~1,770 rpm; 4 classes (Normal, Ball fault 0.007 in, Inner race fault 0.007 in, Outer race fault 0.007 in), one 4-second excerpt per class, cut into 368 windows of 1,024 samples with 21 time-frequency features each
- **Notebook:** `bearing-fault-diagnosis.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=74 windows, seed 42)
RandomForest scores 1.0000 (74/74) and XGBoost 0.9865 (73/74) on the test windows.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC (macro, OvR) |
|---|---|---|---|---|
| RandomForest | **1.0000** | 1.0000 | 1.0000 | — |
| XGBoost | 0.9865 | 0.9861 | 0.9861 | 0.9995 |
| Majority baseline | 0.2568 | 0.2500 | 0.0000 | — |
Per class, XGBoost: Ball 1.00/1.00/1.00, Inner race 0.95/1.00/0.97, Normal 1.00/1.00/1.00, Outer race 1.00/0.94/0.97 (precision/recall/F1). Its single error is one outer-race window predicted as inner-race. 5-fold CV (training set): XGBoost mean 0.9966, RandomForest mean 1.0000. SHAP top feature: window `std` (mean |SHAP| 1.3281), then envelope kurtosis (0.5126).
**Read plainly:** the scores are near-perfect because train and test windows come from the same four 4-second excerpts with 50% overlap — the models classify windows within these recordings, they do not prove diagnosis of unseen bearings. See `REPORT.md` §5 and §8.
## Graphs
![RMS by class](outputs/figures/eda09_rms_by_class.png)
![Waveforms by class](outputs/figures/eda08_waveforms_by_class.png)
![Band shares](outputs/figures/eda18_band_shares.png)
![Confusion matrix XGBoost](outputs/figures/confusion_matrix_xgb.png)
![SHAP importance](outputs/figures/shap_importance.png)
![ROC curves](outputs/figures/roc_curves.png)
## What's inside
- `bearing-fault-diagnosis.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
window feature extraction, XGBoost and RandomForest training, CV, SHAP explanations, ROC and learning curves
- `data/normal.csv`, `data/ball_fault_007.csv`, `data/inner_race_007.csv`, `data/outer_race_007.csv` — vibration excerpts (48,000 samples each)
- `outputs/figures/` — 21 PNG charts
- `outputs/tables/` — 24 CSV tables (model comparison, CV, classification report, SHAP, …)
## How to run
```bash
cd 52-bearing-fault-diagnosis
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
bearing-fault-diagnosis.ipynb \
--output bearing-fault-diagnosis.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
