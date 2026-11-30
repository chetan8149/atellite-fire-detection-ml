# Satellite Fire Detection Analysis and Machine Learning

An MCA-level Python project using satellite active-fire observations for EDA, feature engineering, PCA, classification of observed detection categories, and Fire Radiative Power (FRP) regression.

## Dataset facts

The supplied CSV contains **71,399 rows and 15 columns**, covering **1 October 2025 to 30 November 2025**. It has no missing values or exact duplicate rows. satellite (N20), instrument (VIIRS), and version (2) are constant and excluded from predictive features.

Observed type counts: 0 = 54,892; 2 = 16,328; 3 = 179. Type 1 is absent. The target is imbalanced. acq_time is HHMM and is parsed into hour/minute.

**Important limitation:** every row is an active-fire/hotspot detection. There are no labelled non-fire/background examples. This dataset cannot train a valid fire-versus-no-fire classifier. The classification task studies the supplied type category; the regression task estimates frp. Neither is a validated fire-occurrence forecast.

## Run notebooks in order

1. 01_data_understanding.ipynb – inspect shape, data types, statistics, quality and categories.
2. 02_eda.ipynb – distributions, boxplots, brightness vs FRP, category analysis, correlation, time and geographic plots.
3. 03_preprocessing_feature_engineering.ipynb – date/time features, outlier flags, encoding, splitting and scaling.
4. 04_pca_dimensionality_reduction.ipynb – PCA and 95% explained variance.
5. 05_classification_models.ipynb – Dummy, Logistic Regression, KNN, Decision Tree, Random Forest, AdaBoost, RBF-SVM.
6. 06_frp_regression.ipynb – baseline, Linear Regression, KNN, Decision Tree, Random Forest, AdaBoost.
7. 07_model_comparison_and_conclusion.ipynb – compare results and write conclusions.

## Structure

- dataset/ – copy the CSV here locally
- notebooks/ – seven step-by-step notebooks
- src/ – reusable data and modeling helpers
- results/model_metrics/ – initial classification and regression metrics
- reports/ – report template and initial experiment results

## Setup (Ubuntu/Linux)

```bash
git clone https://github.com/chetan8149/atellite-fire-detection-ml.git
cd atellite-fire-detection-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy fire_archive_J1V-C2_790572.csv into dataset/, then run jupyter notebook. Open notebook 01 and run cells from top to bottom. The raw CSV is intentionally excluded from Git; check its redistribution rights before publishing it.

## Modeling notes

- Fit encoders and scalers only on training data; modeling helpers use scikit-learn pipelines.
- Class 3 has only 179 examples; report macro-F1, balanced accuracy and class-wise metrics, not accuracy alone.
- KNN/SVM and some regression models use smaller training samples for laptop-friendly execution; notebooks record sample sizes.
- Outlier flags are for investigation. Do not automatically remove high-FRP detections.
- A random split may share dates and nearby locations across train/test. Use date- or region-held-out validation before making generalization claims.

See reports/experiment_results.md and reports/final_report_template.md.
