# Satellite Fire Detection Analysis and Machine Learning

An MCA-level Python project using satellite active-fire observations for exploratory data analysis (EDA), feature engineering, classification experiments on observed detection categories, and Fire Radiative Power (FRP) regression.

## Dataset

Copy the supplied CSV to `dataset/fire_archive_J1V-C2_790572.csv`.

The inspected dataset has **71,399 rows and 15 columns**, covers **1 October 2025 to 30 November 2025**, and contains no missing values or exact duplicate rows. The `satellite`, `instrument`, and `version` columns are constant in this file and should not be used as predictive features.

Observed `type` counts: 0 = 54,892; 2 = 16,328; 3 = 179. Type 1 is absent. The target is imbalanced. `confidence` contains n/l/h; `daynight` contains D/N. `acq_time` is HHMM (e.g. 1345 = 13:45), not a continuous numeric measurement. FRP extremes must be investigated, not automatically deleted.

**Scope limitation:** all rows are active-fire/hotspot detections; there are no labelled non-fire observations. This CSV alone cannot train a valid fire-versus-no-fire classifier. We will study observed `type` categories and predict `frp`, with careful interpretation and external validation limitations.

## Workflow

1. Data understanding and quality checks
2. Univariate, bivariate, multivariate and geographic EDA
3. Date/time parsing and feature engineering
4. Outlier investigation using IQR and Z-score
5. Encoding, train/test split and scaling (fit transformations on training data only)
6. PCA and feature-selection experiments
7. Classification: KNN, multiclass Logistic Regression where suitable, SVM, Decision Tree, Random Forest, AdaBoost
8. Regression: Linear Regression, KNN Regressor, Decision Tree Regressor, Random Forest Regressor
9. Evaluation, model comparison, interpretation and final report

We will not force every algorithm onto every target. Report class-wise precision/recall/F1 for imbalanced classification and MAE/RMSE/R² for regression. Avoid target leakage.

## Structure

- `dataset/`: local source CSV
- `notebooks/`: step-by-step Jupyter notebooks
- `src/`: reusable Python modules (later phases)
- `results/`: generated graphs and metrics
- `reports/`: final report

## Setup (Ubuntu/Linux)

```bash
git clone https://github.com/chetan8149/atellite-fire-detection-ml.git
cd atellite-fire-detection-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy the CSV into `dataset/`, then run `jupyter notebook` and open `notebooks/01_data_understanding.ipynb`.

## Reproducibility

- Keep the original CSV unchanged.
- Split data before fitting scalers, imputers, encoders, feature selectors or PCA.
- Use stratification where class counts allow it; the 179-row minority class needs special care.
- Do not claim general fire-risk forecasting from this limited two-month detection-only sample.

## Progress

- [x] Repository foundation and project plan
- [x] Initial data-understanding notebook
- [ ] Complete EDA
- [ ] Preprocessing and feature engineering
- [ ] Outlier and scaling experiments
- [ ] PCA
- [ ] Classification and regression
- [ ] Model comparison and final report
