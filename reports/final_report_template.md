# Final Project Report

## 1. Abstract
Summarize dataset, EDA, models and actual results after running the notebooks.

## 2. Problem Statement and Objectives
- Explore satellite active-fire observations and spatial/temporal patterns.
- Study feature distributions and relationships.
- Classify observed `type` categories.
- Estimate Fire Radiative Power (FRP).

## 3. Dataset
71,399 rows, 15 columns, 1 October–30 November 2025. No missing values or exact duplicate rows. `satellite`, `instrument`, and `version` are constant. Type counts: 0=54,892; 2=16,328; 3=179; type 1 absent.

## 4. EDA
Insert plots and interpretations from notebook 02.

## 5. Preprocessing and Feature Engineering
Explain HHMM parsing, cyclic time features, encoding, scaling and outlier investigation.

## 6. PCA
Report component count retaining 95% variance and interpret PC1/PC2.

## 7. Classification
Report train/test strategy, class-wise precision/recall/F1, confusion matrix and macro-F1 comparison.

## 8. FRP Regression
Report MAE, MSE, RMSE, R² and residual analysis.

## 9. Conclusion and Future Work
Use actual notebook results. Discuss cross-validation, date/region holdout, and external data.

## 10. Limitations
This file contains active-fire detections only, no labelled non-fire/background records. It cannot by itself train fire-vs-no-fire classification. It covers only two months, one satellite/instrument/version, and has an imbalanced type target. Random split performance does not prove generalization.