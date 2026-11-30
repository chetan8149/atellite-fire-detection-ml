# Initial Experiment Results

Results from the supplied CSV using an 80/20 random split (random_state=42). These are educational baselines, not operational validation.

## Classification – observed type category

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Decision Tree | 0.9645 | 0.9239 | **0.8732** |
| Random Forest | 0.9459 | 0.7662 | 0.8055 |
| KNN (15k sample) | 0.9138 | 0.5971 | 0.5884 |
| RBF SVM (6k sample) | 0.8922 | 0.6317 | 0.5871 |
| AdaBoost | 0.9010 | 0.5684 | 0.5720 |
| Logistic Regression | 0.7950 | 0.6362 | 0.5016 |
| Dummy baseline | 0.7688 | 0.3333 | 0.2898 |

Decision Tree class-wise test metrics: type 0 precision 0.99 / recall 0.96 / F1 0.98 (10,978 test rows); type 2 0.88 / 0.98 / 0.93 (3,266); type 3 0.62 / 0.83 / 0.71 (36). The rare class metrics are unstable due to small support.

## FRP regression

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 1.3271 | **3.1947** | **0.4039** |
| Random Forest (log1p target) | **1.2544** | 3.2495 | 0.3833 |
| Decision Tree | 1.4636 | 3.4339 | 0.3113 |
| KNN (6k sample) | 1.5084 | 3.4652 | 0.2987 |
| Linear Regression | 1.5957 | 3.5108 | 0.2801 |
| AdaBoost Regressor | 1.7857 | 3.6577 | 0.2186 |
| Median baseline | 2.0632 | 4.2363 | -0.0482 |

Ordinary Random Forest had lowest RMSE and highest R²; log-target RF had slightly lower MAE. Metric choice changes which model appears best.

## Limitations
- Active-fire detections only; no non-fire/background rows.
- 61 dates across two months and one satellite/instrument/version.
- Imbalanced type labels; class 3 has only 179 rows, type 1 is absent.
- Random split can put nearby/time-related observations in train and test. Use date/region holdout for stronger generalization claims.
- Some models use training subsets for laptop-friendly runtime; check sample sizes in notebook output.