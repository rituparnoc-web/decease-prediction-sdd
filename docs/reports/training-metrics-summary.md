# Training Metrics Summary

Total datasets: 6

## Binary Datasets

| dataset | model | rows_used | best_C | val_f1 (serving threshold) | test_f1 (serving threshold) | test_f1 (0.5) | val_roc_auc | test_roc_auc | val_pr_auc | test_pr_auc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brfss_diabetes | hist_gradient_boosting_access_features_sigmoid_calibrated | 441934 | - | 0.4644 | 0.4593 | 0.1849 | 0.8158 | 0.8127 | 0.4163 | 0.4049 |
| brfss_heart | hist_gradient_boosting_access_features_sigmoid_calibrated | 452464 | - | 0.3882 | 0.3958 | 0.0501 | 0.8277 | 0.8334 | 0.3258 | 0.3322 |
| brfss_kidney | hist_gradient_boosting_access_features_sigmoid_calibrated | 455691 | - | 0.2521 | 0.2599 | 0.0000 | 0.7931 | 0.8015 | 0.1744 | 0.1785 |
| diabetes | logistic_regression | 768 | 1.0000 | 0.6889 | 0.6750 | 0.6750 | 0.8303 | 0.8452 | 0.7090 | 0.7768 |
| kidney | logistic_regression | 200 | 1.0000 | 0.9565 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## BRFSS Threshold Results

The first table reports F1 at the configured serving threshold: BRFSS uses its validation-selected threshold, while legacy logistic baselines use the estimator's default decision rule. The separate test_f1 (0.5) column shows the BRFSS test result at a 0.5 probability threshold. ROC-AUC and PR-AUC are threshold-free. BRFSS thresholds are selected on validation data and then frozen for test reporting; the precision-oriented candidate maximizes precision subject to validation recall >= 0.50.

| dataset | selected threshold | test F1 | test precision | test recall | precision candidate threshold | candidate test precision | candidate test recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| brfss_diabetes | 0.2335 | 0.4593 | 0.3604 | 0.6331 | 0.2979 | 0.4046 | 0.4944 |
| brfss_heart | 0.1966 | 0.3958 | 0.3064 | 0.5587 | 0.2150 | 0.3192 | 0.5162 |
| brfss_kidney | 0.1153 | 0.2599 | 0.1769 | 0.4895 | 0.1097 | 0.1722 | 0.5142 |

## Multiclass Datasets

| dataset | rows_used | best_C | val_f1_macro | test_f1_macro | val_roc_auc_ovr_macro | test_roc_auc_ovr_macro |
|---|---:|---:|---:|---:|---:|---:|
| heart | 920 | 0.1000 | 0.4031 | 0.3712 | 0.7882 | 0.7874 |
