# Model Family Comparison

Candidates are selected independently for each task using validation PR-AUC (binary) or validation macro F1 (multiclass). Test results are reported after selection and were not used to select a model or threshold.

BRFSS results describe classification of self-reported prior diagnoses, not prospective disease onset or clinical diagnosis. The chart reports each task separately; metrics are not pooled across datasets.

## Results

### diabetes

Task: binary; selection metric: validation PR-AUC; validation leader: **Linear SVM**.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.7090 | 0.7768 | 0.7672 | 6.764 |
| Random forest | completed | 0.6885 | 0.7526 | 0.7586 | 0.216 |
| XGBoost | completed | 0.6898 | 0.7448 | 0.7155 | 1.110 |
| Linear SVM | completed | 0.7105 | 0.7761 | 0.7759 | 0.007 |
| Neural network (MLP) | completed | 0.4847 | 0.4739 | 0.5431 | 0.035 |

Note: the current input differs from the saved legacy training-config hash. This comparison uses a newly recreated deterministic split and retrains the logistic baseline; do not compare its metrics directly with the older saved report.

### heart

Task: multiclass; selection metric: validation macro F1; validation leader: **Random forest**.

| Model | Status | Validation macro_f1 | Test macro_f1 | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.4031 | 0.3712 | 0.5145 | 0.269 |
| Random forest | completed | 0.4321 | 0.2847 | 0.4855 | 0.237 |
| XGBoost | completed | 0.4001 | 0.3728 | 0.5942 | 0.182 |
| Linear SVM | completed | 0.4161 | 0.3661 | 0.5217 | 0.019 |
| Neural network (MLP) | completed | 0.3362 | 0.1916 | 0.4275 | 0.058 |

Note: the current input differs from the saved legacy training-config hash. This comparison uses a newly recreated deterministic split and retrains the logistic baseline; do not compare its metrics directly with the older saved report.

### kidney

Task: binary; selection metric: validation PR-AUC; validation leader: **Logistic regression**.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 1.0000 | 1.0000 | 1.0000 | 0.067 |
| Random forest | completed | 1.0000 | 1.0000 | 1.0000 | 0.166 |
| XGBoost | completed | 1.0000 | 1.0000 | 1.0000 | 0.023 |
| Linear SVM | completed | 1.0000 | 1.0000 | 1.0000 | 0.010 |
| Neural network (MLP) | completed | 0.9687 | 0.9298 | 0.8333 | 0.017 |

Validation metric tie: Logistic regression, Random forest, XGBoost, Linear SVM.

Caution: validation and test PR-AUC are both 1.0 for multiple models on this small legacy dataset. Treat this as a leakage/data-duplication investigation signal, not evidence of expected generalization.

Note: the current input differs from the saved legacy training-config hash. This comparison uses a newly recreated deterministic split and retrains the logistic baseline; do not compare its metrics directly with the older saved report.

### brfss_diabetes

Task: binary; selection metric: validation PR-AUC; validation leader: **XGBoost**.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.3841 | 0.3714 | 0.7512 | 8.609 |
| Random forest | completed | 0.3945 | 0.3849 | 0.7705 | 72.871 |
| XGBoost | completed | 0.4064 | 0.3935 | 0.7704 | 3.223 |
| Linear SVM | completed | 0.3845 | 0.3714 | 0.7580 | 1.931 |
| Neural network (MLP) | completed | 0.4025 | 0.3859 | 0.7765 | 4.250 |
| HistGradientBoosting | completed | 0.4055 | 0.3926 | 0.7843 | 5.165 |

### brfss_heart

Task: binary; selection metric: validation PR-AUC; validation leader: **XGBoost**.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.3107 | 0.3144 | 0.8452 | 7.797 |
| Random forest | completed | 0.3064 | 0.3113 | 0.8478 | 74.117 |
| XGBoost | completed | 0.3165 | 0.3219 | 0.8186 | 3.202 |
| Linear SVM | completed | 0.3101 | 0.3140 | 0.8478 | 1.874 |
| Neural network (MLP) | completed | 0.3102 | 0.3171 | 0.8374 | 4.753 |
| HistGradientBoosting | completed | 0.3158 | 0.3214 | 0.8523 | 3.793 |

### brfss_kidney

Task: binary; selection metric: validation PR-AUC; validation leader: **XGBoost**.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.1584 | 0.1696 | 0.8618 | 7.712 |
| Random forest | completed | 0.1533 | 0.1612 | 0.8788 | 67.083 |
| XGBoost | completed | 0.1651 | 0.1729 | 0.8861 | 2.881 |
| Linear SVM | completed | 0.1580 | 0.1692 | 0.8528 | 1.606 |
| Neural network (MLP) | completed | 0.1527 | 0.1574 | 0.8552 | 3.561 |
| HistGradientBoosting | completed | 0.1645 | 0.1718 | 0.8809 | 2.820 |

## Artifacts and Protocol

Machine-readable metrics include input and split hashes, class counts, dropped columns, leakage-guard findings, candidate parameters, runtime, validation/test results, and failures. Candidate pipelines are saved separately from serving artifacts. Test scores are for final reporting only.

![Per-task model comparison](../../reports/figures/model-comparison.png)
