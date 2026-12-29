# Model Family Comparison

Candidates are selected independently for each task using validation PR-AUC (binary) or validation macro F1 (multiclass). Test results are reported after selection and were not used to select a model or threshold.

BRFSS results describe classification of self-reported prior diagnoses, not prospective disease onset or clinical diagnosis. The NHANES anemia task uses a threshold-derived cross-sectional label. Each task is reported separately; metrics are not pooled across datasets.
Public dataset sources, target rules, and limitations are documented in [PUBLIC-DISEASE-BENCHMARKS.md](../datasets/PUBLIC-DISEASE-BENCHMARKS.md).

## Results

### uci_liver

Task: binary; selection metric: validation PR-AUC; validation leader: **Random forest**.

583-row single-source benchmark; treat this as exploratory, not independent clinical validation.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.9015 | 0.9160 | 0.7614 | 9.172 |
| Random forest | completed | 0.9026 | 0.8982 | 0.6818 | 0.318 |
| XGBoost | completed | 0.8876 | 0.8959 | 0.7045 | 1.148 |
| Linear SVM | completed | 0.8989 | 0.9142 | 0.7500 | 0.017 |
| Neural network (MLP) | completed | 0.7943 | 0.7617 | 0.7159 | 0.046 |

Note: this public benchmark has no pre-existing project training config; the documented fixed-seed split was created for this comparison.

### uci_parkinsons

Task: binary; selection metric: validation PR-AUC; validation leader: **Logistic regression**.

195 voice recordings from a small number of subjects; splits are subject-disjoint, but each held-out group has limited support.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 1.0000 | 0.9426 | 0.6364 | 0.113 |
| Random forest | completed | 0.9968 | 0.9175 | 0.6364 | 0.276 |
| XGBoost | completed | 0.9983 | 0.9311 | 0.6364 | 0.052 |
| Linear SVM | completed | 1.0000 | 0.9128 | 0.6364 | 0.014 |
| Neural network (MLP) | completed | 0.9854 | 0.9728 | 0.7273 | 0.033 |

Validation metric tie: Logistic regression, Linear SVM.

Note: this public benchmark has no pre-existing project training config; the documented fixed-seed split was created for this comparison.

### uci_breast

Task: binary; selection metric: validation PR-AUC; validation leader: **Logistic regression**.

Features summarize digitized fine-needle-aspirate images; they are not routine questionnaire or general patient measurements.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.9939 | 0.9981 | 0.9884 | 0.148 |
| Random forest | completed | 0.9889 | 0.9982 | 0.9884 | 0.359 |
| XGBoost | completed | 0.9910 | 1.0000 | 1.0000 | 0.155 |
| Linear SVM | completed | 0.9760 | 0.9938 | 0.9419 | 0.013 |
| Neural network (MLP) | completed | 0.9657 | 0.9953 | 0.8721 | 0.060 |

Note: this public benchmark has no pre-existing project training config; the documented fixed-seed split was created for this comparison.

### nhanes_anemia

Task: binary; selection metric: validation PR-AUC; validation leader: **Logistic regression**.

Anemia is defined from contemporaneous hemoglobin cutoffs; correlated CBC indices can reconstruct this label. This is classification of measured status, not future-risk prediction. Survey weights are excluded from predictors and these metrics are unweighted.

| Model | Status | Validation pr_auc | Test pr_auc | Test accuracy | Fit seconds |
|---|---|---:|---:|---:|---:|
| Logistic regression | completed | 0.9998 | 0.9979 | 0.9918 | 0.449 |
| Random forest | completed | 0.9527 | 0.9553 | 0.9778 | 0.626 |
| XGBoost | completed | 0.9923 | 0.9901 | 0.9883 | 0.291 |
| Linear SVM | completed | 0.9977 | 0.9956 | 0.9907 | 0.050 |
| Neural network (MLP) | completed | 0.6178 | 0.7429 | 0.9125 | 0.438 |

Note: this public benchmark has no pre-existing project training config; the documented fixed-seed split was created for this comparison.

## Artifacts and Protocol

Machine-readable metrics include input and split hashes, class counts, dropped columns, leakage-guard findings, candidate parameters, runtime, validation/test results, and failures. Candidate pipelines are saved separately from serving artifacts. Test scores are for final reporting only.

![Per-task model comparison](../../reports/figures/public-disease-model-comparison.png)
