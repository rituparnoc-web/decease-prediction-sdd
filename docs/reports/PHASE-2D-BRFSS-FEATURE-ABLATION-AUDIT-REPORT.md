# Phase 2D report: archived BRFSS feature-ablation audit

Status: completed as a retrospective audit. No models were fitted, calibrated,
predicted, or rescored. The historical comparison had already exposed its
validation and test results; the test figures below are archival descriptions,
not new held-out evidence.

## Question and interpretation

For each BRFSS 2024 self-reported target, this audit compares the archived
unweighted HistGradientBoosting (HGB) candidate using the baseline 12 features
with the archived unweighted HGB candidate using those same features plus
`PERSDOC3`, `MEDCOST1`, and `CHECKUP1`. Deltas are **15-feature minus
12-feature**. Outcomes are separate respondent cohorts; do not aggregate or
rank them as exchangeable tasks.

These are descriptive model-comparison differences, not causal effects of
healthcare access. BRFSS diagnoses are self-reported and cross-sectional;
access/checkup responses can reflect diagnosis awareness or healthcare contact
as well as underlying health.

## Provenance and audit controls

- Source: CDC BRFSS 2024 annual respondent file, via QuackRFSS revision
  `4bfe403a04fea665db5b8495194d0f82471753dc`; source SHA-256
  `652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6`.
- Frozen retrospective protocol SHA-256:
  `f379f3bf492b53680eb00faf0ed6c4ae20a991e88ae4e53a31d32caa27001a52`.
- The run verified 32 input artifacts, including the source parquet, prepared
  task inputs, saved configurations and feature schemas, candidate pipelines,
  archived reports, protocol, and comparison implementation. All prepared
  input hashes matched their saved configurations; all split fingerprints
  were present.
- The saved candidate pipelines expose the exact 12- and 15-feature schemas.
  Their shared HGB settings were learning rate `0.1`, `max_iter=150`,
  `max_leaf_nodes=15`, `l2_regularization=1.0`, `class_weight="balanced"`,
  early stopping enabled, and `random_state=42`. The archived threshold
  selection rule was validation F1 maximization, choosing the highest threshold
  among ties.
- The historical comparison source creates one train/validation/test
  partition per task, validates it against the saved split fingerprints, and
  selects expanded rows using the same baseline train/validation/test indices.
  The expanded labels are checked against the baseline labels before fitting.
  Candidate-specific split fingerprints are not embedded in the model files;
  common split usage is supported by this shared source execution path and
  saved task fingerprints.
- The audit loaded candidate files only for pipeline metadata. It read no
  row-level validation or test values and called no fitting, prediction,
  calibration, threshold-selection, or scoring methods.
- All raw comparison values in the audit JSON reconcile exactly to the
  archived comparison JSON. Metric differences were recomputed arithmetically;
  specificity was derived from the saved 2-by-2 confusion matrices and
  false-positive rate as `1 - specificity`. No confidence interval, p-value,
  or paired uncertainty estimate was manufactured.

### Cohorts

| Task | Target and positive class | Included codes | Excluded codes | Rows | Positive prevalence |
|---|---|---|---|---:|---:|
| Diabetes | `DIABETE4`, self-reported diabetes | 1 => 1; 3 => 0 | 2, 4, 7, 9 | 441,934 | 0.148911 |
| Heart | `_MICHD`, self-reported MI or coronary heart disease | 1 => 1; 2 => 0 | none | 452,464 | 0.093574 |
| Kidney | `CHCKDNY2`, self-reported kidney disease | 1 => 1; 2 => 0 | 7, 9 | 455,691 | 0.052122 |

The 12 baseline features are `_AGE80`, `PHYSHLTH`, `MENTHLTH`, `_BMI5`,
`GENHLTH`, `EXERANY2`, `_SMOKER3`, `SEXVAR`, `EDUCA`, `INCOME3`, `EMPLOY1`,
and `_RACE`. The only declared addition is `PERSDOC3`, `MEDCOST1`, and
`CHECKUP1`. `_LLCPWT` is excluded as a predictor.

## Archived fixed-0.5 results

AP means average precision (PR-AUC). For each confusion matrix, rows are true
classes `[0, 1]`, columns are predicted classes `[0, 1]`; matrix deltas are
elementwise 15-feature minus 12-feature. Values are rounded for display only.

### Diabetes

| Split | Measure | 12 features | 15 features | Delta |
|---|---|---:|---:|---:|
| Validation | AP | 0.405479 | 0.416271 | +0.010793 |
| Validation | ROC-AUC | 0.807134 | 0.815842 | +0.008709 |
| Validation | Brier | 0.186928 | 0.183371 | -0.003556 |
| Validation | F1 | 0.433754 | 0.441595 | +0.007840 |
| Validation | Precision | 0.298991 | 0.305379 | +0.006388 |
| Validation | Recall | 0.789687 | 0.797184 | +0.007497 |
| Validation | Specificity | 0.676067 | 0.682749 | +0.006682 |
| Validation | False-positive rate | 0.323933 | 0.317251 | -0.006682 |
| Test (archived) | AP | 0.392586 | 0.404902 | +0.012316 |
| Test (archived) | ROC-AUC | 0.803341 | 0.812719 | +0.009377 |
| Test (archived) | Brier | 0.188770 | 0.184864 | -0.003906 |
| Test (archived) | F1 | 0.432405 | 0.441848 | +0.009443 |
| Test (archived) | Precision | 0.297564 | 0.305115 | +0.007551 |
| Test (archived) | Recall | 0.790721 | 0.800648 | +0.009927 |
| Test (archived) | Specificity | 0.673390 | 0.680941 | +0.007551 |
| Test (archived) | False-positive rate | 0.326610 | 0.319059 | -0.007551 |

### Heart

| Split | Measure | 12 features | 15 features | Delta |
|---|---|---:|---:|---:|
| Validation | AP | 0.315848 | 0.325756 | +0.009908 |
| Validation | ROC-AUC | 0.821992 | 0.827732 | +0.005740 |
| Validation | Brier | 0.179036 | 0.175906 | -0.003130 |
| Validation | F1 | 0.341372 | 0.348485 | +0.007114 |
| Validation | Precision | 0.216966 | 0.222783 | +0.005816 |
| Validation | Recall | 0.800189 | 0.799717 | -0.000472 |
| Validation | Specificity | 0.701864 | 0.711975 | +0.010111 |
| Validation | False-positive rate | 0.298136 | 0.288025 | -0.010111 |
| Test (archived) | AP | 0.321381 | 0.332200 | +0.010819 |
| Test (archived) | ROC-AUC | 0.827316 | 0.833417 | +0.006101 |
| Test (archived) | Brier | 0.178119 | 0.174820 | -0.003299 |
| Test (archived) | F1 | 0.343509 | 0.351605 | +0.008096 |
| Test (archived) | Precision | 0.218569 | 0.225155 | +0.006586 |
| Test (archived) | Recall | 0.801890 | 0.802047 | +0.000157 |
| Test (archived) | Specificity | 0.704080 | 0.715101 | +0.011021 |
| Test (archived) | False-positive rate | 0.295920 | 0.284899 | -0.011021 |

### Kidney

| Split | Measure | 12 features | 15 features | Delta |
|---|---|---:|---:|---:|
| Validation | AP | 0.164505 | 0.174393 | +0.009887 |
| Validation | ROC-AUC | 0.787001 | 0.793119 | +0.006119 |
| Validation | Brier | 0.191936 | 0.188784 | -0.003152 |
| Validation | F1 | 0.198833 | 0.204085 | +0.005251 |
| Validation | Precision | 0.114365 | 0.117867 | +0.003502 |
| Validation | Recall | 0.760595 | 0.760034 | -0.000561 |
| Validation | Specificity | 0.676097 | 0.687194 | +0.011097 |
| Validation | False-positive rate | 0.323903 | 0.312806 | -0.011097 |
| Test (archived) | AP | 0.171842 | 0.178534 | +0.006692 |
| Test (archived) | ROC-AUC | 0.794609 | 0.801502 | +0.006894 |
| Test (archived) | Brier | 0.190870 | 0.187523 | -0.003347 |
| Test (archived) | F1 | 0.202957 | 0.209080 | +0.006122 |
| Test (archived) | Precision | 0.116783 | 0.120842 | +0.004059 |
| Test (archived) | Recall | 0.774347 | 0.774909 | +0.000561 |
| Test (archived) | Specificity | 0.677949 | 0.689972 | +0.012023 |
| Test (archived) | False-positive rate | 0.322051 | 0.310028 | -0.012023 |

## Validation-selected-threshold results

The candidate-specific thresholds below were selected on validation by the
same F1 rule. Validation metrics at these thresholds are selection-set
descriptions, not independent validation. The test rows are the historical
exposed results evaluated at each candidate's validation-selected threshold.

| Task | Split | Measure | 12 features | 15 features | Delta |
|---|---|---|---:|---:|---:|
| Diabetes | Threshold | Selected cutoff | 0.645069 | 0.632531 | -0.012539 |
| Diabetes | Validation | F1 | 0.455891 | 0.464402 | +0.008511 |
| Diabetes | Validation | Precision | 0.369201 | 0.366263 | -0.002938 |
| Diabetes | Validation | Recall | 0.595786 | 0.634384 | +0.038598 |
| Diabetes | Validation | Specificity | 0.821904 | 0.807955 | -0.013949 |
| Diabetes | Validation | False-positive rate | 0.178096 | 0.192045 | +0.013949 |
| Diabetes | Test (archived) | F1 | 0.448932 | 0.459306 | +0.010373 |
| Diabetes | Test (archived) | Precision | 0.362324 | 0.360376 | -0.001948 |
| Diabetes | Test (archived) | Recall | 0.589951 | 0.633104 | +0.043152 |
| Diabetes | Test (archived) | Specificity | 0.818324 | 0.803382 | -0.014942 |
| Diabetes | Test (archived) | False-positive rate | 0.181676 | 0.196618 | +0.014942 |
| Heart | Threshold | Selected cutoff | 0.715597 | 0.696692 | -0.018904 |
| Heart | Validation | F1 | 0.376478 | 0.388228 | +0.011750 |
| Heart | Validation | Precision | 0.306092 | 0.300796 | -0.005296 |
| Heart | Validation | Recall | 0.488899 | 0.547315 | +0.058416 |
| Heart | Validation | Specificity | 0.885580 | 0.868658 | -0.016922 |
| Heart | Validation | False-positive rate | 0.114420 | 0.131342 | +0.016922 |
| Heart | Test (archived) | F1 | 0.392069 | 0.395761 | +0.003692 |
| Heart | Test (archived) | Precision | 0.318773 | 0.306390 | -0.012383 |
| Heart | Test (archived) | Recall | 0.509134 | 0.558740 | +0.049606 |
| Heart | Test (archived) | Specificity | 0.887695 | 0.869441 | -0.018254 |
| Heart | Test (archived) | False-positive rate | 0.112305 | 0.130559 | +0.018254 |
| Kidney | Threshold | Selected cutoff | 0.727912 | 0.695262 | -0.032650 |
| Kidney | Validation | F1 | 0.249413 | 0.252088 | +0.002675 |
| Kidney | Validation | Precision | 0.183864 | 0.171116 | -0.012748 |
| Kidney | Validation | Recall | 0.387595 | 0.478529 | +0.090935 |
| Kidney | Validation | Specificity | 0.905388 | 0.872529 | -0.032860 |
| Kidney | Validation | False-positive rate | 0.094612 | 0.127471 | +0.032860 |
| Kidney | Test (archived) | F1 | 0.257211 | 0.259930 | +0.002719 |
| Kidney | Test (archived) | Precision | 0.190586 | 0.176948 | -0.013638 |
| Kidney | Test (archived) | Recall | 0.395453 | 0.489475 | +0.094022 |
| Kidney | Test (archived) | Specificity | 0.907641 | 0.874797 | -0.032844 |
| Kidney | Test (archived) | False-positive rate | 0.092359 | 0.125203 | +0.032844 |

## Archived confusion matrices

Each entry is `12 features / 15 features / cellwise delta`. Confusion matrix
format is `[[TN, FP], [FN, TP]]`.

| Task | Split and operating point | Archived confusion matrices and delta |
|---|---|---|
| Diabetes | Validation, threshold 0.5 | `[[38143,18276],[2076,7795]] / [[38520,17899],[2002,7869]] / [[377,-377],[-74,74]]` |
| Diabetes | Validation, selected threshold | `[[46371,10048],[3990,5881]] / [[45584,10835],[3609,6262]] / [[-787,787],[-381,381]]` |
| Diabetes | Test, threshold 0.5 | `[[37992,18427],[2066,7806]] / [[38418,18001],[1968,7904]] / [[426,-426],[-98,98]]` |
| Diabetes | Test, selected threshold | `[[46169,10250],[4048,5824]] / [[45326,11093],[3622,6250]] / [[-843,843],[-426,426]]` |
| Heart | Validation, threshold 0.5 | `[[43178,18341],[1269,5082]] / [[43800,17719],[1272,5079]] / [[622,-622],[3,-3]]` |
| Heart | Validation, selected threshold | `[[54480,7039],[3246,3105]] / [[53439,8080],[2875,3476]] / [[-1041,1041],[-371,371]]` |
| Heart | Test, threshold 0.5 | `[[43315,18205],[1258,5092]] / [[43993,17527],[1257,5093]] / [[678,-678],[-1,1]]` |
| Heart | Test, selected threshold | `[[54611,6909],[3117,3233]] / [[53488,8032],[2802,3548]] / [[-1123,1123],[-315,315]]` |
| Kidney | Validation, threshold 0.5 | `[[43805,20986],[853,2710]] / [[44524,20267],[855,2708]] / [[719,-719],[2,-2]]` |
| Kidney | Validation, selected threshold | `[[58661,6130],[2182,1381]] / [[56532,8259],[1858,1705]] / [[-2129,2129],[-324,324]]` |
| Kidney | Test, threshold 0.5 | `[[43925,20866],[804,2759]] / [[44704,20087],[802,2761]] / [[779,-779],[-2,2]]` |
| Kidney | Test, selected threshold | `[[58807,5984],[2154,1409]] / [[56679,8112],[1819,1744]] / [[-2128,2128],[-335,335]]` |

## Separate reference candidates and feature missingness

These models are not part of the controlled unweighted HGB contrast.

| Task | Logistic 12-feature AP, validation / test (archived) | Weighted HGB validation weighted AP (archived) | Weighted HGB test unweighted / weighted AP (archived) |
|---|---:|---:|---:|
| Diabetes | 0.384139 / 0.371416 | 0.419913 | 0.395414 / 0.424178 |
| Heart | 0.310741 / 0.314423 | 0.296835 | 0.324842 / 0.305206 |
| Kidney | 0.158380 / 0.169631 | 0.160055 | 0.173610 / 0.168508 |

The weighted HGB changes class weighting and uses `_LLCPWT` normalized to mean
1 within the training partition, so it is only a separate sensitivity
candidate. Respondent weights alone do not provide full BRFSS complex-survey
variance or design-based inference.

The three added features had common pooled-cohort missingness in the archived
EDA: `PERSDOC3` 4,613 rows (1.0079%), `MEDCOST1` 1,673 (0.3655%), and
`CHECKUP1` 5,334 (1.1655%). The historical categorical imputation pipeline
used most-frequent imputation for categorical fields.

## Findings and limitations

- In all three archived task comparisons, the 15-feature HGB had higher AP and
  ROC-AUC and lower Brier score on both validation and historical test splits.
  Fixed-0.5 F1 and specificity also increased in both splits for all three
  tasks; this is descriptive, not a significance or robustness result.
- At each model's validation-selected threshold, archived test F1 increased
  modestly, while recall increased and precision/specificity decreased in all
  three tasks. The access-feature variant therefore changes the operating
  tradeoff; a higher F1 alone does not establish a preferred threshold.
- Test results were already exposed by the historical comparison. No test
  selection, rescore, significance test, or paired uncertainty interval was
  conducted here. The original bootstrap intervals concern the selected
  serving model and do not estimate uncertainty in this paired feature
  contrast.
- The random split does not establish temporal or geographic transport.
  Outcomes are questionnaire reports rather than verified clinical diagnoses.
  This audit cannot establish patient-level effects, access-feature causality,
  fairness, clinical utility, population prevalence, or prospective
  performance.

## Run artifacts

- Experiment ID: `phase2d-brfss-feature-ablation-audit-v1`
- Session-scoped run directory:
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2d-brfss-feature-ablation-audit-v1`
- Final manifest SHA-256:
  `20977c1bb21a928d80f42785f65151ee3f375dccc90df5bc3087b23ee08ca2b7`
- Audit JSON SHA-256:
  `830f430ad2b56ae811e79ed05e1ab10aef9f061b5170fa1d4351542837998bd7`
- All 32 inputs and the audit JSON output were hashed; the run completed
  successfully. Project source, prepared data, model artifacts, and archived
  comparisons were not modified by the audit.
