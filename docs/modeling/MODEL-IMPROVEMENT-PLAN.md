# BRFSS Model Improvement Tasks

## Goal

Improve and honestly evaluate the three BRFSS self-reported diagnosis classifiers without changing the research question merely to obtain higher scores. Keep the original diabetes, heart, and CKD models as separate legacy baselines.

Current BRFSS test baseline:

| Task | F1 | Precision | Recall | ROC-AUC | PR-AUC | Positive prevalence |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 0.430 | 0.301 | 0.752 | 0.794 | 0.371 | 0.149 |
| Heart | 0.344 | 0.221 | 0.783 | 0.824 | 0.314 | 0.094 |
| Kidney | 0.207 | 0.120 | 0.756 | 0.791 | 0.170 | 0.052 |

The recall-heavy results suggest that the current balanced logistic model identifies many positives but produces many false positives. PR-AUC is above the positive prevalence for all three tasks, indicating ranking signal beyond a prevalence-only baseline.

## Task 1: Lock the Evaluation Protocol

- [x] State the intended use for each task: classification of an existing self-reported diagnosis, not prediction of future disease onset or clinical diagnosis.
- [x] Freeze the current 2024 stratified test split as the final same-year comparison set; do not use it for feature selection, threshold selection, or model selection. Input and split hashes plus per-split class counts are saved in each BRFSS train config.
- [x] Use validation data or cross-validation within training data for every modeling decision.
- [x] Report per-task class prevalence, confusion matrix, F1, precision, recall, ROC-AUC, and PR-AUC. Use PR-AUC as a primary ranking metric for rare outcomes and include prevalence as its reference level.
- [x] Record the exact split seed, feature list, target coding, and selected model in each run's configuration.

**Done when:** baseline metrics can be regenerated and every model comparison uses the same split and metric definitions.

## Task 2: Tune the Decision Threshold

- [x] Retain the current default-threshold result as the baseline.
- [x] Generate validation-set precision-recall curves for each BRFSS model.
- [x] Select a threshold using validation data only. Report the F1-maximizing threshold and a precision-oriented candidate that maximizes precision subject to validation recall >= 0.50; confirm the final operating point with the dissertation supervisor/use case.
- [x] Apply the frozen threshold once to the test set and report the resulting confusion matrix and precision/recall/F1.
- [x] Store the selected threshold and selection rule in model metadata and use it during inference.

**Done when:** threshold-dependent test metrics are produced without any test-set-driven selection. Threshold changes can improve the precision/recall trade-off, but cannot improve ROC-AUC or PR-AUC.

**Current threshold check:** the final calibrated, access-augmented serving models have test F1 0.4593 for diabetes, 0.3958 for heart, and 0.2599 for kidney at thresholds selected on validation. The test set was not used to select thresholds. Precision-oriented candidates are recorded separately for all tasks.

## Task 3: Compare a Small Model Set

- [x] Keep the current balanced logistic-regression pipeline as the interpretable baseline.
- [x] Add one nonlinear tree baseline, HistGradientBoosting, using the same features, split fingerprints, and validation-only selection.
- [x] Compare both models on ROC-AUC, PR-AUC, F1, precision, recall, Brier score, and runtime for all three outcomes.
- [x] Promote the validation PR-AUC winner; all three tasks selected access-augmented HistGradientBoosting, with sigmoid calibration promoted when validation Brier improved. Logistic and 12-feature tree baselines remain available.

**Done when:** a reproducible comparison report identifies the selected model and explains metric trade-offs. Avoid broad model searches until this small comparison is complete.

**Current result:** the 15-feature access-augmented HistGradientBoosting test PR-AUC is 0.4049 (diabetes), 0.3322 (heart), and 0.1785 (kidney), versus 0.3929, 0.3216, and 0.1727 for the 12-feature tree baseline. Validation PR-AUC selected this feature group for all three tasks; test metrics were not used for promotion. See `docs/reports/brfss-model-comparison.md` for full metrics and runtime.

## Task 4: Review and Expand Features

- [x] Review the 2024 BRFSS core layout and define the survey-time feature set; added variables capture personal-doctor status, cost barrier, and routine-checkup recency.
- [x] Exclude target fields, derived copies of targets, direct disease diagnosis questions, IDs, and survey weights from ordinary predictors. Keep care-access/use fields isolated as an explicit feature group.
- [x] Add `PERSDOC3`, `MEDCOST1`, and `CHECKUP1` as a separate group and run an ablation against the frozen 12-feature baseline on identical rows.
- [x] Check missingness and valid response-code frequencies. Nonresponse remains missing and is imputed inside training folds; target labels are not imputed.
- [x] Exclude related disease-history predictors from this shared-target experiment because they are target-adjacent and could inflate apparent performance; report the access feature group separately.

**Current feature ablation:** test PR-AUC improved over the 12-feature tree by 0.0120 (diabetes), 0.0106 (heart), and 0.0058 (kidney). Since these access/utilization features can proxy for prior diagnosis and healthcare contact, describe results as classification of reported diagnoses, not a pure biological risk score.

## Task 5: Evaluate Survey Weights and Calibration

- [x] Compare unweighted fitting with a survey-weighted fitting/evaluation approach using BRFSS `_LLCPWT` and the documented design information.
- [x] Normalize weights to mean 1 within the training partition and record the method. Keep survey design variables out of the predictor matrix.
- [x] Report weighted and unweighted estimates separately; do not describe weighted prevalence as model performance.
- [x] Check calibration for the selected balanced model. Fit sigmoid calibration with 3-fold CV on training data only, promote only when validation Brier improves, and evaluate on the untouched test set.

**Current result:** survey-weighted fitting is retained as a sensitivity candidate; the unweighted access-augmented model remains selected by unweighted validation PR-AUC. Sigmoid calibration improved validation Brier and was promoted on all three tasks. Weighted estimates use `_LLCPWT` but do not include full complex-design variance estimation.

## Task 6: Add External-Year Validation

- [x] Prepare BRFSS 2023 with the same three target definitions and harmonized 15-feature set.
- [x] Verify target codes and shared feature coding against the 2023 BRFSS labels/layout; recode target nonresponse by the same documented rules.
- [x] Evaluate the frozen 2024-selected models on the historical 2023 release without retuning model or thresholds.
- [x] Report temporal results separately from the 2024 random split and state this is historical cross-year transportability, not prospective validation.

**Current result:** see `docs/reports/brfss-2023-external-validation.md`. The 2023 release has 433,323 source rows and 418,492/428,738/431,431 eligible task rows for diabetes/heart/kidney. Frozen-threshold F1 was 0.4576/0.3747/0.2450, respectively.

## Task 7: Publish Results and Limitations

- [x] Update the training summary and preview with the selected threshold/model metrics while retaining the original baseline results for comparison.
- [x] Add stratified respondent-bootstrap uncertainty intervals and unweighted subgroup checks; external-year results are reported separately.
- [x] State clearly that the task classifies self-reported prior diagnoses, the models are not clinical decision support, and a higher score does not establish clinical utility.

**Done when:** results are reproducible from saved configurations and all score, population, and intended-use caveats are visible in the final report.

**Limitations:** the 200-replicate bootstrap intervals are respondent-level and do not account for BRFSS strata/PSU design. Sex/age-band metrics are descriptive, unweighted, and are not a fairness certification. Continue with design-based uncertainty and supervisor-reviewed subgroup definitions if required for the dissertation.

## Dataset Decision

Keep BRFSS for the current three-outcome, population-survey study. Do not switch datasets solely to increase scores. Use NHANES if measured biomarkers are essential and accept a smaller, multi-file cohort; use MIMIC/eICU only for a deliberately redesigned hospital/ICU outcome question. The UCI diabetes readmission dataset also changes the question and is not a substitute for disease diagnosis prediction.