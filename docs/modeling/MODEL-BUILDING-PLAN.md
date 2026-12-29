# Model Building and Comparison Plan

## Goal

Implement the model-building stage from Step 7 of the project email and compare model families on a fair, reproducible basis. Select a candidate using validation data, report final test results once, and generate a chart that makes the strongest model for each task easy to identify.

This plan covers the six existing task configurations only:

- Legacy: diabetes, heart disease, and kidney disease.
- BRFSS 2024: self-reported diabetes, heart disease/heart attack, and kidney disease.

These datasets and targets remain separate. BRFSS models classify self-reported prior diagnoses; they do not predict future onset or establish clinical diagnoses. Adding liver disease, anemia, Parkinson's disease, or breast cancer requires a separate scope and dataset decision.

## Current Starting Point

- Logistic-regression training, saved pipelines, and inference already exist for all three legacy tasks.
- BRFSS training and comparison already include logistic regression and HistGradientBoosting, including a 12-feature baseline and an explicitly separated access-feature variant.
- BRFSS split fingerprints, validation-selected thresholds, calibration, a 2023 historical cross-year check, and reports already exist. Preserve these contracts and artifacts.
- The current dependency set includes scikit-learn and XGBoost. Use the existing environment; do not add a deep-learning framework for this comparison.

## Candidate Models

| Candidate | Scope | Initial implementation | Notes |
|---|---|---|---|
| Logistic Regression | All six tasks | Existing pipeline | Retain as the baseline and do not replace its artifacts during comparisons. |
| Random Forest | All six tasks | `RandomForestClassifier` | Use a small predeclared configuration range and control tree depth/leaf size to limit runtime and overfit. |
| XGBoost | All six tasks | `XGBClassifier` | Use the installed package, a compact parameter range, fixed random state, and bounded parallelism. |
| Support Vector Machine | All six tasks | `LinearSVC` | Prefer a linear kernel because the BRFSS cohorts are large. Do not run an RBF `SVC` on the full BRFSS data; it is not a practical first-pass comparison. Use calibration only where probability outputs are needed. |
| Neural Network | All six tasks | scikit-learn `MLPClassifier` | Start with one compact hidden-layer configuration, early stopping, and a documented iteration/time budget. Do not silently train on a sampled subset; if a full-cohort run exceeds budget, report the limitation and agree on a comparable protocol before changing data. |
| HistGradientBoosting | BRFSS tasks | Existing comparison implementation | Keep as the existing nonlinear reference. Retain the 12-feature baseline and report access-feature ablation separately; do not combine feature-set and model-family effects in the primary chart. |

The first pass is a controlled comparison, not a broad hyperparameter search. Use a small, documented parameter grid for each new family. If a model does not finish within its budget, record its status and reason in the run report; do not omit it silently.

## Evaluation Protocol

1. **Freeze the task definitions and inputs.** Reuse the current targets, feature schemas, and BRFSS cohort files. Exclude IDs, target-derived fields, survey design variables as predictors, and known leakage proxies. Preserve the kidney `affected` exclusion. Keep BRFSS access/utilization features labeled as a separate feature group.
2. **Reuse fixed splits.** Use the existing stratified 70/15/15 train/validation/test assignments and random seed. For BRFSS, require matching saved split fingerprints. For legacy tasks, persist split indices or a reproducible split fingerprint with the comparison run. Never let two candidate models use different rows for the same task.
3. **Fit preprocessing only on training data.** Keep imputers, scaling, categorical encoding, and any calibration inside the training pipeline or training-fold procedure. Reuse the legacy heart mixed-type transformation and the BRFSS numeric/categorical handling. Validation and test data are transform-only.
4. **Keep compute bounded.** Use one small predeclared search per model. For legacy tasks, a limited stratified cross-validation search within training data is reasonable. For BRFSS, avoid nested large searches; fit the compact candidate configurations and use validation for model-family selection. Log fit duration and selected parameters.
5. **Select separately for each task.** Do not choose one global winner across unlike populations or target definitions. For binary tasks, use validation PR-AUC as the primary ranking metric and report prevalence as its reference. For legacy multiclass heart disease, use validation macro F1 as the primary metric. Use the other metrics to explain trade-offs, not to silently change the primary criterion.
6. **Select thresholds after the model family is chosen.** For binary tasks, choose operating thresholds on validation data only and record the rule. Calibrate probabilities using training-only cross-validation when needed. Keep threshold-free metrics such as PR-AUC distinct from threshold-dependent precision, recall, and F1.
7. **Use the test set only for the final report.** Once a model and threshold are frozen from training/validation, evaluate the held-out test set once. Do not select a winner or revise thresholds based on test scores. Keep the existing BRFSS 2023 evaluation as a separate historical cross-year check, not as a tuning set.

### Metrics

For binary tasks, record class prevalence, PR-AUC, ROC-AUC, Brier score where probabilities are available, F1, precision, recall, confusion matrix, selected threshold, and fit duration. Include the default 0.5 operating point where meaningful, but do not present it as the chosen threshold unless selected by the protocol.

For multiclass heart disease, record macro F1, macro precision and recall, balanced accuracy, one-vs-rest macro ROC-AUC when supported, confusion matrix, and fit duration. Include per-class support and metrics because the smallest legacy class is sparse.

Record failed or skipped metrics with an explicit reason. Include input/split fingerprints, feature list, target definition, model parameters, software versions, random seed, and elapsed time in run metadata.

## Comparison Chart

Generate the chart only after every candidate run for the requested task set has completed or has a recorded failure.

- Make one panel per task; do not average metrics across legacy and BRFSS tasks.
- Use validation PR-AUC for binary model ranking and validation macro F1 for legacy multiclass heart disease. Mark the validation-selected candidate clearly in each panel.
- Show test performance as a separate, secondary result after selection is frozen. Do not label the highest test score as the winner.
- For binary PR-AUC, show the positive-class prevalence as a reference line. This makes low-prevalence tasks interpretable.
- Include model family names and concise uncertainty/metric labels. Put threshold-dependent F1/precision/recall in a companion table or second chart rather than mixing them with threshold-free metrics.
- Keep feature-ablation comparisons separate from the primary model-family chart so the added BRFSS access variables are not mistaken for an algorithm gain.
- Write a machine-readable report and a publication-ready static chart. Suggested outputs: `reports/model-comparison.json`, `reports/figures/model-comparison.png`, and `docs/reports/model-comparison.md`.

The report must identify the winner by the predeclared **validation** metric for each task and include the corresponding test results for context. The test set is not the selection criterion.

## Implementation Sequence

### Phase 1: Comparison Harness

- [x] Add a reusable comparison entry point in `src/training/` that accepts one task, the legacy task set, the BRFSS task set, or all six tasks.
- [x] Reuse existing dataset configuration, feature selection, leakage checks, split logic, metrics, and BRFSS split fingerprints instead of duplicating them.
- [x] Add a model registry with explicit supported task types and parameter defaults for each candidate.
- [x] Preserve existing serving artifacts; save comparison candidates under a dedicated comparison/candidate directory and do not silently promote a new model to inference.

### Phase 2: Add Candidate Pipelines

- [x] Implement Random Forest, XGBoost, LinearSVC, and compact MLP candidates with task-compatible preprocessing.
- [x] Keep training-only preprocessing inside each pipeline; test missing values, categorical columns, class imbalance, and probability/decision-score behavior.
- [x] Add HistGradientBoosting to the common runner for BRFSS while keeping the access-feature ablation as a separate experiment.
- [x] Set fixed seeds, deterministic run metadata, and per-model runtime bounds. Profile one legacy task and one BRFSS task before launching the complete run.

### Phase 3: Metrics, Artifacts, and Tests

- [x] Store validation and test metrics separately, with split fingerprints and selected parameters in JSON.
- [x] Add focused tests for candidate registry coverage, identical split membership, train-only preprocessing, binary and multiclass metric handling, and failed-run reporting.
- [x] Add a test that the chart/report winner is selected from validation metrics, not test metrics.
- [x] Keep candidate artifact loading separate from production inference until a separately reviewed promotion step.

### Phase 4: Run, Review, and Publish

- [x] Run the compact model comparison on one legacy task and one BRFSS task; verify timing, memory, metrics, and report schema.
- [x] Run all six tasks with the same frozen protocol and record completed, failed, and skipped candidates.
- [x] Generate the per-task chart and Markdown report from the JSON output; verify labels, prevalence references, and validation-selected winners.
- [ ] Review the results with the supervisor before changing the selected serving model, task definitions, or stated intended use.
- [x] Update `docs/modeling/TRAINING-SUMMARY.md`, `SPEC.md`, and `HISTORY.md` after implementation and report results; keep research limitations visible.

### Completed Run: 2026-10-21

The full command `python -m src.training.compare_models --dataset all` completed all 33 candidate fits: five model families for each legacy task and six (including HistGradientBoosting) for each BRFSS task. Seven focused comparison tests and the full test suite (25 tests) pass.

Validation leaders and primary metrics:
- Legacy diabetes: linear SVM, validation PR-AUC 0.7105; test PR-AUC 0.7761.
- Legacy heart: random forest, validation macro F1 0.4321; test macro F1 0.2847.
- Legacy kidney: logistic regression tied with random forest, XGBoost, and linear SVM at validation/test PR-AUC 1.0000. This small-dataset result needs leakage/duplicate/data-quality investigation.
- BRFSS diabetes: XGBoost, validation PR-AUC 0.4064; test PR-AUC 0.3935.
- BRFSS heart: XGBoost, validation PR-AUC 0.3165; test PR-AUC 0.3219.
- BRFSS kidney: XGBoost, validation PR-AUC 0.1651; test PR-AUC 0.1729.

The saved legacy data hashes differ from their original training configurations. Deterministic splits were recreated from the current files and the mismatch is recorded in the report; these legacy results are not directly comparable with older metrics. BRFSS input hashes and split fingerprints matched. Candidate pipelines remain separate from serving artifacts. Random Forest was the slowest BRFSS candidate at about 67-73 seconds per task.

## Definition of Done

- Every requested model family has a documented status for each in-scope task.
- Candidate models use identical task rows and the same fixed train/validation/test split.
- No preprocessing, calibration, threshold selection, or model selection is fitted using test data.
- Per-task metrics, class counts, configuration, split fingerprint, and runtime are saved reproducibly.
- A chart and report show validation-based winners and separate held-out test results without pooling unlike tasks.
- Automated tests cover the comparison contract, existing tests still pass, and existing inference artifacts remain unchanged unless explicit approval promotes a candidate.
- Reports describe BRFSS as self-reported prior-diagnosis classification and do not imply clinical or prospective prediction.

## Open Decisions

- Confirm with the supervisor whether all five named algorithm families are mandatory for every task or whether the compact, scalable candidates above are sufficient.
- Confirm whether the BRFSS evaluation must include design-based uncertainty beyond the current respondent-weighted sensitivity analysis and respondent-bootstrap intervals.
- Confirm the compute/time budget and whether the neural-network candidate should remain exploratory if it cannot meet the full-cohort budget.
- Confirm which validation metric is the primary selection criterion for each task before training begins.