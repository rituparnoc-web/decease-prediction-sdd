# AGENTS.md

## Purpose and Project Overview

This file provides repository-specific guidance for coding agents and contributors. The project is a research and educational implementation, not a clinically validated system or clinical decision support.

- **Legacy:** notebook preparation, logistic baselines, and inference for diabetes, heart disease, and chronic kidney disease (CKD).
- **BRFSS:** separate 2024 self-reported diabetes, heart disease/heart attack, and kidney disease cohorts, with baseline training, comparisons, selected inference models, and a frozen 2023 historical cross-year evaluation.
- **Public benchmarks:** separately prepared and experimentally compared UCI liver, Parkinson's voice, and breast-diagnostic datasets, and an NHANES anemia cohort. Their candidates are not the current selected inference models.

Do not combine these cohorts as though they shared a population, schema, or outcome. See [README.md](README.md), [SPEC.md](SPEC.md), [dataset assessment](docs/datasets/DATASET_ASSESSMENT.md), and [public benchmarks](docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md) for workflow details, sources, and limitations. Plans and historical snapshots may be outdated; verify claims against code, configurations, and artifacts.

## Repository Layout and Implemented Workflows

- `data/raw/`: legacy source CSVs; `data/external/`: external sources and inference samples; `data/processed/`: prepared datasets.
- `notebooks/01_eda/`: legacy preview and primary `dataset_preprocessing.ipynb` notebook. [SPEC.md](SPEC.md) documents the preprocessing notebook.
- `src/features/`: BRFSS and public-benchmark cohort preparation.
- `src/training/`: dataset configuration, logistic training, model-family and BRFSS comparisons, metric summaries, and BRFSS external-year evaluation.
- `src/inference/predict.py`: artifact-driven single-record and batch JSON/CSV prediction, schema checks, and warnings.
- `models/`: saved baselines, selected models, schemas, configs, metrics, and isolated comparison candidates. `reports/` and `docs/` contain outputs, research documentation, plans, and reports.
- `tests/`: automated tests for training, inference, BRFSS preparation and evaluation, and model comparison.
- `app/ui/`: static report preview and interview-preparation pages.
- `app/services/`, `app/api/`, `app/web/`: local, localhost-only research inference playground (FastAPI over `src/inference/predict.py` plus a React/TypeScript interface) serving only the six configured serving models; see [README.md](README.md). Deployment, accounts, persistence of submitted records, and serving of candidate or public-benchmark models are not authorized and remain future work.

The current legacy inference artifacts are logistic pipelines. BRFSS inference uses the configured `selected_pipeline.joblib`: currently sigmoid-calibrated, access-augmented HistGradientBoosting, with a validation-selected threshold and 15-feature schema. The CLI resolves the configured serving file, falling back to the logistic pipeline when no serving file is configured. Public benchmark comparison candidates are isolated under `models/public_benchmark_candidates/`; their presence or a dataset CLI selector alone does not establish a ready inference artifact.

Model-family comparisons also include random forest, XGBoost, linear SVM, and MLP, with HistGradientBoosting for BRFSS. Comparison leaders are experimental candidates, not automatically selected inference models. `train_logistic --dataset all` means the three legacy datasets; `brfss-all` means the three BRFSS datasets. Check each command's defaults before running it: some workflows write datasets, reports, or serving artifacts.

## Engineering Standards for Every Task

- Use the highest reasoning effort available within platform limits. Prioritize accuracy, completeness, reliability, and maintainability over conserving credits, tokens, or tool calls. Invest additional effort when it improves the result; maximum effort is not an excuse for unnecessary changes.
- Do not rush into editing. Inspect relevant implementation, callers, dependencies, tests, and documentation; establish the root cause and distinguish verified facts from assumptions. Follow existing patterns.
- Preserve existing behavior unless a change is requested. Make the smallest targeted change that fully meets the requirement; avoid unrelated refactoring, unnecessary abstractions, and unjustified dependencies. Prefer simple, readable, testable solutions.
- Keep changes reproducible and deterministic where applicable. Keep text and code ASCII unless the file already requires Unicode.
- Do not delete, overwrite, or regenerate datasets, models, reports, or other generated artifacts unless requested. Inspect output paths before running commands and use isolated temporary outputs for experiments and tests.
- Surface failures with clear, actionable errors; do not hide failures or uncertainty behind silent defaults. Review the final diff, verify affected behavior and edge cases, and report actual checks, results, and unresolved limitations. Do not claim completion without evidence.

## Commit Policy

- Do not mention Copilot or include Copilot attribution, co-author trailers, or similar AI attribution in commit messages or commit metadata.

## Legacy Notebook and Preprocessing

When modifying the preprocessing notebook, preserve this execution order and keep it aligned with [SPEC.md](SPEC.md):

1. Token standardization.
2. Label encoding.
3. Feature/target split.
4. Missing-target cleanup.
5. Feature scaling.
6. Optional diagnostics.

The scaling cell appears before the split cells in notebook order: execute the affected cells in the required logical order, not blindly top-to-bottom. Prefer standardized processed files before raw files for encoding, and preserve missing values using nullable integer handling. The legacy target mapping is diabetes -> `Outcome`, heart -> `num`, kidney -> `class`.

For notebook scaling, scale eligible feature columns, exclude ID-like columns (`id`, `*_id`), and preserve original column order. When notebook behavior changes, update SPEC.md and validate the affected cells in order: check `splits`, `cleaned_splits`, and `scaled_splits` keys and stable shapes; check eligible nonconstant scaled columns have approximately zero mean and unit standard deviation and heart `id` is excluded. Do not overwrite existing outputs without authorization; use isolated copies or output paths as needed.

Notebook scaling is an exploratory full-data operation, not a fitted model preprocessor. The notebook also encodes before training splits: review upstream learned transformations as well as model pipelines for leakage; do not assume an encoded input is leakage-free. Never fit scalers or other learned transformations on full data for final modeling.

## Data Integrity and Leakage Prevention

- Verify source provenance, permissions, versions, checksums, target definitions, cohort eligibility, schema, and feature order. Record changes and do not silently substitute datasets or targets. Validate invalid or missing targets rather than imputing labels; preserve dataset-specific missing-value and categorical-code handling.
- Check for duplicates and near-duplicates and for subject or record overlap where independence is required. Investigate target-derived inputs and direct or inverse proxies. The existing integer-like proxy guard is useful but does not detect every form of leakage.
- **Legacy kidney:** retain the `affected` exclusion and existing target-proxy safeguards. Investigate suspiciously perfect results for leakage, duplicates, and data quality; perfect scores do not establish clinical reliability.
- **Parkinson's:** keep `subject_id` out of predictors and all recordings from one subject in one train, validation, or test partition; use group-aware training and cross-validation where applicable.
- **BRFSS:** preserve the target-specific `DIABETE4`, `_MICHD`, and `CHCKDNY2` mappings and eligible cohorts; keep `_LLCPWT` out of predictors. Treat access/checkup variables as potential healthcare-contact or prior-diagnosis signals. Do not merge incompatible cohorts or years without an explicitly justified harmonization protocol.
- **NHANES anemia:** preserve the documented adult, sex-specific hemoglobin thresholds and pregnancy eligibility rules. Exclude target-defining `LBXHGB` and `_SURVEY_WEIGHT` from predictors, and investigate correlated CBC fields for leakage or near-reconstruction. This is current-status classification, not future disease prediction.
- Separate respondent-weighted analyses from complex survey design-based inference. Current BRFSS respondent bootstrap and weighted analyses do not account for full design-based variance; current NHANES benchmark metrics are unweighted.

## Training, Evaluation, and Model Selection

- Use appropriate, reproducible train/validation/test splits and random states. Preserve subject grouping and independence in outer splits, cross-validation, calibration, and any internal validation; document split and input fingerprints.
- Fit imputers, scalers, encoders, feature selection, and other learned transformations only on the relevant training partition or training fold; transform validation and test data with fitted objects. Prefer reusable scikit-learn Pipelines and ColumnTransformers.
- Tune hyperparameters on training data with appropriate cross-validation, including group-aware folds where needed. Keep experimental settings, features, and evaluation protocols reproducible and documented.
- Compare candidates per task on consistent rows, splits, and task-appropriate metrics. The existing comparison uses validation PR-AUC for binary tasks and validation macro F1 for multiclass heart disease. Record configuration, class counts, prevalence, metrics, failures, and provenance; do not compare incompatible cohorts or unmatched split histories as equivalent.
- Select models, features, and classification thresholds using training/validation data only, never held-out test results. Freeze decisions before final test evaluation and report test results separately. Existing comparison reports contain test metrics for multiple candidates; do not use those metrics to select or revise a model.
- Fit calibration on appropriate training data or training folds; decide promotion using validation calibration metrics, not test results. Preserve the validation-selected threshold for inference and external evaluation.
- Treat BRFSS 2023 evaluation of frozen 2024 models as historical cross-year transportability, not prospective validation. Do not retune models or thresholds on external data unless explicitly performing a new, separately documented experiment.

See [model-building plan](docs/modeling/MODEL-BUILDING-PLAN.md), [model-improvement plan](docs/modeling/MODEL-IMPROVEMENT-PLAN.md), [training summary](docs/modeling/TRAINING-SUMMARY.md), and the relevant reports for protocols and caveats.

## Artifact Management and Inference

- Treat `logistic_pipeline.joblib` as a baseline, files under candidate directories and `*_candidate.joblib` as experimental, and the configured serving pipeline plus `feature_schema.json`, `train_config.json`, metrics, and threshold as a compatible inference set. Preserve all by default.
- Keep experiments and their reports isolated from existing serving artifacts. In particular, `compare_brfss_models` writes selected pipelines, schemas, configs, and metrics under `models/<dataset>/`; do not run it against existing serving paths without explicit authorization. Other training and comparison commands can also overwrite their default outputs.
- Check feature names, order, categorical semantics, fitted preprocessing, model versions, and threshold compatibility before changing inference or artifacts. Document intentional artifact changes and how to reproduce them.
- Do not silently promote a candidate or replace a serving model based on the highest test score. Promotion requires explicit authorization or an already approved repository workflow, with the appropriate validation and artifact changes documented.

## Healthcare and Research Safeguards

- Distinguish existing disease-status classification, self-reported prior diagnoses, diagnostic classification, prospective disease-onset prediction, and clinical decision support. They are not interchangeable. Do not claim prospective prediction, clinical validation, or medical utility without appropriate evidence and approval.
- Preserve dataset and population limitations, uncertainty, prevalence, and relevant metric trade-offs; high accuracy or PR-AUC alone does not establish generalization or clinical reliability. Distinguish correlation and predictive associations from causation.
- Avoid collecting, logging, transmitting, or retaining sensitive health information without appropriate privacy, security, and governance requirements. Maintain a clear non-clinical disclaimer unless intended use and validation status are changed through an approved process.

## Testing and Verification

Select risk-based checks for affected behavior; run focused tests first and broader regression tests when appropriate. Full-model retraining is not required for unrelated changes. Add or update tests when moving notebook logic into `src/`; prefer small reusable, testable utilities.

- **Preprocessing:** check schemas, missing values, encoding, feature order, shapes, target mapping, and leakage safeguards. Follow the notebook validation above when applicable.
- **Training/evaluation:** check reproducible splits, group separation, proxy safeguards, train-only fitting, model and threshold selection, calibration, and artifact isolation as relevant.
- **Inference:** check artifact loading, feature schemas, single and batch inputs, missing/invalid inputs, probability and threshold semantics, and error paths.
- **Future API/UI work:** check input and response schemas, missing artifacts, frontend error handling, integration, and end-to-end flows as applicable.

The current tests cover portions of these areas, not every listed case. Use the existing test suite, for example `python -m pytest -q`, and add focused tests for changed behavior and edge cases. Inspect failures, fix only issues within scope, and report exact commands and passed, failed, and skipped results. Never claim a test passed unless it was run.

## Future API, Frontend, and Integration Work

An interactive application or deployment must be separately authorized; do not infer one exists from the static preview. If approved, reuse fitted pipelines and schemas, validate inputs by dataset, preserve missing-value and error semantics, and clearly describe prediction responses and non-clinical limitations. Separate API, service, and UI responsibilities; handle missing artifacts explicitly, manage model versions safely, and minimize sensitive-data retention. Add suitable integration and end-to-end tests.

## Dependencies and Documentation

- Main dependency files are `requirements.txt`, `requirements-dev.txt`, and `requirements-all.txt`. Add only necessary dependencies, maintain compatibility, and update the relevant files.
- Update [SPEC.md](SPEC.md) when notebook behavior, pipeline order, preprocessing rules, produced artifacts, modeling assumptions, or success criteria change. Update [README.md](README.md) for relevant structure or workflow changes; dataset documentation for sources, definitions, and provenance; modeling reports for evaluation changes; and [inference documentation](docs/inference/INFERENCE-SUMMARY.md) for inference changes. Record major milestones in [HISTORY.md](HISTORY.md) where appropriate.
- Keep documentation concise and synchronized with verified implementation and executed behavior, not merely plans. Do not require unrelated documentation edits.
