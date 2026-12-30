# Project History and Next Actions

## Purpose and Recordkeeping

This file is a maintained project-level record of observed work, current state, and proposed next actions. It is based on a repository review on 2026-10-21, including files and generated artifacts present in the workspace at that time. It does not claim those files are committed or establish who completed each item.

The workspace had substantial existing Git changes during the review, including modified source/docs, deleted former root-level documents, and untracked datasets, reports, models, and source files. Treat this as a snapshot of the working tree, not a clean-branch or commit-history audit. Existing changes were left untouched.

## Current Project Snapshot

The project has developed from notebook-based preparation of three small datasets into a research-oriented preparation, training, reporting, and inference workflow. Two cohorts are kept separate because their populations, features, and outcome definitions differ:

- Legacy datasets: diabetes, heart disease, and chronic kidney disease (CKD).
- CDC BRFSS 2024: separate self-reported diabetes, heart disease/heart attack, and kidney disease tasks, with BRFSS 2023 used for historical cross-year evaluation.

The BRFSS endpoints classify self-reported prior diagnoses. They are not prospective disease-onset predictions or clinical diagnoses. The repository consistently documents this limitation and says the models are not for clinical decision-making.

### Work Present in the Repository

1. **Legacy data preparation:** raw and processed CSVs are present for the diabetes, heart, and kidney datasets. The preprocessing notebook is `notebooks/01_eda/dataset_preprocessing.ipynb`; `SPEC.md` documents cleaning, token standardization, encoding, target cleanup, and scaling. The specification records that two invalid kidney target rows were dropped and that the heart `id` field is excluded from scaling.
2. **Legacy baseline training:** `src/training/` contains reusable logistic-regression training, a CLI entry point, configuration, and metric summarization. The documented pipeline uses stratified train/validation/test splits, train-fitted preprocessing, dataset-specific handling, metric reporting, saved artifacts, and a target-proxy leakage guard. The kidney feature `affected` is explicitly excluded as a perfect inverse proxy for the target.
3. **Legacy model artifacts and inference:** `models/diabetes`, `models/heart`, and `models/kidney` contain pipelines, schemas, metrics, and training configuration. `src/inference/predict.py` supports single JSON records and batches from JSON or CSV, schema checks, warnings, probabilities, and saved-pipeline inference.
4. **BRFSS cohort preparation and EDA:** `src/features/brfss_2024.py` creates three separate cohorts from the pinned BRFSS 2024 Parquet source, handles documented target/feature codes, retains survey weights for analysis, and writes EDA reports and figures. The prepared eligible counts recorded in the report are 441,934 diabetes, 452,464 heart, and 455,691 kidney records.
5. **BRFSS modeling and comparison:** the training workflow includes logistic regression and HistGradientBoosting candidates. `src/training/compare_brfss_models.py` compares the shared 12-feature baseline with a 15-feature variant adding `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`; it records survey-weighted sensitivity analyses, calibration, validation-selected thresholds, respondent-bootstrap intervals, and descriptive subgroup metrics. The selected serving candidate is an access-augmented, sigmoid-calibrated HistGradientBoosting pipeline. Model and threshold selection are documented as validation-only.
6. **Historical cross-year evaluation:** `src/training/validate_brfss_external.py` applies the frozen BRFSS 2024 model and thresholds to BRFSS 2023 without retuning. The report correctly labels this a historical transportability check, not prospective validation.
7. **Reports and preview UI:** reports exist for BRFSS EDA, model comparison, external-year evaluation, training metrics, and sample inference outputs. `app/ui/preview.html` is a static dashboard that loads report JSON (or fallback examples); it does not collect patient inputs or call the prediction pipeline. `app/api/` and `app/services/` are currently empty.
8. **Automated coverage:** tests cover legacy training and leakage guards, inference behavior, BRFSS preparation, threshold selection, model selection metadata, weighted evaluation, subgroup/bootstrap utilities, and external-year threshold use.
9. **Documentation:** the repository includes the top-level workflow/specification, training and inference plans/summaries, dataset assessment, BRFSS reports, project problem statement, and reflection. Some old documents appear to have moved from the repository root into `docs/`; the current working tree records former root files as deleted and the `docs/` tree as untracked, so this review does not infer that the move is committed.

### Reported Model Results and Cautions

The saved metric summary reports the following test results:

| Task | Current reported model | Test result | Important qualification |
|---|---|---:|---|
| Legacy diabetes | Logistic regression | F1 0.6750 | 768 records; small benchmark. |
| Legacy heart | Logistic regression | Macro F1 0.3712 | 920 records; five classes, with only 28 examples in the smallest source class. |
| Legacy kidney | Logistic regression | F1 1.0000 | Only 200 records enter training; perfect test metrics require careful independent scrutiny and must not be presented as evidence of clinical reliability. |
| BRFSS diabetes | Calibrated access-augmented HistGradientBoosting | PR-AUC 0.4049; F1 0.4593 at validation-selected threshold | Cross-sectional self-reported prior diagnosis. |
| BRFSS heart | Calibrated access-augmented HistGradientBoosting | PR-AUC 0.3322; F1 0.3958 at validation-selected threshold | Cross-sectional self-reported prior diagnosis. |
| BRFSS kidney | Calibrated access-augmented HistGradientBoosting | PR-AUC 0.1785; F1 0.2599 at validation-selected threshold | Cross-sectional self-reported prior diagnosis; rare positive class. |

The 2023 cross-year report shows frozen-threshold F1 of 0.4576, 0.3747, and 0.2450 for the BRFSS diabetes, heart, and kidney tasks, respectively. Existing uncertainty intervals are respondent-level bootstrap intervals, not BRFSS design-based intervals; the reports state this limitation.

## Attached Email: Milestone Status

The attached email describes a broader intended system and an initial sequence of disease selection, data collection, environment setup, preprocessing, EDA, feature engineering, model building, multi-disease integration, explainability, frontend development, and deployment. It names diabetes, heart disease, kidney disease, liver disease, anemia, Parkinson's disease, and breast cancer. The later reply specifically refers to training with logistic regression and asks for time to review the work.

| Email stage | Observed repository status |
|---|---|
| 1. Select diseases | Partially resolved in implementation: three disease concepts are supported, but across two distinct datasets they produce six dataset/task configurations. Liver disease, anemia, Parkinson's disease, and breast cancer are not present. Confirm final scope with the project supervisor. |
| 2. Collect datasets | Present for the three legacy datasets and BRFSS 2024/2023. The dataset assessment identifies a remaining provenance/citation gap for the legacy raw CSVs; complete source and licensing records before relying on or redistributing them. |
| 3. Set up environment | Present: Python requirements files, VS Code tasks, and a working virtual environment were available; the test suite ran successfully during this review. |
| 4. Preprocess data | Implemented for the legacy notebooks and BRFSS cohort script, with processed outputs present. Review source-code definitions and CDC codebooks alongside the written specifications before treating preprocessing as frozen. |
| 5. EDA | BRFSS 2024 has a report, machine-readable output, and figures. Legacy EDA/preprocessing notebooks are present; a comparable, current written EDA summary is not evident in the reviewed docs. |
| 6. Feature engineering | Dataset-specific pipelines and a BRFSS access-feature ablation are present. A finalized feature-importance/explainability analysis is not evident. |
| 7. Model building | Logistic regression and HistGradientBoosting are implemented for current scopes, with saved evaluation and artifacts. The email's Random Forest, XGBoost, SVM, and neural-network list is not implemented as a comparative suite; avoid broadening models until research scope and evaluation protocol are agreed. |
| 8. Multi-disease integration | CLI inference and a report preview span multiple tasks. A patient-input application or prediction API is not present; `app/api/` and `app/services/` are empty. |
| 9. Explainability | No dedicated explainability module/report was identified in this review. |
| 10. Frontend and deployment | A static results preview exists, but it is not an interactive prediction frontend. No deployment configuration or live service was identified. |

The email's original milestone date is not carried forward as a current deadline. Agree on updated dates and deliverables with the supervisor rather than inferring them from the email thread.

## Next Action Items

These actions are recommendations, not work claimed as complete. Confirm the intended study with the supervisor before expanding disease scope or building a user-facing prediction tool.

### Priority 0: Confirm Scope and Intended Use

- [ ] Confirm whether the deliverable remains the three currently supported disease concepts or is expected to add liver disease, anemia, Parkinson's disease, and breast cancer. For each added disease, require an identified dataset, target definition, feature schema, and evaluation plan before implementation.
- [ ] Resolve the intended prediction meaning: the current BRFSS work classifies existing self-reported diagnoses; the email's language about predicting diseases and using patient medical parameters may imply clinical screening or future-risk estimation. Do not combine these claims. Update the problem statement, target definitions, and user-facing disclaimers after the decision.
- [ ] Agree on a short milestone list and supervisor review point. The email requests review of completed preprocessing/training work; provide the current repository status and ask for decisions on disease scope, output use, and evaluation expectations.

### Priority 1: Make the Existing Evidence Defensible

- [ ] Add a dataset provenance manifest for every raw/external dataset: source URL or citation, release/version, license/terms, download date, checksum, transformations, and permitted use. Close the legacy CSV citation gap identified in `docs/datasets/DATASET_ASSESSMENT.md`.
- [ ] Audit the legacy kidney result before using it in a presentation: inspect exact split membership, duplicates/near-duplicates, target construction, all remaining target proxies, and the saved test predictions. Re-run with a suitable independent dataset or clearly report the 200-row result as exploratory if independent confirmation is unavailable.
- [ ] Review the legacy heart class-wise confusion matrix and per-class metrics; the macro F1 is modest and the smallest class is sparse. Decide whether the five-class target is the research requirement or whether a different, justified target definition is needed. Do not merge classes solely to inflate scores.
- [ ] Ask whether the BRFSS study requires design-based evaluation. If yes, implement and validate design-aware variance/uncertainty methods using documented strata, PSU, and weight fields; otherwise keep the limitation prominent and describe current weighted analyses as respondent-weighted sensitivity estimates, not design-based inference.
- [ ] Freeze evaluation acceptance criteria per task: prevalence baseline, eligible N/class counts, PR-AUC and ROC-AUC, calibration, threshold-dependent precision/recall/F1, confusion matrices, and subgroup reporting. Keep test data untouched for model/threshold selection and state clearly which evaluation is same-year versus cross-year.

### Priority 2: Complete Research Analysis

- [ ] Produce a legacy-dataset EDA/provenance summary comparable to the BRFSS report, including class balance, missingness, duplicate checks, feature definitions, and limitations.
- [ ] Add a task-appropriate explainability report only after the intended use and feature set are confirmed. Separate predictive associations from causal claims; examine access/use features separately because they may encode healthcare contact or prior diagnosis.
- [ ] Review calibration and threshold choices with the supervisor or intended-use owner. A threshold selected to maximize F1 is not automatically an appropriate operating point for a health-related workflow.
- [ ] Keep the model set small and predeclared. Add other algorithms only when there is a research reason, comparable preprocessing, fixed splits, and a documented selection protocol.

### Priority 3: Build an Application Only After Scope Approval

- [ ] Specify user roles, input fields, missing-value behavior, supported task selection, response semantics, privacy expectations, and how uncertainty/warnings are presented. The current task schemas differ, so one generic input form is not sufficient by itself.
- [ ] If an interactive prototype is approved, implement a thin API/service that reuses the saved artifact pipelines and schemas, then add a frontend for validated single-record inputs and clear non-clinical output. Keep the existing static preview identified as a report viewer.
- [ ] Add API, UI, malformed-input, missing-artifact, and end-to-end tests; avoid collecting or retaining sensitive health data without an explicit privacy and governance design.
- [ ] Treat deployment as a separate approval gate. Before deployment, define hosting, access control, data retention, logging, monitoring, model/version updates, rollback, and safety review. Do not describe the current prototype as a clinical product.

## Verification Performed for This Snapshot

- Ran the repository test suite with the workspace virtual environment: **18 passed** in 35.14 seconds.
- Reviewed repository guidance, README, specification, modeling/inference plans and summaries, dataset assessment, BRFSS reports, training/inference source, tests, artifact layout, and preview HTML.
- Confirmed no `HISTORY.md` existed at review time before creating this record.

## Model Comparison Implementation: 2026-10-21

Implemented `src/training/compare_models.py` for logistic regression, random forest, XGBoost, linear SVM, and MLP across legacy diabetes/heart/kidney; BRFSS tasks also include HistGradientBoosting. Candidate models are stored separately from serving pipelines. The runner records input/split fingerprints and class counts, fits preprocessing on training data, selects binary thresholds on validation data, and selects each task's model using validation PR-AUC (binary) or validation macro F1 (legacy multiclass heart).

The full six-task matrix completed all 33 candidate fits. Outputs are `reports/model-comparison.json`, `reports/figures/model-comparison.png`, and `docs/reports/model-comparison.md`.

Validation leaders are linear SVM for legacy diabetes, random forest for legacy heart, logistic regression tied with random forest/XGBoost/linear SVM for legacy kidney, and XGBoost for all three BRFSS tasks. Legacy input hashes differed from saved training configurations, so fresh deterministic splits were used and flagged. BRFSS input and split fingerprints matched. The perfect kidney scores are treated as a data-quality/leakage investigation signal. Existing serving artifacts were not promoted or overwritten.

Validation performed: seven focused comparison tests and the full suite (25 tests) passed. The chart was visually checked after fixing title/legend overlap; binary accuracy, chart link, and tied leaders are included in the report.

The plan's supervisor-review gate remains open before any change to serving models or claims of intended use.

## Additional Public Dataset Training: 2026-10-21

Downloaded and prepared four separate public cohorts for the project's missing liver, Parkinson's, breast-diagnostic, and anemia examples. Source ZIP/XPT files are under `data/external/`; prepared CSVs and source checksums/class counts are recorded by `src/features/public_disease_benchmarks.py` in `reports/public-disease-dataset-preparation.json`.

Prepared cohorts: UCI ILPD (583 rows; 416/167 liver/no-liver), UCI Parkinsons (195 recordings; 147/48; 32 observed subject IDs), UCI WDBC (569 rows; 212/357 malignant/benign), and NHANES 2021-2023 anemia (5,710 eligible adults; 612/5,098). NHANES labels use adult hemoglobin thresholds and are current-status labels; hemoglobin is excluded from predictors and the report clearly notes correlated CBC features, unweighted metrics, and no future-risk interpretation. Parkinson's outer splits and logistic CV are grouped; the UCI source page says 31 participants while the archive yields 32 parsed IDs, so that discrepancy remains documented.

All five model families completed for all four tasks. Validation leaders were Random Forest for liver; Logistic Regression (tied with Linear SVM) for Parkinson's; Logistic Regression for WDBC and NHANES anemia. Test PR-AUCs are 0.8982, 0.9426, 0.9981, and 0.9979, respectively. These small/specialized benchmarks are exploratory and were not promoted to serving.

Outputs: `reports/public-disease-model-comparison.json`, `reports/figures/public-disease-model-comparison.png`, `docs/reports/public-disease-model-comparison.md`, and isolated candidates under `models/public_benchmark_candidates/`. The full test suite passed with 28 tests before final report-only regeneration; focused comparison tests pass after the latest metadata changes.

## Duplicate-Aware ILPD Evaluation: 2026-12-30

Completed a [separately versioned liver experiment](docs/reports/PHASE-2B-LIVER-EVALUATION-REPORT.md).
All 583 records were retained, with zero exact-profile overlap in the new
holdout versus three spanning groups in the historical split. Logistic
Regression won on validation average precision and was the only candidate
scored on the new test partition. Training-only resampling and a conditional
test group bootstrap characterize distinct sources of variability. No serving
model, historical result, or dataset was replaced.

## Local Research Inference Playground: 2026-12-30

Implemented a localhost-only [research inference playground](docs/reports/RESEARCH-INFERENCE-UI-IMPLEMENTATION-REPORT.md): a FastAPI layer (`app/api`, `app/services`) that reuses `src/inference/predict.py`, and a React/TypeScript interface (`app/web`) with Overview, Research Inference, Model Information and About pages. It serves only the six existing serving tasks (legacy diabetes/heart/kidney and BRFSS diabetes/heart/kidney), generates forms from the saved feature schemas, applies the BRFSS validation-selected thresholds through the existing inference code, and stores or logs no submitted records. No model, dataset, schema, configuration, threshold, or historical report was changed; the serving-model hashes and all protected paths were unchanged (verified against a pre-implementation snapshot). Start with `scripts/start-playground.ps1`. This is a research demonstration, not a clinical tool or deployment; the Priority 3 deployment gate above remains open.

Added a System/Light/Dark color theme switch to the playground interface (2026-12-30): semantic CSS tokens with a dark override, a same-origin pre-paint script, and the preference kept only in browser `localStorage`. It is a presentation change only; no model, dataset, schema, threshold, or API behavior changed. See section 21 of the implementation report.

## Primary References

- [Repository guidance](AGENTS.md)
- [Project overview](README.md)
- [Preprocessing and modeling specification](SPEC.md)
- [Problem statement](docs/project/PROBLEM_STATEMENT.md)
- [Dataset assessment](docs/datasets/DATASET_ASSESSMENT.md)
- [Public disease benchmarks](docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md)
- [Training summary](docs/modeling/TRAINING-SUMMARY.md)
- [Model building and comparison plan](docs/modeling/MODEL-BUILDING-PLAN.md)
- [Model improvement plan](docs/modeling/MODEL-IMPROVEMENT-PLAN.md)
- [Inference summary](docs/inference/INFERENCE-SUMMARY.md)
- [BRFSS 2024 EDA report](docs/datasets/brfss-2024-eda.md)
- [BRFSS model comparison](docs/reports/brfss-model-comparison.md)
- [BRFSS 2023 external-year evaluation](docs/reports/brfss-2023-external-validation.md)
- [Training metrics summary](docs/reports/training-metrics-summary.md)