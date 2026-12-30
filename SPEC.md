# Disease Prediction Data Preparation Specification

### Execution Summary
Logical workflow order in notebooks/01_eda/dataset_preprocessing.ipynb (the scaling cell appears before the split cells in notebook order, so run it only after the split and cleanup objects exist):
1. Token standardization cell -> writes data/processed/*_token_standardized.csv
2. Label encoding cell -> writes data/processed/*_encoded.csv
3. Split cell -> creates splits for diabetes, heart, kidney
4. Missing-target cleanup cell -> creates cleaned_splits
5. Feature scaling cell -> creates scaled_splits for diabetes, heart, kidney
6. Optional kidney diagnostics cell -> confirms dropped target-missing rows

Use cleaned_splits for notebook-level exploration. scaled_splits is produced by fitting StandardScaler to the complete cleaned dataset and is exploratory only; do not use it as final-model training input. Final training must split first and fit preprocessing inside the training pipeline/folds.

## 1. Objective
Build a reproducible preprocessing workflow for three disease prediction datasets:
- Diabetes
- Heart disease
- Kidney disease (CKD)

The workflow standardizes raw data, handles missing values, removes obvious bad rows for training targets, encodes categorical variables, and prepares feature/target splits for modeling.
It also applies feature scaling across all datasets with ID-like column exclusion.
This specification ensures consistent, reproducible preprocessing for multi-disease ML models.

## 2. Scope
This specification covers the steps implemented in the notebook:
- notebooks/01_eda/dataset_preprocessing.ipynb

It also lists generated files under:
- data/processed

## 3. Input Datasets
Raw sources in data/raw:
- ckd-dataset-v2.csv
- diabetes.csv
- heart_disease_uci.csv

## 4. Environment and Dependencies
Required Python libraries include:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- xgboost

Pinned dependency files:
- requirements.txt
- requirements-dev.txt
- requirements-all.txt
- requirements-research.txt (tested full research environment)
- requirements-serving.txt (saved-model inference only)

The declared pins installed and passed `pip check` in an isolated Python
3.12.10 environment, but all six saved serving models failed inference there.
A fresh Windows x86-64 CPython 3.14.3 environment installed the exact serving
pins, passed `pip check`, and reproduced six saved-model schemas, thresholds,
classes and representative probabilities. This does not certify Python 3.11,
other platforms, training dependencies or model portability in general; see
`docs/reports/PHASE-1.6-IMPLEMENTATION-REPORT.md`.

The complete research lock in `requirements-research.txt` installed on
Windows x86-64 with CPython 3.14.0; all 117 pinned distributions matched and
`pip check` passed. The full test suite passed **70 tests** with one
environment-dependent symlink test skipped. Small synthetic Logistic
Regression and XGBoost fits, joblib save/load and prediction equality also
passed. This certifies the tested environment only; the requirements file does
not install or pin the Python interpreter. See
`docs/reports/PHASE-2A-IMPLEMENTATION-REPORT.md`.

## 4.1 Versioned Output Workflows

The BRFSS 2024 and public benchmark preparation commands accept
`--experiment-id` and `--experiment-root` together. In this mode, prepared
CSVs, provenance, EDA reports, and figures are placed under a newly reserved
experiment directory; their historical direct-command paths remain unchanged
for compatibility. Training and report workflows with versioned modes are
documented in `docs/project/EXPERIMENT-VERSIONING.md`.

The notebook cells below still write their historical files directly under
`data/processed`; they do not participate in the versioned CLI modes. Do not
execute those cells over protected outputs without first arranging an isolated
workspace and checking every notebook output path.

## 5. Implemented Workflow

### Step 1: Initial dataset loading and summary
Implemented in the EDA notebook to inspect:
- Head rows
- Shape
- Column names
- Info and descriptive statistics
- Missing value counts and percentages

### Step 2: Missing value handling
Rule-based imputation was applied:
- Numeric columns: fill with column mean
- Categorical columns: fill with column mode

Intermediate cleaned files are written as:
- data/processed/<dataset>_cleaned.csv

### Step 3: Duplicate handling
Duplicate rows are detected and removed using pandas drop_duplicates().

### Step 4: Outlier handling (IQR)
Outliers are identified on numeric columns with IQR bounds:
- Lower = Q1 - 1.5 * IQR
- Upper = Q3 + 1.5 * IQR

Rows outside bounds on any numeric column are removed in the outlier step.

### Step 5: Token standardization (categorical cleanup)
Before encoding, noisy categorical tokens are standardized.

Missing-like/noisy tokens mapped to NA:
- empty string
- ?
- na
- n/a
- none
- null
- nan
- discrete
- class
- p
- meta

Outputs written as:
- data/processed/<dataset>_token_standardized.csv

### Step 6: Label encoding
Categorical columns are label-encoded using sklearn LabelEncoder.

Important implementation details:
- Standardized files are preferred as inputs
- Raw files are fallback only when standardized files are absent
- Missing values are preserved during encoding using nullable Int64 columns

Encoded outputs:
- data/processed/ckd-dataset-v2_encoded.csv
- data/processed/diabetes_encoded.csv
- data/processed/heart_disease_uci_encoded.csv

### Step 7: Feature and target split
Each encoded dataset is split into X and y using explicit target mapping:
- diabetes -> Outcome
- heart -> num
- kidney -> class

In-memory structure:
- splits[dataset_name]['X']
- splits[dataset_name]['y']

### Step 8: Missing target cleanup
Rows with missing target values are removed from each split.

In-memory cleaned structure:
- cleaned_splits[dataset_name]['X']
- cleaned_splits[dataset_name]['y']

Observed result from execution:
- diabetes: 0 rows dropped
- heart: 0 rows dropped
- kidney: 2 rows dropped (empty/invalid target rows)

### Step 9: Kidney dropped-row diagnostics
A diagnostic cell identifies and prints kidney rows dropped due to missing target.

Observed diagnostic result:
- Dropped kidney indices: [0, 1]
- Rows were effectively all-NaN records

### Step 10: Exploratory feature scaling for all datasets
Feature scaling is applied with sklearn StandardScaler in a loop over all available datasets.

Implementation details:
- Source preference: cleaned_splits is used when available; otherwise splits is used
- Scaling scope: all non-ID columns are scaled per dataset
- ID-like exclusion rules:
	- column name equals id
	- column name ends with _id
- Dataframe reconstruction preserves original column order while avoiding dtype-assignment conflicts

This notebook cell fits each scaler on all rows available in its source split. Its `scaled_splits` output is for exploration and diagnostics, not final model training or held-out evaluation. For final modeling, create train/validation/test partitions first and fit imputers, encoders, scalers, and other learned transforms only on training data or training folds; apply the fitted transforms to validation and test data. The reusable training implementation follows this pipeline-based rule.

In-memory outputs per dataset:
- scaled_splits[dataset_name]['X'] -> scaled feature dataframe
- scaled_splits[dataset_name]['y'] -> target series (unchanged)
- scaled_splits[dataset_name]['scaler'] -> fitted scaler object (or None if no columns eligible)
- scaled_splits[dataset_name]['scaled_columns'] -> scaled columns list
- scaled_splits[dataset_name]['excluded_columns'] -> excluded ID-like columns

Observed result from execution:
- diabetes scaled successfully
- heart scaled successfully (id excluded)
- kidney scaled successfully
- eligible nonconstant exploratory scaled columns have means approximately 0 and standard deviations approximately 1; these outputs are not final-model inputs

## 6. Artifacts Produced

### Notebook
- notebooks/01_eda/dataset_preprocessing.ipynb

### Processed Data Files
- data/processed/ckd-dataset-v2_cleaned.csv
- data/processed/diabetes_cleaned.csv
- data/processed/heart_disease_uci_cleaned.csv
- data/processed/ckd-dataset-v2_token_standardized.csv
- data/processed/diabetes_token_standardized.csv
- data/processed/heart_disease_uci_token_standardized.csv
- data/processed/ckd-dataset-v2_encoded.csv
- data/processed/diabetes_encoded.csv
- data/processed/heart_disease_uci_encoded.csv

## 7. Current Assumptions
- Encoded datasets are the configured legacy baseline inputs; the training code validates and removes rows with missing targets before splitting.
- Use cleaned_splits for notebook exploration after missing-target cleanup.
- scaled_splits reflects full-data notebook scaling and is exploratory only; final training uses train-fitted pipeline transformations.
- Notebook label encoding supports legacy preparation; training pipelines apply dataset-aware transformations, including one-hot encoding for nominal categorical features.

## 8. Modeling Boundary

Model training, evaluation, and inference are implemented in `src/training/` and `src/inference/`; this notebook specification describes legacy exploratory preparation. The training pipelines fit imputation, scaling, and categorical transformations on training partitions/folds and persist them with the estimator. Do not separately encode or scale held-out modeling data using transformations learned from the full notebook dataset. See `AGENTS.md` for current evaluation, leakage, and artifact safeguards.

## 9. Quick Execution Checklist
Use this checklist when rerunning the pipeline in the notebook.

1. Open and run imports in notebooks/01_eda/dataset_preprocessing.ipynb.
2. Run token standardization cell.
	- Expected output files: data/processed/*_token_standardized.csv
3. Run label encoding cell.
	- Expected output files: data/processed/*_encoded.csv
4. Run split cell for all datasets.
	- Expected in-memory object: splits
5. Run missing-target cleanup cell.
	- Expected in-memory object: cleaned_splits
6. Run feature scaling cell.
	- Expected in-memory object: scaled_splits
7. Optional: run kidney dropped-row diagnostics cell.
8. Use `cleaned_splits` for notebook exploration and `scaled_splits` for diagnostics only. Final modeling uses training-partition-fitted pipeline transformations.

## 10. Notebook Success Criteria
- All three encoded files exist under data/processed.
- splits contains keys: diabetes, heart, kidney.
- cleaned_splits contains keys: diabetes, heart, kidney.
- scaled_splits contains keys: diabetes, heart, kidney for notebook exploration only.
- Kidney cleanup drops only clearly invalid rows (currently 2 all-NaN target rows).
- Heart dataset excludes id from scaling while preserving column order.

## 11. Logistic Regression Baseline Training
Implementation is provided in:
- src/training/logistic_baseline.py
- src/training/train_logistic.py

Training workflow:
1. Load encoded inputs from data/processed.
2. Build features and target using explicit mapping:
	- diabetes -> Outcome
	- heart -> num
	- kidney -> class
3. Drop rows with missing targets.
4. Exclude ID-like feature columns before training:
	- column name equals id
	- column name ends with _id
5. Apply dataset-specific exclusions before training:
	- kidney -> drop affected (target leakage: perfect inverse proxy for class)
6. Run a fail-fast leakage guard that blocks training when any integer-like feature is a near-perfect direct or inverse proxy of the target.
7. Create stratified train/validation/test splits (70/15/15).
8. Train a leakage-safe scikit-learn Pipeline:
	- Diabetes and kidney use the existing numeric-only path:
		- SimpleImputer(strategy=median)
		- StandardScaler
		- LogisticRegression (class_weight=balanced)
	- Heart uses a type-aware ColumnTransformer path because it includes nominal medical categorical variables (cp, restecg, slope, thal, sex, fbs, exang, dataset):
		- Numeric branch: SimpleImputer(strategy=median) + StandardScaler
		- Categorical branch: SimpleImputer(strategy=most_frequent) + OneHotEncoder(handle_unknown="ignore")
		- LogisticRegression (class_weight=balanced)
9. Tune C with GridSearchCV and refit best pipeline.
10. Evaluate on validation and test splits.

Metrics:
- Binary tasks: F1, precision, recall, ROC-AUC, PR-AUC, confusion matrix
- Multiclass tasks: macro F1, macro precision, macro recall, ROC-AUC (OvR macro), confusion matrix

Current heart multiclass snapshot:
- Best C: 0.1
- Validation macro F1: 0.4031
- Test macro F1: 0.3712
- Validation macro ROC-AUC (OvR): 0.7882
- Test macro ROC-AUC (OvR): 0.7874

Run command:
- python -m src.training.train_logistic --dataset all

## 12. Training Artifacts Produced
For each dataset in models/<dataset>/:
- logistic_pipeline.joblib
- metrics.json
- feature_schema.json
- train_config.json

feature_schema.json contains:
- feature_columns
- dropped_columns
- dropped_column_reasons
- target_column

Cross-dataset reports:
- reports/training-metrics-summary.json
- docs/reports/training-metrics-summary.md

## 13. BRFSS 2024 Large-Cohort Extension

The BRFSS 2024 respondent file is a separate large cohort, not a row-wise append to the Pima diabetes, UCI heart, or CKD data. Those datasets have different populations, feature definitions, and outcome semantics.

Source and preparation:
- Input: `data/external/brfss_2024.parquet`, a CDC-derived, commit-pinned Parquet conversion of the official CDC BRFSS 2024 release.
- Expected source rows: 457,670; the preparation report records the local SHA-256.
- Run: `python -m src.features.brfss_2024`.
- Outputs: `data/processed/brfss_diabetes.csv`, `brfss_heart.csv`, and `brfss_kidney.csv`, EDA Markdown at `docs/datasets/brfss-2024-eda.md`, JSON under `reports`, and figures under `reports/figures`.
- The three output cohorts use shared demographic, behavior, and general-health predictors; outcome variables and `_LLCPWT` are excluded from predictors. `_LLCPWT` is retained in the cohort file for analysis only.
- Missing/invalid predictors are retained as missing and imputed inside each training fold. Categorical fields use most-frequent imputation and one-hot encoding; numeric fields use median imputation and standardization.

Targets and observed eligible rows:
- `brfss_diabetes`: `DIABETE4=1` -> positive, `DIABETE4=3` -> negative; pregnancy-only diabetes, prediabetes, and nonresponse are excluded. Current eligible N: 441,934.
- `brfss_heart`: CDC-derived `_MICHD=1` -> positive, `_MICHD=2` -> negative. Current eligible N: 452,464.
- `brfss_kidney`: `CHCKDNY2=1` -> positive, `CHCKDNY2=2` -> negative; nonresponse is excluded. Current eligible N: 455,691.

Training and inference:
- `python -m src.training.train_logistic --dataset brfss-all` trains the three BRFSS tasks using the same stratified 70/15/15 split, train-fold preprocessing, C grid search, and artifact schema as the existing logistic baseline.
- `python -m src.training.compare_brfss_models` compares logistic regression, 12-feature HistGradientBoosting, and a 15-feature access-augmented HistGradientBoosting model on the saved split fingerprints, selecting by validation PR-AUC. The added fields are `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`; interpret their contribution as healthcare-access/utilization signal, not purely biological risk. The current winner is saved as `selected_pipeline.joblib`; logistic and 12-feature tree baselines remain available.
- The selected access-augmented model is sigmoid-calibrated using 3-fold cross-validation on training rows only; calibration is promoted only if validation Brier improves. The selected F1 threshold is learned on validation predictions and used by inference.
- The comparison also fits a separate survey-weighted HistGradientBoosting candidate using `_LLCPWT` normalized to mean 1 on training rows. Weighted and unweighted metrics are reported separately; the weighted candidate is a sensitivity analysis and not automatically selected.
- `docs/reports/brfss-model-comparison.md` reports model-family metrics, fit times, weighted/unweighted Brier, calibration decision, and validation-selected operating thresholds. The test split is not used to select the model or threshold.
- `python -m src.training.validate_brfss_external` evaluates the frozen 2024 models/thresholds on 2023 without retuning. This is historical cross-year transportability, not prospective validation. Results are in `docs/reports/brfss-2023-external-validation.md`.
- Current selected-model test PR-AUC: diabetes 0.4049, heart 0.3322, kidney 0.1785. Test F1 at validation-selected thresholds: 0.4593, 0.3958, and 0.2599, respectively.
- `--dataset all` continues to mean only the original three legacy datasets.
- Inference dataset keys are `brfss_diabetes`, `brfss_heart`, and `brfss_kidney`.
- The selected BRFSS serving models are unweighted; a separate survey-weighted candidate is retained as a sensitivity comparison, and weighted prevalence is reported in EDA. Predictions represent self-reported prior diagnoses and are not clinical diagnoses or future-onset estimates.

## 14. Model Family Comparison

Implementation: `src/training/compare_models.py`.

Run the controlled comparison for all six existing dataset tasks:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models --dataset all
```

Supported selectors are `all`, `legacy-all`, `brfss-all`, and each key in the dataset configuration. Candidate families are logistic regression, random forest, XGBoost, linear SVM, and scikit-learn MLP; BRFSS also compares the existing HistGradientBoosting model. Preprocessing is fitted within each training pipeline. BRFSS runs require the saved input hashes and split fingerprints to match. The runner recreates deterministic legacy splits from current input; it reports a mismatch if a recorded reference hash differs, or an unverified historical match when the reference hash is absent.

Selection is per task: validation PR-AUC for binary tasks and validation macro F1 for legacy multiclass heart disease. Binary decision thresholds are chosen on validation scores only. The held-out test split is reported separately and is not used to select models or thresholds. Candidate pipelines are stored under `models/comparison_candidates/<dataset>/`; these do not replace serving artifacts.

Outputs:
- `reports/model-comparison.json` contains candidate status, parameters, class counts, hashes, split fingerprints, warnings, metrics, and runtimes.
- `reports/figures/model-comparison.png` shows validation and test scores in separate panels per task, with prevalence references for binary tasks and validation leaders marked.
- `docs/reports/model-comparison.md` summarizes per-task results and limitations.

The current run completed every candidate. Validation leaders were linear SVM for legacy diabetes, random forest for legacy heart, logistic regression tied with random forest/XGBoost/linear SVM for legacy kidney, and XGBoost for each BRFSS task. The multiple perfect legacy kidney scores are an investigation signal on a small dataset, not evidence of expected generalization. The legacy serving configs lack input and split hashes; interpret the comparison's recreated splits separately from historical serving results because equivalence cannot be established. BRFSS remains self-reported prior-diagnosis classification, not clinical or future-onset prediction.

Future logistic training configs record the saved model SHA-256, runtime package
versions, and training-CV selection metric alongside input and split hashes.
Future model-family comparison reports record candidate SHA-256 values and
runtime versions. These are generated at training time; they do not establish
missing historical provenance. Source version, execution command, and complete
environment capture still require an experiment manifest.

## 15. Additional Public Disease Benchmarks

Preparation is implemented in `src/features/public_disease_benchmarks.py`. The sources are downloaded separately into `data/external/`; do not concatenate them with the legacy or BRFSS cohorts.

Run cohort preparation after downloading the files listed in `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`:

```powershell
.\.venv\Scripts\python.exe -m src.features.public_disease_benchmarks
```

Prepared outputs are `data/processed/uci_liver.csv`, `uci_parkinsons.csv`, `uci_breast.csv`, and `nhanes_anemia.csv`. The source URL, citation/license, checksum, row count, target, and class counts are written to `reports/public-disease-dataset-preparation.json`.

Tasks and targets:
- `uci_liver`: UCI ILPD `Selector=1` -> liver disease; `Selector=2` -> no liver disease. The `Gender` feature uses categorical imputation and one-hot encoding.
- `uci_parkinsons`: UCI voice-recording `status` target. `subject_id` is dropped as a predictor; train/validation/test and logistic CV are grouped by parsed recording-name prefix. Participant-disjointness is unverified because UCI describes 31 participants but 32 prefixes occur.
- `uci_breast`: WDBC `M` -> malignant and `B` -> benign. The UCI row ID is excluded from predictors; features are FNA-image measurements.
- `nhanes_anemia`: NHANES 2021-2023 participants aged 20+ are labeled from CBC hemoglobin using WHO cutoffs (<13.0 g/dL male, <12.0 g/dL female); women aged 20-44 require an explicitly nonpregnant status. Hemoglobin is excluded from predictors because it defines the target. `_SURVEY_WEIGHT` is retained in the prepared CSV but excluded from features. Reported metrics are unweighted; survey strata, PSU, and weights are not used for population inference.

Train and compare five model families across these tasks:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models --dataset public-benchmarks --candidate-dir models/public_benchmark_candidates --output reports/public-disease-model-comparison.json --markdown-output docs/reports/public-disease-model-comparison.md --chart-output reports/figures/public-disease-model-comparison.png
```

The full run completed all 20 candidate fits. Validation leaders were Random Forest for liver (validation/test PR-AUC 0.9026/0.8982), Logistic Regression for Parkinson's (1.0000/0.9426, tied with Linear SVM on validation), and Logistic Regression for WDBC (0.9939/0.9981) and NHANES anemia (0.9998/0.9979). These are dataset-specific results, not evidence of clinical utility or cross-population generalization. Parkinson's has only 195 recordings and the downloaded file contains 32 observed subject IDs despite UCI's page describing 31 participants. NHANES anemia is current-status classification from a derived threshold and correlated CBC measures, not future-risk prediction.

Candidate artifacts are stored under `models/public_benchmark_candidates/`; existing serving artifacts are unchanged. Full dataset provenance and interpretations are in `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md` and `docs/reports/public-disease-model-comparison.md`.

## 16. Versioned Experiment Safety

Opt-in commands reserve a fresh directory and write separate planned and final
manifests with input and output hashes. See [experiment versioning](docs/project/EXPERIMENT-VERSIONING.md)
for supported workflows, including the separate BRFSS and reporting commands.
Unversioned direct invocations can still overwrite their historical outputs.
Versioned BRFSS external evaluation records the frozen model, configuration,
schema and source hashes before scoring, checks inputs and report provenance
against that plan, and records the known 2023 source revision only when its
SHA-256 matches. An in-memory prepared cohort has no separate file checksum;
these checks do not establish identities for an earlier evaluation.

The [Phase 2B ILPD protocol](docs/research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md)
adds an opt-in evaluator without changing the historical public benchmark
workflow. It retains all rows, groups identical predictors before splitting,
fits pipelines within grouped training folds, selects by validation average
precision, and evaluates only the frozen winner on test. Run artifacts include
the split assignments, training-only stability results and conditional test
intervals. See the [Phase 2B report](docs/reports/PHASE-2B-LIVER-EVALUATION-REPORT.md).
Do not use the notebook's full-data scaling for model evaluation.

## 17. Local Research Inference Playground

A localhost-only web application (`app/services`, `app/api`, `app/web`; start with
`scripts/start-playground.ps1` or `python -m app.api`) demonstrates inference with the
six configured serving models. It adds no preprocessing, training, thresholds, or
artifacts: it reuses `src/inference/predict.py`, builds forms from the saved
`feature_schema.json` files, and serves only the legacy and BRFSS serving tasks.
Public benchmark candidates and comparison leaders are not exposed. Submitted records
are neither logged nor stored. Output is labelled a research model classification,
not a clinical diagnosis. The interface offers System, Light and Dark color themes
through semantic design tokens; only the theme preference is kept in the browser
(`localStorage`, key `playground.theme`), and the theme never affects model inputs or
outputs. See [implementation report](docs/reports/RESEARCH-INFERENCE-UI-IMPLEMENTATION-REPORT.md)
and [inference summary](docs/inference/INFERENCE-SUMMARY.md).
