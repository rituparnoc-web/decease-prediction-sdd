# Current Project State Report

Assessment date: 2026-12-30

Scope: read-only audit of the observed working tree, with this report as the only new repository file. No source, test, data, notebook, model, dependency, existing report, or application file was changed during this audit. The worktree already contained unrelated uncommitted changes when the audit began; this report assesses the current contents and does not attribute those changes.

## Evidence labels

- **[VERIFIED]** Directly inspected, measured, or executed during this assessment.
- **[DOCUMENTED]** Stated in an existing repository document or saved report, but not independently re-created unless specified.
- **[INFERRED]** Interpretation supported by observed implementation or values; not direct evidence of causality.
- **[NOT VERIFIED]** Evidence is missing or the claim could not be independently confirmed.

## 1. Executive Summary

- **[VERIFIED]** The repository supports ten separate classification tasks: three legacy datasets, three CDC BRFSS tasks, and four public benchmark tasks. They have different populations, feature definitions, labels, and intended estimands; they are not one pooled multi-disease cohort.
- **[VERIFIED]** Reusable training and evaluation code exists for Logistic Regression, Random Forest, XGBoost, Linear SVM, and MLP on the configured tasks; BRFSS comparisons also include HistGradientBoosting. Training imputers, encoders, and scalers are fitted within training pipelines. Binary candidate selection is by validation PR-AUC and legacy multiclass heart selection is by validation macro-F1. Test metrics are calculated after selection.
- **[VERIFIED]** Legacy serving artifacts are logistic pipelines. BRFSS serving artifacts are 15-feature, access-augmented, sigmoid-calibrated HistGradientBoosting pipelines with validation-selected thresholds. Public benchmark models are comparison candidates and are not saved serving models.
- **[VERIFIED]** The main task-level research cautions are: perfect CKD metrics on a 200-row modeling cohort; legacy diabetes zero values that may be missing-value sentinels; BRFSS prior-diagnosis labels and healthcare-access predictors; anemia labels constructed from same-visit hemoglobin with correlated CBC predictors; a 5-class heart task with very weak minority-class results; and group/duplicate or provenance limits in small public benchmarks.
- **[VERIFIED]** BRFSS 2023 frozen-model evaluation is cross-year transportability evidence, not prospective validation. Its respondent-weighted sensitivity results and bootstrap intervals are not survey-design-based inference.
- **[VERIFIED]** The existing test suite passed: 32 tests in 19.00 seconds as reported by pytest (21.38 seconds wall time for the command). Three BRFSS serving pipelines also loaded and returned predictions for a synthetic, schema-valid record. No training or artifact regeneration was run.
- **[VERIFIED]** No P0 defect or confirmed train/test model-selection leakage was found. The project is suitable as an exploratory, reproducible comparative-ML codebase, but the currently saved evidence is not yet sufficient for strong population, clinical, causal, or future-onset claims.
- **[INFERRED]** Research readiness is **partially complete**. Before final study conclusions, prioritize verifying legacy source semantics and zero coding, investigating the CKD result, pinning data/model/environment provenance, and predeclaring an evaluation design that matches each target.

## 2. Confirmed Research Objective

**[VERIFIED - user-confirmed scope]** The objective governing this assessment is:

> Comparative Evaluation of Machine Learning Algorithms for Multi-Disease Classification Using Heterogeneous Healthcare Datasets.

This is an academic comparative-modeling objective, not a requirement to build a deployed application.

**[DOCUMENTED]** `docs/project/PROBLEM_STATEMENT.md` still frames the core as a reproducible preprocessing and logistic-baseline/inference foundation for diabetes, heart disease, and CKD. The current implementation also has BRFSS and four public benchmark tasks, and a broader model-comparison suite. This is a scope/documentation mismatch, not evidence that the implementation is incorrect. The user-confirmed objective controls this report.

The report treats every task as a separate experiment unless a documented and methodologically justified comparison says otherwise. In particular:

- BRFSS outcomes indicate **self-reported prior diagnoses**, not measured clinical disease or future onset.
- NHANES anemia indicates **same-visit hemoglobin-threshold status**, not future anemia risk.
- UCI Parkinsons classifies voice recordings; UCI WDBC uses image-derived cytology measurements; ILPD is a small liver benchmark.
- These tasks cannot be ranked as equivalent prediction problems merely by comparing raw AUC or F1 values.

## 3. Repository Architecture

### Main components and data flow

1. **Legacy preparation:** `data/raw/{diabetes.csv,heart_disease_uci.csv,ckd-dataset-v2.csv}` and `notebooks/01_eda/dataset_preprocessing.ipynb` feed encoded legacy files under `data/processed/`. The notebook is exploratory; the configured training inputs are the encoded CSVs.
2. **BRFSS preparation:** `src/features/brfss_2024.py` reads the pinned 2024 Parquet source under `data/external/`, recodes predictors and targets, builds three separate eligible cohorts, and writes prepared CSVs plus EDA outputs.
3. **Public benchmark preparation:** `src/features/public_disease_benchmarks.py` reads three UCI archives and NHANES XPT files, prepares four independent CSVs, and records a machine-readable source manifest.
4. **Task registry and training:** `src/training/config.py` declares the ten dataset keys, input filenames, target columns, Parkinson subject group, and categorical features. `src/training/logistic_baseline.py` contains split, preprocessing, logistic tuning, target-proxy checking, metrics, and artifact-writing logic.
5. **Comparisons:** `src/training/compare_models.py` trains shared candidate families into isolated candidate directories and writes JSON, Markdown, and chart outputs. `src/training/compare_brfss_models.py` implements the dedicated BRFSS feature-group, survey-weight, calibration, threshold, bootstrap, and subgroup analysis. `src/training/validate_brfss_external.py` scores the frozen 2024 BRFSS serving artifacts on 2023 data.
6. **Serving interface:** `src/inference/predict.py` loads joblib pipelines with JSON feature schemas/configuration, validates input records, emits probabilities and warnings, and applies configured BRFSS thresholds.
7. **Reports and app:** `reports/` contains machine-readable metrics/provenance and figures; `docs/` holds research and workflow documentation. `app/ui/preview.html` and `app/ui/interview-prep.html` are static HTML pages. `app/api/` and `app/services/` contain no files.

### Strengths

- Clear task registry and separate cohort files rather than concatenating incompatible datasets.
- Reusable pipelines and schemas, deterministic seed defaults, isolated comparison candidate paths, and persisted BRFSS input/split fingerprints.
- Validation-based model and threshold selection with a separate held-out test evaluation.
- Group-disjoint Parkinson outer splits and grouped logistic cross-validation.
- Explicit domain-based exclusion of the kidney `affected` target proxy and NHANES hemoglobin/weight columns.
- Reports state important target limitations and distinguish cross-year, respondent-weighted, and design-based claims.

### Weaknesses and boundaries

- Legacy raw sources lack a complete source/version/license/checksum manifest. Legacy saved training configs lack input and split fingerprints.
- Public model comparison metadata records prepared-input hashes, but no per-task public training configs are saved beside the candidates.
- Notebook cells contain exploratory operations and are not a reliable, linear Run-All workflow.
- Only one seeded holdout is used for most model comparisons; most tasks lack uncertainty intervals or repeated-run stability results.
- Public benchmark candidates are not inference-ready. The CLI's task choices are broader than the available serving artifacts.
- Static HTML pages are not a prediction application or API. This is not a research blocker under the confirmed objective.

## 4. Dataset Inventory

Feature counts below are **model input counts after target and identifier/forced-proxy exclusions**, except where the serving schema explicitly uses 15 BRFSS features. Prepared counts and targets were re-read from the current files.

| Task | Source file(s) -> prepared training file | Target and positive/label meaning | Prepared N; model inputs | Class distribution |
|---|---|---|---:|---|
| `diabetes` | `data/raw/diabetes.csv` -> `data/processed/diabetes_encoded.csv` | `Outcome`: 0/1 diabetes label in the legacy/Pima benchmark documented by the project | 768; 8 | 0: 500, 1: 268 |
| `heart` | `data/raw/heart_disease_uci.csv` -> `data/processed/heart_disease_uci_encoded.csv` | `num`: five classes 0-4; current inference labels 0 as no disease and 1-4 as severity levels | 920; 14 (drops `id` and target) | 0: 411, 1: 265, 2: 109, 3: 107, 4: 28 |
| `kidney` | `data/raw/ckd-dataset-v2.csv` -> `data/processed/ckd-dataset-v2_encoded.csv` | `class`: CKD=0, not-CKD=1 after encoding; `affected` is a perfect inverse proxy and is excluded | 200 valid target rows from 202; 27 | 0: 128, 1: 72 |
| `brfss_diabetes` | `data/external/brfss_2024.parquet` -> `data/processed/brfss_diabetes.csv` | `DIABETE4`: code 1 self-reported diabetes; code 3 no diabetes; other specified responses excluded | 441,934; 12 baseline, 15 serving | 0: 376,125, 1: 65,809; positive prevalence 14.891% |
| `brfss_heart` | Same 2024 source -> `data/processed/brfss_heart.csv` | `_MICHD`: self-reported MI or coronary heart disease indicator | 452,464; 12 baseline, 15 serving | 0: 410,126, 1: 42,338; positive prevalence 9.357% |
| `brfss_kidney` | Same 2024 source -> `data/processed/brfss_kidney.csv` | `CHCKDNY2`: self-reported kidney disease indicator | 455,691; 12 baseline, 15 serving | 0: 431,939, 1: 23,752; positive prevalence 5.212% |
| `uci_liver` | `data/external/uci_ilpd_225.zip` -> `data/processed/uci_liver.csv` | UCI Selector 1 -> liver disease=1; Selector 2 -> 0 | 583; 10 | 0: 167, 1: 416 |
| `uci_parkinsons` | `data/external/uci_parkinsons_174.zip` -> `data/processed/uci_parkinsons.csv` | UCI `status`: Parkinson's=1, healthy=0 | 195 recordings; 22 (drops `subject_id`) | 0: 48, 1: 147 |
| `uci_breast` | `data/external/uci_wdbc_17.zip` -> `data/processed/uci_breast.csv` | WDBC M=malignant=1, B=benign=0 | 569; 30 (drops ID) | 0: 357, 1: 212 |
| `nhanes_anemia` | `data/external/nhanes_2021_2023_DEMO_L.xpt` + `...CBC_L.xpt` -> `data/processed/nhanes_anemia.csv` | Same-visit hemoglobin: <13.0 g/dL males, <12.0 g/dL females, with specified adult/pregnancy eligibility | 5,710; 23 (drops hemoglobin and survey weight) | 0: 5,098, 1: 612 |

Target/source implementation references: `src/training/config.py`, `src/features/brfss_2024.py`, `src/features/public_disease_benchmarks.py`, and `src/training/logistic_baseline.py`.

## 5. Dataset Quality and Provenance

### Legacy datasets

| Task | Missingness and duplicates [VERIFIED] | Provenance, exclusions, and limitations |
|---|---|---|
| Diabetes | Raw file has 0 null cells and 0 exact duplicate rows. It contains zero values in Glucose (5), BloodPressure (35), SkinThickness (227), Insulin (374), and BMI (11). | Existing project documentation identifies this as the legacy/Pima diabetes benchmark, but exact source release, download URL/date, checksum, and license are not recorded beside the source CSV. The model pipeline treats zeros as numeric values; it only imputes NaN. Whether each zero is an invalid/missing sentinel must be checked against the exact source documentation before interpreting results. The narrow legacy cohort is not a general population sample. |
| Heart | Raw file has 1,759 missing cells and 0 exact duplicate full rows. Two repeated predictor profiles were found in the eligible modeling data; neither profile crosses train/validation/test. | `num` is modeled as five-class classification, not a binary `num > 0` target. This affects the research question and class imbalance. Current source file includes Cleveland (304), Hungary (293), VA Long Beach (200), and Switzerland (123) records; it has no pinned source release/checksum/license. `id` is dropped. Test support for class 4 is four records. |
| Kidney | Raw file has 27 actual null cells, one `discrete` target token, one missing target, and no raw full-row duplicates. The encoded prepared file has two duplicate participating rows at indices 0 and 1; both have missing target and are excluded before modeling. The eligible 200-row feature matrix has no repeated feature rows and no duplicate group crossing splits. | The `affected` field is exactly inverse to the encoded target in valid rows and is explicitly forced out. The current target-proxy scan found no hard failures or warnings among remaining model features. Raw source version/license/checksum is not pinned. The 200-row modeling cohort is small; perfect results are not independently validated. |

**[VERIFIED]** The raw diabetes file's zero counts are not null counts. This distinction matters: the production training imputer replaces missing values, not zero-coded values. **[NOT VERIFIED]** The assessment did not establish the intended meaning of each source zero from a source codebook; do not automatically recode without checking that provenance.

### BRFSS

- **[VERIFIED]** BRFSS 2024 source is `data/external/brfss_2024.parquet`, 457,670 records and 19 selected source columns. The implementation pins third-party Parquet revision `4bfe403a04fea665db5b8495194d0f82471753dc` and SHA-256 `652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6`; current file hash matches the pin.
- **[DOCUMENTED]** The underlying source is the CDC 2024 annual BRFSS respondent file, accessed through a pinned `hesscl/quackrfss` Parquet conversion. The original source is cross-sectional survey data.
- **[VERIFIED]** Eligible row counts differ by task because invalid/ambiguous target responses are excluded. The code maps diabetes `DIABETE4` codes 1/3 and heart `_MICHD` and kidney `CHCKDNY2` codes 1/2. Missing/invalid predictor codes become missing values for pipeline imputation.
- **[VERIFIED]** The common 12 core predictors are `_AGE80`, `PHYSHLTH`, `MENTHLTH`, `_BMI5`, `GENHLTH`, `EXERANY2`, `_SMOKER3`, `SEXVAR`, `EDUCA`, `INCOME3`, `EMPLOY1`, and `_RACE`. The selected serving schema additionally uses `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`.
- **[VERIFIED]** The prepared files have respectively 195,677, 198,941, and 201,764 missing cells across retained columns; the EDA documents that `INCOME3` alone is missing in about 19.1% of the 2024 raw respondent file. Exact repeated prepared rows/profiles (69/71/71 full-row repeats; 5,737/5,823/5,881 predictor-profile repeats) do **not** establish repeated respondents: respondent identifiers are not retained in the prepared modeling files.
- **[VERIFIED]** `_LLCPWT` is retained for analysis and excluded from predictor schemas. The selected modeling input columns do not retain strata/PSU fields, so the reported weighting is respondent-weighted sensitivity analysis, not full complex-design inference.
- **[VERIFIED]** Current `data/external/brfss_2023.parquet` SHA-256 `078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1` matches `reports/brfss-2023-external-validation.json`. `validate_brfss_external.py` records the computed hash but does not compare it to a pinned expected constant; unlike BRFSS 2024, a changed 2023 source would not fail a hash guard.

### Public benchmarks

| Task | Provenance/label construction | Quality and suitability |
|---|---|---|
| UCI ILPD | **[VERIFIED]** UCI archive 225; source manifest records DOI 10.24432/C5D02C, CC BY 4.0 as stated by UCI, archive SHA-256, byte size, and member name. | 583 rows, 4 missing feature cells, 13 repeated exact row/profile pairs (26 participating rows). Three repeated profile groups occur across train/validation/test. Same-target duplicates can make row-wise random-split metrics optimistic. Useful as an exploratory benchmark, not external clinical validation. |
| UCI Parkinsons | **[VERIFIED]** UCI archive 174; DOI 10.24432/C59C74, CC BY 4.0 as stated by UCI, and archive hash are in the source manifest. Subject IDs are parsed from recording names; 32 IDs are observed, while UCI documentation says 31 participants. | No missing or duplicate rows. Train/validation/test contain 132/30/33 recordings and 22/5/5 subjects; no subject crosses splits. Test has only 12 negative and 21 positive recordings across five people. Useful only with group-level interpretation. |
| UCI WDBC | **[VERIFIED]** UCI archive 17; DOI 10.24432/C5DW2B, CC BY 4.0 as stated by UCI, and archive hash are in the source manifest. | 569 cases, no missing or exact duplicate rows; ID excluded. Inputs are digitized fine-needle-aspirate image measurements, not general symptoms or ordinary questionnaire variables. |
| NHANES anemia | **[VERIFIED]** CDC/NCHS 2021-2023 DEMO_L and CBC_L XPT sources have URLs, SHA-256s, and byte sizes in the manifest. The merge validates one-to-one `SEQN`; hemoglobin defines the label and is dropped from X. Pregnancy status is considered for women 20-44. | 5,710 eligible adults; 110 missing cells across 11 CBC fields (10 each). `_SURVEY_WEIGHT` is retained in the file but not used in the model inputs or reported comparison metrics. The label is constructed from contemporaneous hemoglobin; hematocrit, RBC indices, and other CBC predictors are strongly related to that definition. This is a same-visit measurement classification benchmark, not future risk. NHANES source-specific terms/citation should be followed; the manifest does not supply a UCI-style explicit license string. |

The source manifest is `reports/public-disease-dataset-preparation.json`; cohort logic is in `src/features/public_disease_benchmarks.py`. Legacy source/license gaps are also recorded in `docs/datasets/DATASET_ASSESSMENT.md`.

## 6. Preprocessing and Feature Engineering

### Final modeling paths

- **[VERIFIED]** Legacy and generic candidate training use `Pipeline`/`ColumnTransformer` preprocessing. Numeric median imputation and optional scaling, and categorical most-frequent imputation plus one-hot encoding, are fit inside model pipelines. Logistic C search fits those pipelines within training CV folds. Validation and test rows are transformed by the fitted training pipeline.
- **[VERIFIED]** Heart has explicit numeric and nominal feature handling; ID-like `id` is dropped. Kidney `affected` is dropped with the documented reason "target leakage: perfect inverse proxy for class." Parkinson `subject_id` is retained only for group assignment and then excluded from predictors. NHANES hemoglobin and survey weight are forced out. BRFSS survey weights are excluded from predictors.
- **[VERIFIED]** BRFSS code normalizes BMI units, maps invalid/sentinel feature codes to missing, maps valid target codes, and leaves predictor missingness for train-fitted imputation.
- **[VERIFIED]** Public benchmark preparation performs UCI target recoding, preserves IDs for grouping then removes them from model features, joins NHANES by `SEQN` with one-to-one validation, and computes anemia from the specified thresholds.
- **[VERIFIED]** The leakage guard scans remaining integer-like features for near-exact equality or binary inverse matches (warning threshold 0.90, hard-fail threshold 0.995). It does not detect every continuous, nonlinear, multivariable, semantic, or temporally unavailable proxy; it is a guardrail, not proof of no leakage.

### Notebook and exploratory-only operations

- **[VERIFIED]** `SPEC.md` explicitly says notebook `scaled_splits` is fit over all available rows and is exploratory only; the final modeling pipelines must split first and learn transformations only on training rows/folds.
- **[VERIFIED]** The preprocessing notebook's physical cell order places scaling before the cells that create `splits` and `cleaned_splits`. A fresh top-to-bottom execution therefore reaches the scaling cell before its input objects exist. `SPEC.md` acknowledges that the scaling cell must be run later, and its quick checklist gives the intended manual order. The stored scaling output is not proof of a clean-kernel Run-All workflow.
- **[VERIFIED]** The notebook includes older mean/mode cleaning, in-memory duplicate removal, and an IQR outlier cell. The IQR cell's stored output reports 501 of 920 heart rows as outliers; that cell does not save the filtered frame, and the final training configuration uses the encoded input rather than this in-memory result. These cells should not be mistaken for the final model pipeline or evidence that outliers were removed from model training.
- **[VERIFIED]** The legacy notebook label-encodes categories before modeling splits. Final model pipelines still do train-fitted transforms, but kidney's encoded category columns are numeric in the generic schema; the clinical meaning and ordinal assumptions of those encodings deserve review.
- **[INFERRED]** No feature-selection algorithm is present in the audited training path. Current feature reduction is explicit schema/target/identifier/weight/proxy exclusion, plus the BRFSS 12-vs-15 feature-group comparison.

## 7. Model Training Inventory

| Tasks | Implemented families | Tuning/selection |
|---|---|---|
| Legacy diabetes, heart, kidney | Logistic Regression, Random Forest, XGBoost, Linear SVM, MLP | Logistic C grid is 0.01, 0.1, 1, 10, 100 with up to 5-fold training-only CV; generic comparison models otherwise use fixed candidate settings. Binary selection uses validation PR-AUC; heart uses validation macro-F1. |
| BRFSS diabetes, heart, kidney | The five families above plus HistGradientBoosting; dedicated model workflow also compares logistic, 12-feature HGB, 15-feature access HGB, and respondent-weighted HGB | Generic six-family comparison selects on validation PR-AUC. Dedicated workflow selects on validation PR-AUC, fits sigmoid calibration on training-only 3-fold CV and promotes it when validation Brier improves, then selects the operating threshold using validation F1. |
| UCI liver, Parkinsons, WDBC, NHANES anemia | Logistic Regression, Random Forest, XGBoost, Linear SVM, MLP | Binary validation PR-AUC selection; Parkinson outer split and logistic CV are group-aware. |

The common comparison uses RF (100 trees, max depth 16, minimum leaf 5), XGBoost (180 estimators, depth 4, learning rate 0.05, subsample/column sample 0.8), Linear SVM (linear, C=1), and a one-hidden-layer 32-unit MLP (35 iterations). BRFSS generic HGB uses 150 iterations, 15 maximum leaf nodes, and L2=1. These are fixed candidate configurations, not broad hyperparameter searches. XGBoost's binary scale-positive weight is based on the training class ratio. Exact code is in `src/training/compare_models.py`.

## 8. Model Comparison Results

The values below come from `reports/model-comparison.json`, `reports/public-disease-model-comparison.json`, and current saved artifacts. Binary candidate F1/precision/recall/accuracy use the validation-selected F1 threshold; PR-AUC and ROC-AUC use continuous scores. Results are one saved holdout evaluation per task.

| Task | Validation-selected candidate | Validation primary score | Test primary score | Other test metrics at validation-selected threshold |
|---|---|---:|---:|---|
| Legacy diabetes | Linear SVM | PR-AUC 0.7105 | PR-AUC 0.7761 | ROC-AUC 0.8446; F1 0.6977; precision 0.6667; recall 0.7317; accuracy 0.7759. Brier unavailable for this non-probabilistic SVM. |
| Legacy heart | Random Forest | macro-F1 0.4321 | macro-F1 0.2847 | accuracy 0.4855; macro precision 0.3129; macro recall 0.2877; macro OvR ROC-AUC 0.7901. Class 4 F1=0 with support 4. Test XGBoost macro-F1 is 0.3728, but it was not the validation-selected candidate. |
| Legacy kidney | Logistic Regression (ties RF/XGBoost/SVM) | PR-AUC 1.0000 | PR-AUC 1.0000 | ROC-AUC/F1/precision/recall/accuracy all 1.0000; Brier 0.0023; test confusion matrix `[[19,0],[0,11]]`. |
| BRFSS diabetes, 12-feature comparison | XGBoost | PR-AUC 0.4064 | PR-AUC 0.3935 | ROC-AUC 0.8035; F1 0.4491; precision 0.3494; recall 0.6285; accuracy 0.7704; Brier 0.1886. |
| BRFSS heart, 12-feature comparison | XGBoost | PR-AUC 0.3165 | PR-AUC 0.3219 | ROC-AUC 0.8276; F1 0.3862; precision 0.2825; recall 0.6101; accuracy 0.8186; Brier 0.1778. |
| BRFSS kidney, 12-feature comparison | XGBoost | PR-AUC 0.1651 | PR-AUC 0.1729 | ROC-AUC 0.7953; F1 0.2566; precision 0.1945; recall 0.3769; accuracy 0.8861; Brier 0.1902. |
| UCI liver | Random Forest | PR-AUC 0.9026 | PR-AUC 0.8982 | ROC-AUC 0.7429; F1 0.7879; precision 0.7536; recall 0.8254; accuracy 0.6818; Brier 0.1797. |
| UCI Parkinsons | Logistic Regression (tie with Linear SVM) | PR-AUC 1.0000 | PR-AUC 0.9426 | ROC-AUC 0.8770; F1 0.7778; precision 0.6364; recall 1.0000; accuracy 0.6364; Brier 0.1549. At selected threshold the test confusion matrix is `[[0,12],[0,21]]` (all test recordings predicted positive). |
| UCI WDBC | Logistic Regression | PR-AUC 0.9939 | PR-AUC 0.9981 | ROC-AUC 0.9988; F1 0.9846; precision 0.9697; recall 1.0000; accuracy 0.9884; Brier 0.0131. XGBoost has test PR-AUC 1.0000 but was not validation-selected. |
| NHANES anemia | Logistic Regression | PR-AUC 0.9998 | PR-AUC 0.9979 | ROC-AUC 0.9997; F1 0.9609; precision 0.9885; recall 0.9348; accuracy 0.9918; Brier 0.0046. These near-perfect results classify a same-visit threshold-derived label from correlated CBC features. |

For binary tasks, the following confusion matrices are test-set results at the validation-selected F1 threshold. Rows are actual labels and columns are predicted labels in sorted target order. The Linear SVM threshold is a decision-function score, not a probability.

| Task | Validation-selected threshold | Test confusion matrix |
|---|---:|---|
| Legacy diabetes (Linear SVM) | -0.1051 score | `[[60,15],[11,30]]` |
| Legacy heart (Random Forest) | Not applicable; multiclass | `[[52,5,3,2,0],[11,9,11,8,1],[1,2,2,10,1],[1,1,6,4,4],[0,0,1,3,0]]` |
| Legacy kidney (Logistic Regression) | 0.9190 | `[[19,0],[0,11]]` |
| BRFSS diabetes, 12-feature XGBoost | 0.6193 | `[[44865,11554],[3667,6205]]` |
| BRFSS heart, 12-feature XGBoost | 0.6582 | `[[51682,9838],[2476,3874]]` |
| BRFSS kidney, 12-feature XGBoost | 0.7350 | `[[59228,5563],[2220,1343]]` |
| UCI liver (Random Forest) | 0.4421 | `[[8,17],[11,52]]` |
| UCI Parkinsons (Logistic Regression) | 0.2667 | `[[0,12],[0,21]]` |
| UCI WDBC (Logistic Regression) | 0.4566 | `[[53,1],[0,32]]` |
| NHANES anemia (Logistic Regression) | 0.7733 | `[[764,1],[6,86]]` |

### Interpretation

- **[VERIFIED]** The heart validation winner's test macro-F1 falls from 0.4321 to 0.2847. Class 4 has only four test examples and zero F1 for the selected RF. This is weak, imbalanced multiclass evidence despite an OvR ROC-AUC near 0.79.
- **[VERIFIED]** Four kidney candidate families tie at perfect validation PR-AUC and achieve the same perfect 30-row test classification. This is a genuine saved result, but not evidence of clinical reliability or broad generalization.
- **[VERIFIED]** Parkinson test threshold metrics reflect predicting all 33 test recordings positive. Its PR-AUC and ROC-AUC contain ranking information, but the chosen operating point has no ability to identify test negatives.
- **[VERIFIED]** Liver and Parkinson test supports are small. WDBC and anemia have unusually high metrics, but each has task-specific measurement/label limitations described above.
- **[INFERRED]** BRFSS positive-class PR-AUC is more informative than accuracy because prevalence is only 14.9%, 9.4%, and 5.2%. At the generic XGBoost validation-F1 thresholds, accuracy is below an always-negative classifier's accuracy; this is a threshold trade-off, not evidence that PR-AUC is invalid.
- **[NOT VERIFIED]** No multi-seed performance distribution or statistically paired candidate comparison was available for most tasks. A test-set candidate score must not be used retrospectively to promote a model.

## 9. Model Selection and Inference Status

| Task group | Best validation candidate | Current serving artifact | Status |
|---|---|---|---|
| Legacy diabetes | Linear SVM | Logistic Regression | Candidate and serving choices differ. The SVM's validation PR-AUC is modestly higher; no promotion is justified from one split without a predeclared promotion rule and repeated/independent evidence. |
| Legacy heart | Random Forest | Logistic Regression | Validation winner differs from serving model; test macro-F1 for RF is weak. Keep no promotion decision open pending target/class review and robust validation. |
| Legacy kidney | Logistic (four-way validation tie) | Logistic Regression | Metrics are perfect for current sample; independent validation and source/proxy investigation are required before any strong claim. |
| BRFSS tasks | Generic 12-feature comparison: XGBoost. Dedicated BRFSS 15-feature process: calibrated access-feature HGB. | Calibrated 15-feature HGB for each task | This is an intentional separate workflow, not a contradiction. It selects on validation PR-AUC and calibration validation Brier; threshold is validation-selected. Existing artifacts are present and inference loads them. |
| Public benchmarks | RF liver; LR/SVM tie Parkinson; LR WDBC; LR anemia | None | Candidate-only artifacts under `models/public_benchmark_candidates/`; no public serving pipelines/schemas/configs are present under the serving dataset folders. |

### Current serving-artifact metrics

These are saved serving models, not necessarily the validation winner in the generic candidate comparison. Legacy models use the estimator's default `predict` operating point; BRFSS models use the configured threshold.

| Task | Serving model | Test metrics | Test confusion matrix |
|---|---|---|---|
| Legacy diabetes | Logistic Regression | F1 0.6750; precision 0.6923; recall 0.6585; accuracy 0.7759; ROC-AUC 0.8452; PR-AUC 0.7768 | `[[63,12],[14,27]]` |
| Legacy heart | Logistic Regression | macro-F1 0.3712; macro precision 0.3790; macro recall 0.4198; accuracy 0.5145; macro OvR ROC-AUC 0.7874 | `[[48,7,5,1,1],[9,13,8,7,3],[0,2,4,7,3],[1,2,3,4,6],[0,0,2,0,2]]` |
| Legacy kidney | Logistic Regression | F1/precision/recall/accuracy/ROC-AUC/PR-AUC 1.0000 | `[[19,0],[0,11]]` |
| BRFSS diabetes | Calibrated access-HGB, 15 features | At configured threshold 0.23354: F1 0.4593, precision 0.3604, recall 0.6331; PR-AUC 0.4049; ROC-AUC 0.8127; Brier 0.1051 | `[[45326,11093],[3622,6250]]` |
| BRFSS heart | Calibrated access-HGB, 15 features | At configured threshold 0.19665: F1 0.3958, precision 0.3064, recall 0.5587; PR-AUC 0.3322; ROC-AUC 0.8334; Brier 0.0719 | `[[53488,8032],[2802,3548]]` |
| BRFSS kidney | Calibrated access-HGB, 15 features | At configured threshold 0.11527: F1 0.2599, precision 0.1769, recall 0.4895; PR-AUC 0.1785; ROC-AUC 0.8015; Brier 0.0457 | `[[56679,8112],[1819,1744]]` |
| Public benchmark tasks | No serving artifact | Not available | Not available |

**[VERIFIED]** `src/inference/predict.py` loads schema and pipeline from saved artifacts, validates required features, returns class probabilities, and uses `train_config.json`'s selected threshold for BRFSS. A synthetic valid 15-feature input loaded each saved BRFSS `CalibratedClassifierCV` artifact and returned the configured thresholds 0.23354, 0.19665, and 0.11527 without validation warnings.

**Threshold reporting caveat:** BRFSS `metrics.json` top-level F1/confusion values are at probability 0.5, while inference uses the separate `decision_thresholds.selected.threshold`. For example, kidney `metrics.json` test F1 is 0 at 0.5, but test F1 is 0.2599 at the serving threshold 0.11527. This is not a disagreement in artifact selection; it is two operating points. Report labels must make this distinction explicit.

**[NOT VERIFIED]** Joblib artifact portability across the pinned `requirements.txt` versions has not been tested. Legacy model `train_config.json` does not contain `input_sha256` or split fingerprints, so identical metrics are not sufficient to prove the serving binary was fitted to the same exact input bytes as the present comparison run.

## 10. BRFSS-Specific Assessment

### Target and predictor interpretation

**[VERIFIED]** The tasks classify respondents' self-reported history/diagnosis. They do not predict future onset and are not diagnoses from clinical examination. The feature set includes demographics, self-reported health/behaviors, and access/utilization variables. `PERSDOC3`, `MEDCOST1`, and `CHECKUP1` can encode access to care, ability to obtain care, and time since health contact; their association can reflect diagnosis awareness/utilization as well as health. They should not be presented as biological risk factors or causal effects.

### 12-feature vs 15-feature comparisons

The generic comparison uses 12 core predictors and six families; XGBoost wins validation PR-AUC for each task (0.4064, 0.3165, 0.1651). The dedicated workflow compares logistic regression, 12-feature HGB, 15-feature access HGB, and weighted HGB. Its 15-feature access HGB leads validation PR-AUC and is the saved serving candidate. Uncalibrated access-HGB test PR-AUC is 0.4049, 0.3322, and 0.1785, compared with base HGB 0.3926, 0.3214, and 0.1718. This is a feature-group ablation, not proof that access variables provide disease biology or causal value.

The separate `_LLCPWT`-weighted HGB candidate is not the selected serving model. Its reported weighted metrics are:

| Task | Weighted validation / test PR-AUC | Weighted test ROC-AUC | Weighted test F1 at 0.5 / validation threshold | Weighted test precision / recall at selected threshold | Weighted test Brier |
|---|---:|---:|---:|---:|---:|
| Diabetes | 0.4199 / 0.4242 | 0.8419 | 0.2393 / 0.4703 | 0.3785 / 0.6208 | 0.0892 |
| Heart | 0.2968 / 0.3052 | 0.8523 | 0.0430 / 0.3633 | 0.2799 / 0.5175 | 0.0536 |
| Kidney | 0.1601 / 0.1685 | 0.8150 | 0.0000 / 0.2581 | 0.1837 / 0.4336 | 0.0366 |

These are respondent-weighted candidate metrics, not directly comparable to the primary unweighted metrics as if the model improved: both the fitting/evaluation weighting and the target estimand differ. The report correctly treats this model as a sensitivity analysis.

### Calibration, thresholds, and operating metrics for current serving models

Calibration uses sigmoid calibration with 3 training-only CV folds; the candidate is promoted when validation Brier improves. The threshold is chosen on validation to maximize F1 (highest threshold on ties).

| Task | 2024 serving threshold | Test PR-AUC / ROC-AUC | Test Brier | Test F1 / precision / recall at serving threshold | Test F1 at 0.5 |
|---|---:|---:|---:|---:|---:|
| Diabetes | 0.23354 | 0.4049 / 0.8127 | 0.1051 | 0.4593 / 0.3604 / 0.6331 | 0.1849 |
| Heart | 0.19665 | 0.3322 / 0.8334 | 0.0719 | 0.3958 / 0.3064 / 0.5587 | 0.0501 |
| Kidney | 0.11527 | 0.1785 / 0.8015 | 0.0457 | 0.2599 / 0.1769 / 0.4895 | 0.0000 |

Test Brier scores fall from uncalibrated access-HGB 0.1849/0.1748/0.1875 to calibrated 0.1051/0.0719/0.0457. The calibration improvement is measured on the reported split; it does not by itself establish calibration transport to another year or population.

### BRFSS 2023 historical evaluation

**[VERIFIED]** The saved model and validation-selected 2024 thresholds are applied to 2023 with no retuning. Eligible 2023 counts are 418,492 diabetes, 428,738 heart, and 431,431 kidney. Unweighted PR-AUC/ROC-AUC and F1 at frozen threshold are:

| Task | 2023 unweighted PR-AUC / ROC-AUC | Frozen-threshold F1 / precision / recall |
|---|---:|---:|
| Diabetes | 0.4068 / 0.8180 | 0.4576 / 0.3566 / 0.6384 |
| Heart | 0.3040 / 0.8321 | 0.3747 / 0.2827 / 0.5553 |
| Kidney | 0.1672 / 0.8005 | 0.2450 / 0.1646 / 0.4789 |

This is historical cross-year transportability evidence, not prospective validation. BRFSS is repeated cross-sectional data; the evaluated files do not establish person-level independence across years.

### Weighting, uncertainty, and subgroups

- The 2024 dedicated report includes respondent-weighted HGB sensitivity results. The 2023 report also reports weighted metrics: weighted PR-AUC 0.4170/0.2882/0.1518 and ROC-AUC 0.8404/0.8492/0.8078 for diabetes/heart/kidney. Weighted and unweighted metrics estimate different respondent summaries and should not be interpreted as a simple model improvement.
- The code and reports explicitly state that `_LLCPWT`-weighted estimates do not account for full BRFSS strata/PSU complex-design variance. They are not design-based inference.
- The 2024 selected-model report includes 200-replicate, 95% stratified respondent bootstrap intervals. Test PR-AUC intervals are diabetes [0.3972, 0.4141], heart [0.3244, 0.3449], kidney [0.1705, 0.1874]; F1 intervals are [0.4540, 0.4661], [0.3893, 0.4037], and [0.2510, 0.2666], respectively. These intervals condition on the trained model/selected threshold and are not full-design or training-procedure uncertainty intervals.
- Sex and age-band subgroup summaries exist. For example, diabetes ages 18-44 have 3.80% observed positive prevalence and test F1/recall 0.2132/0.1693, versus overall 0.4593/0.6331 at the selected threshold. These summaries are descriptive and do not establish fairness; some strata have low positive prevalence, and no design-based subgroup uncertainty or comprehensive intersectional analysis is present.

## 11. Generalization and Robustness

| Evidence type | Current evidence | Limit |
|---|---|---|
| Held-out random test set | One seeded, approximately 70/15/15 split for most tasks | Same source/distribution; only one split and no repeated-seed stability for most tasks. Small sets have large finite-sample uncertainty. |
| Parkinson group-disjoint holdout | Verified 22/5/5 subject groups across train/validation/test, no group overlap | Five people in test; observed 32 IDs conflicts with UCI's 31-person description. |
| BRFSS historical year | Frozen 2024 models/thresholds scored on 2023, with unweighted/weighted metrics and calibration summaries | Not prospective, person-level overlap is not tested, covariate/target harmonization assumptions remain, weighted results are not design-based. |
| Bootstrap intervals | 200 stratified respondent bootstrap replicates for BRFSS held-out metrics | Does not capture model-selection/training variance or survey design. Not present for other task groups. |
| Subgroups | BRFSS sex and age summaries | Descriptive; not a fairness certification or population inference. |
| Calibration stability | BRFSS Brier/calibration-bin reporting; sigmoid calibration on training CV | Cross-year calibration is summarized, but no explicit recalibration protocol or robust subgroup calibration criterion. No calibration for legacy/public models. |

**Conclusion [INFERRED]:** Results support within-file benchmark comparisons and a useful BRFSS cross-year check. They do not establish external validity beyond the represented datasets/populations, future onset prediction, clinical utility, or robustness across collection sites.

## 12. Explainability Status

**[VERIFIED]** No dedicated explainability module or completed feature-importance/SHAP report was found in the audited source and reports. The source search found no implemented SHAP, permutation importance, model coefficient report, or partial-dependence analysis. Logistic model coefficients exist inside fitted estimators but are not analyzed/reported. The static interview-prep page mentions SHAP only as a hypothetical omission, not an implemented analysis.

Recommended task-appropriate order:

1. Start with standardized Logistic Regression coefficients and uncertainty for tasks where coefficient interpretation is meaningful; avoid causal language.
2. Use held-out permutation importance for selected nonlinear models, with repeated permutations and correlated-feature caveats.
3. For BRFSS, report the 12-vs-15 feature ablation and access-feature importance separately; access variables are possible healthcare-contact/diagnosis-awareness signals.
4. Consider SHAP only for a justified selected tree model after the main validation protocol is fixed; report compute cost and stability rather than treating a single explanation as causal.
5. Avoid expensive explainability across every candidate before deciding which tasks/claims are research priorities.

## 13. Code Quality and Maintainability

### Positive design signals

- Shared configuration and utility functions rather than ten independent trainers.
- Dataset preparation code separates source interpretation from model training.
- Explicit schema and target maps, validation errors for missing columns/source schema changes, and model artifact separation.
- Metrics and manifests are machine-readable, and selection rule is visible in the report outputs.
- Inference has explicit input validation and model-specific warnings; tests exercise single and batch legacy inference.

### Findings and opportunities

- **[VERIFIED]** `requirements.txt` pins pandas 2.2.2, NumPy 1.26.4, scikit-learn 1.5.2, matplotlib 3.9.2, seaborn 0.13.2, XGBoost 2.1.1, and pyarrow 25.0.1. The active `.venv` is Python 3.14.3 with pandas 3.0.3, NumPy 2.4.6, scikit-learn 1.9.0, matplotlib 3.10.9, XGBoost 3.2.0, and pyarrow 25.0.1. Saved comparison JSON records scikit-learn 1.9.0/XGBoost 3.2.0. The suite passes in the active environment, but that does not verify a clean install from the pinned requirements or artifact portability to those older pins.
- **[VERIFIED]** Legacy serving `train_config.json` contains settings/class distribution/leakage findings but no input SHA or split fingerprints. The legacy comparison report's current input SHA values do match the current prepared files; its `reference_train_config_input_sha256` is null. The existing README says legacy input hashes "differ" from saved configs, which is not established by the current configs: the reference hashes are absent. The older comparison JSON marks the comparison `false`; this is not proof of a different hash when no reference hash is stored.
- **[VERIFIED]** BRFSS train configs do store input SHA, split fingerprints, selected feature list, calibration, threshold, and selection metadata. Current prepared input hashes match the saved comparison reports. Public comparison reports also match current prepared inputs and store split fingerprints, but no public training config accompanies the candidate artifacts.
- **[VERIFIED]** The BRFSS 2023 validator records a source hash but does not enforce a known expected digest; the current file happens to match the saved report hash.
- **[VERIFIED]** No root pytest/Ruff/coverage project configuration was found. A standalone `.venv\Scripts\ruff.exe check src tests --statistics --output-format concise` reported 28 findings: 12 RUF046 unnecessary casts, 12 I001 import-order findings, 2 BLE001 broad exception catches, 1 UP017 timezone constant, and 1 RUF059 unused unpacked variable. No autofixes were applied. The comparison runner's candidate-level exceptions are caught to mark candidate failure and preserve the rest of the comparison; they are not silent success fallbacks.
- **[VERIFIED]** Tests do not include a dedicated `test_public_disease_benchmarks.py`; public preparation logic therefore has weaker direct test coverage than BRFSS preparation, training, model comparison, and legacy inference.
- **[INFERRED]** The existing code does not warrant a large architectural refactor. The highest-value maintainability work is provenance/version metadata, small focused tests for dataset-specific edge cases, and clarifying which reports are candidate, serving, and weighted estimates.

## 14. Repository Size and Artifact Management

Measurements are current checkout file sizes, including ignored files; decimal bytes are reported.

| Category | Bytes | Approximate size | Status |
|---|---:|---:|---|
| All working-directory files | About 1.306 GB | About 1.216 GiB | Includes `.git`, ignored `.venv`, and the assessment report |
| Tracked checkout files | 364,182,315 | 364 MB | 189 tracked files |
| Untracked non-ignored files | About 73 KB | 3 files | Two pre-existing files (`src/file_utils.py`, `tests/test_file_utils.py`) plus this report |
| Ignored files | About 771 MB | 24,800+ files | Overwhelmingly `.venv` |
| `.git` metadata | About 171 MB | About 163 MiB | Git metadata directory size |
| `models/` | 203,686,939 | 204 MB | 95 files |
| `data/` | 158,772,536 | 159 MB | 30 files |
| `reports/` | 922,695 | 0.92 MB | Includes JSON and figures |
| `docs/` | About 169 KB | 0.17 MB | Includes this report (about 73 KB) |
| `notebooks/` | 68,178 | 0.07 MB | Two notebooks |

Largest tracked/research files include:

- `models/comparison_candidates/brfss_diabetes/random_forest.joblib`: 70,847,787 bytes.
- `models/comparison_candidates/brfss_heart/random_forest.joblib`: 64,798,187 bytes.
- `models/comparison_candidates/brfss_kidney/random_forest.joblib`: 55,307,947 bytes.
- `data/external/brfss_2023.parquet`: 34,947,375 bytes.
- `data/external/brfss_2024.parquet`: 33,331,604 bytes.
- `data/processed/brfss_kidney.csv`: 28,483,013 bytes; heart 28,285,535; diabetes 27,622,290.

`models/comparison_candidates/` is 196,342,840 bytes; `models/public_benchmark_candidates/` is 3,341,525 bytes; the BRFSS serving model folders total about 4.0 MB. The large random forests are comparison artifacts, not disposable caches. There is no safe, no-loss deletion recommendation from this audit. The ignored virtual environment could be recreated in principle, but the requirements mismatch should be resolved and reproduced first. Git object/history cleanup is high risk and is not recommended as routine artifact cleanup.

## 15. Automated Testing Assessment

- **[VERIFIED]** Five test files: `tests/test_brfss_2024.py`, `tests/test_file_utils.py`, `tests/test_inference_pipeline.py`, `tests/test_logistic_training.py`, and `tests/test_model_comparison.py`.
- Test coverage includes BRFSS preparation/target handling, SHA helper, legacy single/batch input inference, input validation, logistic training/splitting/target-proxy guard, candidate pipeline construction, model/threshold selection, and report formatting.
- **[VERIFIED]** Command executed: `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q`, with `PYTHONDONTWRITEBYTECODE=1`. Output: `32 passed in 19.00s`; exit code 0; command wall time 21.38 seconds. No warnings were printed by this invocation. Pytest cache and bytecode generation were disabled.
- **[VERIFIED]** No model retraining, data preparation, notebook execution, dependency install, artifact regeneration, or external download was performed.
- Gaps: no public-dataset preparation test module; no test proving saved joblib artifacts load under the requirements-pinned versions; no end-to-end threshold/schema test for all public tasks because they have no serving artifacts; and no broad reproducibility/seed-stability suite.
- Ruff was run as a non-mutating optional check, not as a configured CI gate; the exact summary is in Section 13.

## 16. Research Completeness Matrix

| Area | State | Evidence |
|---|---|---|
| Dataset suitability | Partially complete | Ten tasks and explicit labels/provenance for BRFSS/UCI/NHANES; legacy provenance and diabetes zero semantics remain unresolved; specialized tasks have narrow populations. |
| Experimental design | Partially complete | Validation/test separation and a group-disjoint Parkinson split exist; mostly one seeded split, no shared estimand, and small test groups remain. |
| Preprocessing consistency | Substantially complete | Train-fitted pipelines, BRFSS recoding, target cleanup, and explicit exclusions exist; notebook order and legacy pre-encoded inputs need careful reproducibility handling. |
| Model comparison fairness | Substantially complete | Same split and preprocessing framework per comparison; model families and metrics are reported. Some fixed configurations are not equally tuned, and 12-feature vs 15-feature BRFSS runs are distinct protocols. |
| Hyperparameter tuning | Partially complete | Logistic C uses training-only CV; most other families use fixed settings without broad search or nested repeated evaluation. |
| Evaluation methodology | Partially complete | PR-AUC/ROC-AUC, F1, precision/recall, confusion matrices, and appropriate multiclass macro metrics exist; threshold reporting must distinguish 0.5 from selected threshold. |
| Statistical uncertainty | Partially complete | BRFSS respondent-bootstrap intervals exist; no repeated model-selection/training uncertainty, and no design-based BRFSS interval. |
| Generalization evidence | Partially complete | BRFSS 2023 frozen-year check and Parkinson group holdout exist; neither establishes prospective or broad clinical generalization. |
| Explainability | Not implemented | No completed coefficient, permutation, SHAP, or partial-dependence analysis. |
| Reproducibility | Partially complete | Deterministic settings, BRFSS hashes/split fingerprints, source manifest, and machine-readable reports exist; legacy training configs, public candidate configs, and dependency pins are incomplete/misaligned. |
| Research documentation | Partially complete | Strong dataset-specific caveats and workflow docs exist; project problem statement is narrower than current/user-confirmed research scope, and README's legacy hash wording overstates what is verified. |
| Strength of supported conclusions | Partially complete | Results support within-dataset exploratory rankings and BRFSS historical transportability; they do not support clinical utility, future-onset, causal, or broad external-validity claims. |

## 17. Confirmed Issues

These are observed repository facts or reporting inconsistencies, not all confirmed model defects.

1. **Legacy diabetes sentinel ambiguity:** the CSV has no nulls but many zero values in physiologic measurements; the fitted pipeline treats zero as a value. Exact source semantics are not recorded locally.
2. **Legacy kidney score is unusually perfect:** the saved candidate comparison reports perfect validation/test PR-AUC and test confusion matrix on 30 examples. The known direct inverse proxy is removed, and this audit found no remaining univariate integer-like proxy warning or duplicate valid rows. The performance remains uncorroborated externally.
3. **BRFSS target is not future onset:** the labels are self-reported prior diagnoses; access variables are included in the 15-feature serving schema.
4. **NHANES anemia is same-visit threshold classification:** the target is derived from hemoglobin, and related CBC measures remain predictors; the near-perfect score should not be presented as prospective prediction.
5. **Legacy provenance metadata is incomplete:** raw CSV version/license/checksum is not recorded; serving configs do not store input/split hashes.
6. **README hash wording is not supported by saved configs:** README says legacy input hashes differ, while legacy configs have no `input_sha256` to compare. Current comparison report hashes match current prepared files; an absent training hash means the original-artifact match is unverified, not proven different.
7. **Environment and saved comparison versions diverge from dependency pins:** active/tested environment and reports use newer pandas/NumPy/scikit-learn/XGBoost than `requirements.txt`.
8. **Notebook is not clean-kernel Run-All ordered:** scaling cell precedes object creation; `SPEC.md` instructs manual ordering and correctly says full-data scaling is exploratory only.
9. **ILPD exact repeated rows cross partitions:** 3 repeated feature groups cross train/validation/test in row-wise splitting.
10. **BRFSS 2023 digest is reported but not enforced in code.**
11. **UCI Parkinson participant-count discrepancy:** 32 parsed `subject_id` groups versus 31 in UCI documentation; current split is still group-disjoint.
12. **No dedicated public dataset preparation test file** was found; the reported tests are not a full data-pipeline validation.

No evidence was found that the model comparison selects on the test score. The documented direct CKD proxy is removed before model fitting. No P0 issue is confirmed from the inspected artifacts.

## 18. Potential Risks Requiring Investigation

| ID / priority / certainty | Evidence and impact | Likelihood of misleading conclusion | Recommended action | Complexity, dependencies, verification |
|---|---|---|---|---|
| R1 / P1 / suspected data-semantic issue | Diabetes has 5/35/227/374/11 zeros in Glucose/BloodPressure/SkinThickness/Insulin/BMI and no null cells. Median imputation will not alter zeros. If those encode unavailable measurements, feature distributions and model rankings are affected. | High if zeros are silently treated as valid measurements; source semantics not established. | Obtain the exact source codebook/version; document field-specific valid ranges and sentinel handling before modeling. | S (1-3 days); depends on source identification. Verify raw/prepared counts after documented recode and compare prespecified sensitivity analyses without test-driven decisions. |
| R2 / P1 / suspected model-validity risk | CKD has a 200-row valid cohort, four candidate families with perfect validation/test metrics, and only 30 test examples. Exact inverse `affected` is excluded and guard has no remaining warning; no root cause is confirmed. | Medium-high for overclaiming; not evidence by itself of code leakage. | Trace all source fields and label construction, inspect feature semantics/distributions and saved split membership, then validate on a genuinely independent CKD dataset or clearly scope results as exploratory. | M (3-5 days plus independent data availability); depends on CKD source/provenance. Verify no target-derived field remains and report independent/repeated-split uncertainty. |
| R3 / P1 / confirmed target limitation | BRFSS classifies reported prior diagnoses, while access/checkup variables can represent care contact and diagnosis awareness. | High if described as future disease prediction or biological risk. | Predeclare the estimand; use status/diagnosis wording, report 12-vs-15 ablation separately, and avoid causal interpretation. If future risk is required, use longitudinal outcomes and predictors measured before onset. | M-L; requires research-owner decision and possibly new cohort. Verify target/features are temporally aligned and public claims match the label. |
| R4 / P1 / confirmed label-proximity limitation | NHANES anemia is derived from same-visit hemoglobin; multiple CBC predictors are correlated with that threshold and LR test PR-AUC is 0.9979. | High if interpreted as future anemia risk or independent diagnostic performance. | Keep this as current-status reconstruction or define a distinct outcome/predictor time design that excludes target-defining and near-defining measurements. | M; depends on research question. Verify label code, feature exclusions, and independent/temporally separated evaluation. |
| R5 / P1 / confirmed provenance gap | Legacy serving configs have no source/input/split hashes; public candidates lack per-task training configs; requirements pins differ from the versions recorded in comparison reports. Joblib compatibility under pinned versions was not tested. | Medium for inability to reproduce/verify which exact bytes and environment produced artifacts. | Add a versioned manifest for input SHA, split fingerprints, Python/library versions, training command/config, and artifact hashes; test fresh installation and load. Correct README wording to distinguish missing vs mismatched hashes. | M (3-5 days); depends on agreeing supported runtime and artifact retention. Verify independent rebuild manifests match expected and saved pipelines load under the declared environment. |
| R6 / P2 / confirmed split contamination possibility | ILPD has 13 duplicate row/profile pairs and 3 duplicate groups span partitions; row-wise split can let exact repeated profiles inform test performance. | Medium on a small 583-row dataset. | Deduplicate with a documented source rule or evaluate grouped duplicate profiles; preserve a row-wise result only as a labeled comparison. | S-M; depends on defining duplicate handling. Verify no exact feature profile crosses partitions and report before/after cohort counts. |
| R7 / P2 / confirmed notebook workflow weakness | The scaling cell appears before `splits`/`cleaned_splits` creation, while stored output is present; a clean Run-All will not reproduce that state. | Medium for notebook reproducibility, low for final pipeline because final training uses separate pipelines. | Reorder cells or provide an explicit execution path, preserving the existing exploratory-only full-data scaling warning. | S; depends on keeping `SPEC.md` synchronized. Verify clean-kernel execution and expected objects/shapes without using the output for final training. |
| R8 / P2 / confirmed survey-inference limit | BRFSS retains/respondent-weights `_LLCPWT` but not strata/PSU in modeling evaluation; 200-replicate respondent bootstrap is not design based. | High if weighted sensitivity is described as population inference. | Decide whether study needs design-based inference; if yes, retain design variables and apply validated survey variance methods. | M-L; requires release-specific design documentation and statistical review. Verify against CDC analytic guidance and reproduce estimates with design-based uncertainty. |
| R9 / P2 / confirmed target/schema ambiguity | Heart is evaluated as five classes 0-4; the smallest class has 28 total and four test samples. The generic report's validation winner differs from current serving logistic model. | Medium-high for broad "heart disease prediction" claims. | Confirm whether ordinal/severity multiclass or binary disease presence is the intended research endpoint; predeclare it and redo all splits/metrics if changed. | M; requires research-owner agreement. Verify class mapping and show per-class support/metrics. |
| R10 / P2 / confirmed external-source enforcement gap | Current 2023 source matches the stored report hash, but the validator computes and reports a digest without enforcing a pinned expected digest. | Low currently; medium if source is replaced. | Pin expected source hash/revision and fail closed on mismatch. | S; no data design dependency. Verify changed-file hash is rejected and current file passes. |
| R11 / P2 / confirmed group discrepancy | Parkinson has 32 parsed subject groups while the source documentation says 31; group-disjoint split itself is verified. | Medium for participant-level reporting, lower for current no-overlap property. | Reconcile source recording-name parsing with the exact source release documentation. | S; depends on UCI archive documentation. Verify subject list/count and retain split-disjoint assertion. |
| R12 / P2 / confirmed uncertainty gap | Most comparisons use one split and report no repeat-seed uncertainty; public test sets are small. BRFSS intervals condition on one fitted model and selected threshold. | High for stability claims, medium for rank changes. | Add repeated stratified/group-aware seeds or nested/repeated CV for development; keep final test untouched and predeclare the final evaluation. | M-L; depends on compute budget and protocol agreement. Verify intervals include full split/training variability and selection does not use final test. |

## 19. Prioritized Recommendations

1. **Resolve outcome and source semantics before interpreting scores.** Start with diabetes zero values, legacy CSV source/license, kidney target/proxy lineage, five-class heart definition, and the intended BRFSS estimand. These can change what the numbers mean.
2. **Investigate CKD perfect results without promoting any model.** Preserve the current result, audit feature/label provenance and split rows, and seek an independent dataset. Keep conclusions explicitly exploratory if no independent source is available.
3. **Freeze reproducibility metadata.** Record source/prepared hashes, split IDs/fingerprints, Python and package versions, training command, selection rule, calibration/threshold, and model artifact hash for each task. Correct the README's unsupported "different legacy hashes" wording.
4. **Strengthen generalization and uncertainty.** Use repeated/group-aware resampling during development, protect a final test set, report per-class support and confidence intervals, and distinguish BRFSS respondent weighting from complex survey inference.
5. **Bound interpretation and evaluate access features explicitly.** Preserve the BRFSS 12-vs-15 ablation, quantify the access-feature contribution, and describe diagnosis-awareness/utilization implications. Treat NHANES anemia as same-visit classification.
6. **Add explainability after the protocol is fixed.** Begin with interpretable logistic coefficients and held-out permutation importance for selected tasks; evaluate feature stability and correlated groups. Add SHAP only where it meaningfully answers a predeclared research question.

## 20. Proposed Development Roadmap

### Phase 1: Critical correctness and research validity

**Objective:** establish that datasets and labels mean what the study claims.

- **Approach:** create/complete a source and target manifest for every input; verify diabetes sentinel zero meanings; reconcile legacy source provenance/license; audit CKD label/feature construction and perfect result; decide heart five-class vs another target without selecting on test results.
- **Relevant files:** `docs/project/PROBLEM_STATEMENT.md`, `docs/datasets/DATASET_ASSESSMENT.md`, `src/features/public_disease_benchmarks.py`, `src/features/brfss_2024.py`, `src/training/config.py`, `src/training/logistic_baseline.py`, `data/raw/`.
- **Dependencies:** exact source/codebooks and research-owner decisions about target definitions.
- **Expected benefit:** prevents wrong estimands, sentinel handling, or target-derived predictors from being mistaken for useful prediction.
- **Risks:** recoding may change cohort counts and invalidate old metrics; retain old artifacts and label new analyses distinctly.
- **Acceptance/verification:** source URL/release/hash/license/target definition documented; before/after row and class counts audited; CKD all-feature lineage reviewed; no direct/semantic target-derived features remain in the declared prediction-time schema; no test-based feature/threshold choice.
- **Estimated complexity:** M; 3-5 days plus source access/research review.

### Phase 2: Evaluation and methodological improvements

**Objective:** produce fair and appropriately uncertain comparisons.

- **Approach:** predeclare metric and selection policy per task; report class prevalence/baseline and per-class metrics; add repeated stratified splits for independent rows and group-aware repeats for Parkinson; use nested/repeated CV where tuning is expanded; retain an untouched final test; evaluate a design-based BRFSS route only if population inference is required.
- **Relevant files:** `src/training/compare_models.py`, `src/training/compare_brfss_models.py`, `src/training/validate_brfss_external.py`, `reports/`, tests.
- **Dependencies:** Phase 1 target definitions; explicit research protocol and compute budget.
- **Expected benefit:** stability estimates and fair selection, with no ranking based on a single fortunate split.
- **Risks:** larger computational cost; repeated CV is not external validation; changing label or duplicate policy makes prior results non-comparable.
- **Acceptance/verification:** predeclared split/selection policy; per-task support and prevalence baselines; repeated-run/appropriate uncertainty; tests prove test metrics do not affect selection; BRFSS inference statements correctly distinguish respondent weighting from survey-design inference.
- **Estimated complexity:** M-L; 1-2 weeks depending on survey-design needs.

### Phase 3: Explainability and robustness

**Objective:** understand task-specific signal and whether conclusions survive feature-group changes.

- **Approach:** report scaled logistic coefficients with uncertainty where appropriate; held-out permutation importance for selected models; BRFSS access-feature ablation; subgroup calibration/performance and missingness/threshold sensitivity; avoid causal language.
- **Relevant files:** `src/training/compare_brfss_models.py`, new focused reporting/tests only after protocol approval, `docs/reports/`.
- **Dependencies:** frozen Phase 2 model/split design and intended interpretation.
- **Expected benefit:** identifies whether results rely on proxies/access signals and whether feature contributions are stable.
- **Risks:** correlated predictors destabilize importance; subgroup analysis can be underpowered; explanation is not causation.
- **Acceptance/verification:** explanations use held-out or cross-validated data, report stability and subgroup support, separate access variables from clinical/behavioral signals, and document compute/method settings.
- **Estimated complexity:** M; 4-7 days for selected tasks, more if SHAP is approved across models.

### Phase 4: Research consolidation and final reporting

**Objective:** make the study independently reproducible and claims auditable.

- **Approach:** align problem statement, README, SPEC, and reports with the confirmed objective; reconcile missing-vs-mismatched legacy hash wording; publish a single per-task results/provenance table with candidate-vs-serving status, calibrated thresholds, uncertainty, and limitations; pin the supported environment and validate artifact loading.
- **Relevant files:** `README.md`, `SPEC.md`, `docs/project/PROBLEM_STATEMENT.md`, `docs/reports/`, `requirements*.txt`, artifact manifests, tests.
- **Dependencies:** completed Phases 1-3 and final scope approval.
- **Expected benefit:** reproducible and defensible final research presentation without emphasizing unsupported clinical claims.
- **Risks:** new manifests may reveal irreproducible legacy artifacts; preserve historic outputs and clearly label regenerated results.
- **Acceptance/verification:** clean-environment installation/test succeeds; artifact/input hashes and source manifest reconcile; every table states dataset/target/split/selection; all claims trace to current JSON or explicit documented limitation.
- **Estimated complexity:** M; 1 week after analysis is frozen.

## 21. Recommended Immediate Next Steps

1. Ask the research owner to confirm whether the primary outcomes are disease status/diagnosis or future disease onset, and whether the heart task is 5-class severity or binary disease.
2. Verify legacy source provenance and the meaning of diabetes zero measurements; do not recode based on assumption.
3. Open a focused CKD evidence review: source target mapping, all remaining features, split row membership, and independent validation. Do not promote the current candidate.
4. Reconcile BRFSS access-feature interpretation and decide whether design-based survey inference is required for the study's claims.
5. Establish the supported Python/library versions and a per-task manifest before regenerating or comparing saved artifacts.

No frontend/API/deployment work is recommended for the current confirmed academic objective.

## 22. Verification Performed

- Read repository instructions and compared README, SPEC, HISTORY, problem statement, dataset assessment, public benchmark docs, BRFSS/model/inference reports, requirements, source modules, notebooks, artifacts, and tests.
- Inspected current prepared data and raw legacy files; measured row/feature counts, target counts, missingness, exact duplicates, duplicate-profile overlap, and Parkinson group membership.
- Recomputed source/input SHA-256 values for the current BRFSS 2023/2024 files and compared prepared-file digests with saved model-comparison report metadata.
- Parsed saved model comparison, BRFSS, external-year, serving metrics, schemas, and train configurations. No model was trained or promoted.
- Ran `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q` with bytecode/cache disabled: **32 passed in 19.00s**, exit 0; command wall time 21.38 seconds.
- Ran a synthetic-schema inference smoke check on all three current BRFSS serving artifacts; each loaded as `CalibratedClassifierCV` and returned probabilities, expected selected threshold, and no validation warnings.
- Ran `.\.venv\Scripts\ruff.exe check src tests --statistics --output-format concise`: **28 findings**, exit 1; no fixes applied. It is not a configured project gate because no root Ruff/pytest configuration was found.
- Measured current working-directory, Git, tracked, untracked, ignored, model, data, report, and major-file sizes. No cleanup was performed.
- Did not execute notebooks because they can write processed artifacts; did not run training/comparison commands that write models/reports; did not install dependencies or download source files.

## 23. Limitations of This Assessment

- The assessment uses the current working tree, which was already dirty. It is not a clean commit, authorship, or full Git-history audit.
- Reported model metrics are parsed from saved JSON and artifact metadata; models were not retrained. Current input hashes were checked, but legacy serving train configs lack the hash needed to prove exact training-input provenance.
- The dataset provenance conclusions reflect repository manifests/docs and present files; no external source re-download or licensing/legal review was performed.
- The Ruff command used the available environment binary without a repository-defined lint configuration. Its findings are descriptive, not a CI acceptance policy.
- This review does not certify clinical safety, representativeness, causal validity, regulatory compliance, or deployment readiness.

## 24. Appendix: Evidence and File References

### Research framing and workflow

- `AGENTS.md`
- `README.md`
- `SPEC.md`
- `HISTORY.md`
- `docs/project/PROBLEM_STATEMENT.md`
- `docs/datasets/DATASET_ASSESSMENT.md`
- `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`

### Data and preparation

- `data/raw/diabetes.csv`
- `data/raw/heart_disease_uci.csv`
- `data/raw/ckd-dataset-v2.csv`
- `data/external/brfss_2024.parquet`
- `data/external/brfss_2023.parquet`
- `data/external/uci_ilpd_225.zip`
- `data/external/uci_parkinsons_174.zip`
- `data/external/uci_wdbc_17.zip`
- `data/external/nhanes_2021_2023_DEMO_L.xpt`
- `data/external/nhanes_2021_2023_CBC_L.xpt`
- `data/processed/`
- `notebooks/01_eda/dataset_preprocessing.ipynb`
- `src/features/brfss_2024.py`
- `src/features/public_disease_benchmarks.py`
- `reports/brfss-2024-eda.json`
- `reports/public-disease-dataset-preparation.json`

### Training, inference, artifacts, and saved results

- `src/training/config.py`
- `src/training/logistic_baseline.py`
- `src/training/compare_models.py`
- `src/training/compare_brfss_models.py`
- `src/training/validate_brfss_external.py`
- `src/inference/predict.py`
- `models/diabetes/`, `models/heart/`, `models/kidney/`
- `models/brfss_diabetes/`, `models/brfss_heart/`, `models/brfss_kidney/`
- `models/comparison_candidates/`
- `models/public_benchmark_candidates/`
- `reports/model-comparison.json`
- `reports/public-disease-model-comparison.json`
- `reports/brfss-model-comparison.json`
- `reports/brfss-2023-external-validation.json`
- `reports/training-metrics-summary.json`

### Tests and dependency manifests

- `tests/test_brfss_2024.py`
- `tests/test_file_utils.py`
- `tests/test_inference_pipeline.py`
- `tests/test_logistic_training.py`
- `tests/test_model_comparison.py`
- `requirements.txt`
- `requirements-dev.txt`
- `requirements-all.txt`
