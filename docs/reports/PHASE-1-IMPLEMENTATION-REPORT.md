# Phase 1 Implementation Report

Date: 2026-12-30

Research objective: Comparative Evaluation of Machine Learning Algorithms for
Multi-Disease Classification Using Heterogeneous Healthcare Datasets.

Evidence labels: **[VERIFIED]** inspected or executed in this phase;
**[DOCUMENTED]** stated in an existing report or authoritative source;
**[INFERRED]** interpretation rather than proof; **[UNRESOLVED]** not established.
Historical metrics are not new evaluations.

## 1. Executive Summary

**[VERIFIED]** The baseline was clean at commit `5ce9535`; the baseline suite
passed 32 tests. After the changes below, 43 tests passed. A check of all 140
accessible protected data, model, report and notebook files found no hash
changes or added files in those directories.

**[UNRESOLVED]** The environment's storage policy blocked direct reads of the
three legacy raw CSVs. Their raw contents, hashes, exact source identities,
and zero semantics could not be independently verified. No workaround was
attempted. The protected-hash check explicitly excluded those three files;
Git status showed no raw-file changes. Exact source and licensing claims
remain open.

The only behavior correction is an explicit NHANES input-schema error for a
missing pregnancy field. Future training/comparison metadata is more complete;
existing model artifacts, configurations, datasets and research reports are
not regenerated. No model was promoted or saved production artifact retrained.

## 2. Original Audit Findings

The prior assessment in `docs/reports/CURRENT-PROJECT-STATE-REPORT.md`
identified ambiguous legacy diabetes zero values, an unusually perfect CKD
result, uncertain legacy lineage, public-dataset grouping and duplicate
risks, missing legacy artifact fingerprints, version drift, and a README
statement that conflated missing and mismatched hashes.

**[VERIFIED]** Current legacy serving configs have no `input_sha256` or
`split_index_sha256`; the present comparison inputs match their recorded
comparison hashes. This does not establish historical serving-input identity.
The prior assessment's raw-file findings were not independently reproduced
under the current storage policy.

## 3. Tasks Completed

| Task | Status | Outcome |
|---|---|---|
| Baseline and artifact inventory | Partially completed | Tests, environment, accessible inputs and artifact hashes recorded; raw checksums blocked. |
| Legacy provenance | Partially completed | `docs/datasets/LEGACY-DATASET-PROVENANCE.md` records verified current observations and unresolved publisher, release and terms. |
| Diabetes zero investigation | Partially completed | Existing behavior inspected; exact source and sentinel semantics remain unresolved. No recoding. |
| Kidney investigation | Partially completed | Prepared data, schema, pipeline, reconstructed comparison split and saved metrics checked; original source/label construction remains inaccessible. |
| NHANES, liver, Parkinson's | Partially completed | Target/schema and grouping checked; duplicate-aware strategy documented; participant discrepancy unresolved. |
| Reproducibility metadata | Partially completed | Future logistic and generic comparison outputs gain selected runtime/model hashes; historical unknowns and full source/command capture remain open. |
| Environment compatibility | Partially completed | Current environment tested and public release metadata inspected; clean pinned environment and cross-version artifact portability not tested. |
| Targeted tests and documentation | Completed | Synthetic preparation/schema tests, inference/metadata checks and focused documentation updates added. |

## 4. Dataset Provenance Findings

See `docs/datasets/LEGACY-DATASET-PROVENANCE.md` for the individual paths,
current prepared-input and serving-model hashes, feature/target descriptions,
related authoritative sources, and unresolved fields. Raw source SHA-256,
publisher, exact version, download date, license and row counts were not
reverified because storage policy denied access.

**[DOCUMENTED]** The UCI [Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
and [Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
pages describe related benchmark families and state CC BY 4.0 for their own
releases. **[UNRESOLVED]** Neither page establishes the local files' exact
origin, transformations or rights. No licenses are assigned to those local
files by analogy.

**[VERIFIED]** All five accessible public source files match
`reports/public-disease-dataset-preparation.json`; the BRFSS 2024 Parquet
SHA-256 matches the constant in `src/features/brfss_2024.py`. The ten current
prepared files match their respective saved generic comparison report hashes.
These checks do not prove legacy serving-model lineage.

## 5. Diabetes Zero-Value Investigation

**[DOCUMENTED]** The previous assessment reported zeros in several
physiological feature columns. Its original raw-file observations could not
be repeated in this phase. **[VERIFIED]** The configured model uses
`SimpleImputer(strategy="median")` and does not convert zeros to missing;
the existing inference range checks permit zero for glucose, blood pressure,
BMI, and insulin. The serving schema and model remain unchanged.

**[INFERRED]** Zero BMI or zero glucose/blood pressure as a viable measured
adult state is physiologically implausible; this alone does not establish
whether a dataset entry means missing, measurement failure, or another
coding convention. Zero insulin or skinfold values also require an exact
measurement/codebook interpretation rather than blanket assumptions.
The distributional impact of any proposed recoding and exact local source
semantics are **[UNRESOLVED]**. Preserve current inputs until authorized
source evidence supports a separately versioned sensitivity experiment.

## 6. Kidney Disease Investigation

**[VERIFIED]** `src/training/logistic_baseline.py` removes the `class` target
and forced-drop `affected` feature before fitting. The serving schema maps
the target to 27 inputs; `src/inference/predict.py` labels 0 as CKD and 1 as
not-CKD. The notebook standardizes tokens then uses `LabelEncoder` on
categorical columns, without persisting its encoder mappings. Exact original
target-label construction is **[UNRESOLVED]** because source access is blocked.

Reconstructing the current *comparison* split from its prepared input and
settings produced disjoint 140/30/30 row indices and fingerprints matching
`reports/model-comparison.json`. There are no duplicate eligible prepared
feature profiles. This is not proof of the split used for the old serving
artifact, whose train config lacks split and input hashes.

**[VERIFIED]** The saved target-proxy guard has no warning for remaining
features; it only checks integer-like direct equality and binary inversions.
The prepared `stage`, `grf`, and `sc` encoded categories show target
association but are not exact direct/inverse matches. A descriptive,
all-200-row category-to-majority-label lookup gives 92% for encoded `hemo`
and 90.5% for encoded `pcv`. This is a label-informed, in-sample descriptive
upper bound, **not** a held-out model or a feature-selection criterion.
Because category encoding can change the scale, these values are not raw
clinical measurements. Feature origin, nonlinear/combined target proxies,
timing and clinical availability remain **[UNRESOLVED]**.

The comparison implementation fits model pipelines on `X_train`, selects
candidates and thresholds from validation, and evaluates test afterward.
The saved comparison reports perfect validation/test PR-AUC for four families
and a perfect 30-row test confusion matrix. **[INFERRED]** This warrants
source/feature lineage and independent-data investigation; it neither proves
leakage nor establishes generalization. No dataset or model behavior changed.

## 7. Additional Dataset Findings

### NHANES anemia

**[VERIFIED]** `src/features/public_disease_benchmarks.py` derives labels from
same-visit `LBXHGB` using sex-specific thresholds, removes hemoglobin from
the prepared feature set, and retains `_SURVEY_WEIGHT` only for analysis.
`src/training/logistic_baseline.py` excludes the weight and guards against
hemoglobin if present. CBC features including hematocrit, RBC count, MCV and
hemoglobin-related indices remain. These predict current measurement status,
not future onset. The [CDC CBC codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/CBC_L.htm)
describes the same examination's CBC and phlebotomy weight.

### Liver

**[VERIFIED]** On the current prepared input there are 13 repeated
predictor-profile rows and three profile groups crossing the reconstructed
408/87/88 comparison partitions; split fingerprints match the saved report.
**[INFERRED]** Repeated profiles can make same-source test performance
optimistic, without proving a specific magnitude of bias. A future versioned
experiment should group identical predictor profiles across all partitions and
CV folds, explicitly handle conflicting labels, and report cohort changes.
The historical split/results remain untouched.

### Parkinson's

**[VERIFIED]** All 195 archive recording names have a final numeric suffix;
removing that suffix produces 32 distinct prefixes. The reconstructed split
has 22/5/5 disjoint prefix groups and matches the saved report fingerprints.
**[DOCUMENTED]** [UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons)
describes 31 people and 195 recordings. **[UNRESOLVED]** The 32 prefixes may
not correspond one-to-one with the documented people; source-level identity
reconciliation requires further evidence. Grouping by available prefix is
preserved, not treated as proof of individual-level independence.

## 8. Reproducibility Improvements

**[VERIFIED]** New logistic training configs record the actual serialized
model SHA-256, Python, NumPy, pandas, scikit-learn and joblib versions, and
the training-only CV selection metric, in addition to existing input hash,
split fingerprints, settings and schema. New generic comparison reports
record candidate artifact SHA-256 values and the same runtime versions plus
XGBoost. These are future-run fields; no old config or report was overwritten.

The comparison Markdown generator now distinguishes a missing historical input
hash from a proven mismatch. README and SPEC now state that legacy historical
input/split equivalence is unverified. Historical reports are snapshots and
were not edited.

Existing BRFSS configs contain prepared-input/split hashes, feature schema,
threshold and calibration-related settings; the public source manifest and
comparison JSON contain source/input/split hashes and candidate settings.
Exact original execution commands, complete environments, legacy source
checksums and some historical model artifact hashes were not captured at
training time. The observations below do not retroactively fill those gaps.
For future experiments, explicitly record the invocation, source checksums,
data/target version, split design, artifact path and report path outside the
training config where they are not automatically captured.

### Current selected serving artifact fingerprints

**[VERIFIED]** These are hashes of current files, not proofs of historical input.

| Task | Current model SHA-256 |
|---|---|
| diabetes | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
| heart | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
| kidney | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |
| brfss_diabetes | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` |
| brfss_heart | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` |
| brfss_kidney | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` |

Legacy paths are `models/<task>/logistic_pipeline.joblib`; BRFSS paths are
`models/<task>/selected_pipeline.joblib`, as configured by each saved model.

### Current public benchmark candidate fingerprints

**[VERIFIED]** Paths are `models/public_benchmark_candidates/<task>/<model>.joblib`.
These candidate hashes are present-file observations, not proof of the
historical training environment or serving-model promotion.

| Task | Model | SHA-256 |
|---|---|---|
| nhanes_anemia | linear_svm | `02026e7ca64bb4ad77918df57eea60925f2913f614fa326cbf1250ce047e049c` |
| nhanes_anemia | logistic_regression | `7cb9c82b7c47772df05c7e0c5988e85ea29881d92b7433a5a8051d7add45f595` |
| nhanes_anemia | mlp | `588821e062c5d6dc68788403c9a8b330d0172307ebb7b021db510fac2f9482a5` |
| nhanes_anemia | random_forest | `7b6c914cf518a29def4de9b86767e7947b8ccc01baddfa15cb0ba660057571f6` |
| nhanes_anemia | xgboost | `df15ed230d45c49128cb43a1346aeb40415b1f0f82edb705bcd753a62cf8271d` |
| uci_breast | linear_svm | `52d1850e48175c5a25e1ff5a6b61625e479eb707f7d8d321ecc3256e9dc6ca45` |
| uci_breast | logistic_regression | `a75181d7d4e9ca7a8c5823bf00504badba79dc63e016612e2d1cd6addfd5ced1` |
| uci_breast | mlp | `ead40872724cb3d77f308bcf6d59c913052d3be8d988b72924ad3a8111293944` |
| uci_breast | random_forest | `35355496bc59268e962c3def39ef87378ab124088cc8bd37b1ece12ade016672` |
| uci_breast | xgboost | `93eed42cbe4b713c057f110806d4d4e55c83016c297124d85b6cebda9c9d0969` |
| uci_liver | linear_svm | `17c94f9ea0f8fb208fd25b787d9e91946be9b5394931527580fc7cbe9571c932` |
| uci_liver | logistic_regression | `1e571cd8fcfe2c06265d321ec4efdb908ac3fc7842edb5c36762402dfeab2a7f` |
| uci_liver | mlp | `329bf90e125d4ebfa26bf2ca1daa3257d2713ae34747bec6b3c9b0daf1624a72` |
| uci_liver | random_forest | `817588ba1893c34ef0173eb570dc94974eb4ab059867702e139c6d752cbc2129` |
| uci_liver | xgboost | `d850900c37d2530e87226a257d42fadfe89389e58b7b0828c8918b958988e788` |
| uci_parkinsons | linear_svm | `345d4c8218624a9869c28298407821c459624706bce2e3c8c6ea12591a340450` |
| uci_parkinsons | logistic_regression | `5f8cf3975dd704e735219948f92809fb24479194fff7649efc132e2ee61e77f1` |
| uci_parkinsons | mlp | `88fdca8d8a279600beea44f48006b80b7d47ba7283b34b4173ec495273393e5e` |
| uci_parkinsons | random_forest | `955be01afe51c6e662844772812b50a536ac176937ac3a4bab3997e077fdb2fa` |
| uci_parkinsons | xgboost | `da2260c2e966c95f1b5cf587d3e700086facd89610d19b28dbc955913fea70e6` |

## 9. Environment Compatibility Findings

**[VERIFIED]** The existing `.venv` uses Python 3.14.3, NumPy 2.4.6, pandas
3.0.3, scikit-learn 1.9.0, XGBoost 3.2.0, joblib 1.5.3, SciPy 1.17.1,
pyarrow 25.0.1 and pytest 8.3.3; `pip check` reported no broken requirements.
Saved generic comparison reports record scikit-learn 1.9.0 and XGBoost 3.2.0
but not enough information to prove the complete producing environment.

`requirements.txt` pins older NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.2
and XGBoost 2.1.1. Published release metadata showed Windows CPython 3.11
wheels for those pins; no CPython 3.14-specific Windows wheels were listed
for NumPy, pandas, scikit-learn or matplotlib at those pinned versions.
This does not prove a full dependency resolution or source-build outcome.
Local Python 3.12 exists but lacks scikit-learn; no locally built wheels were
cached. No package was installed and no existing environment was replaced.

**[UNRESOLVED]** A clean install of declared pins, their full mutual
compatibility, and loading saved joblib artifacts under those versions were
not tested. Python 3.11 is a candidate for an isolated pinned-environment
validation, not a certified supported environment. The current `.venv`
successfully loads the six serving artifacts in inference tests.

## 10. Code Changes

1. `src/features/public_disease_benchmarks.py`: include `RIDEXPRG` among the
   required demographic columns. A synthetic missing-column reproduction
   previously raised `KeyError: "['RIDEXPRG'] not in index"`; it now raises
   the existing actionable schema `ValueError`. Valid input behavior is unchanged.
2. `src/training/logistic_baseline.py`: record current model hash, runtime
   versions and CV-selection information for future training runs.
3. `src/training/compare_models.py`: record future candidate hashes and
   additional runtime versions; report absent historical hashes as unverified.

No target definition, split, predictor, selection, inference or calibration
algorithm was changed.

## 11. Tests Added or Updated

- `tests/test_public_disease_benchmarks.py`: synthetic liver duplicate/target
  handling, Parkinson prefix and inconsistent-subject-label checks, NHANES
  thresholds/pregnancy eligibility/feature exclusion, and missing pregnancy
  schema error. No download is needed.
- `tests/test_inference_pipeline.py`: all three saved BRFSS models are loaded
  for synthetic schema-valid records; the configured threshold is applied.
- `tests/test_logistic_training.py` and `tests/test_model_comparison.py`:
  future artifact/input hashes, software metadata, missing-vs-mismatched
  provenance, and validation-before-test behavior.

## 12. Verification Results

| Check | Result |
|---|---|
| Baseline `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q` | 32 passed in 19.59s. |
| Focused preparation, inference, training and comparison tests | 29 passed in 20.02s before the final metadata-report test was added. |
| Full suite, same command with `PYTHONDONTWRITEBYTECODE=1` | 43 passed in 18.84s; wall time 21.12s. |
| `.\.venv\Scripts\python.exe -B -m pip check` | `No broken requirements found.` |
| AST parse for seven changed Python files | Passed. |
| `.\.venv\Scripts\ruff.exe check tests\test_public_disease_benchmarks.py --output-format concise` | `All checks passed!` |
| Accessible protected files in `data/`, `models/`, `reports/`, `notebooks/` | 140 SHA-256 matches; zero added files. Three raw CSVs were excluded because storage policy blocks their reads. |
| Saved serving inference | Three legacy and three BRFSS tasks exercised by the full suite; BRFSS schema and selected thresholds checked against saved config. |

The repository's pre-existing tests include small model fits into pytest
temporary directories. Those test-only fits did not replace or retrain any
saved research/serving artifact. No full model comparison, data preparation,
artifact regeneration, promotion, dependency installation or dataset download
was run. The new synthetic tests do not require training or external data.

## 13. Files Modified

- `README.md`, `SPEC.md`, `docs/project/PROBLEM_STATEMENT.md`:
  research framing, environment caveat and provenance wording.
- `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`: liver duplicate caveat.
- New `docs/datasets/LEGACY-DATASET-PROVENANCE.md`: source and artifact manifest.
- `src/features/public_disease_benchmarks.py`, `src/training/logistic_baseline.py`,
  `src/training/compare_models.py`: targeted validation/provenance changes.
- `tests/test_inference_pipeline.py`, `tests/test_logistic_training.py`,
  `tests/test_model_comparison.py`, and new `tests/test_public_disease_benchmarks.py`.
- New `docs/reports/PHASE-1-IMPLEMENTATION-REPORT.md`: this report.

## 14. Existing Functionality Preserved

**[VERIFIED]** All six serving artifacts and their schemas, configs and saved
metrics remain unchanged by hash; all accessible protected files match the
baseline. Existing thresholds and input schemas remain in use. Public
benchmark candidates remain candidates. No training data, labels, splits,
decision thresholds or feature sets were changed.

## 15. Unresolved Issues

- Access-controlled legacy raw data prevents direct source/hash/row/zero
  verification; source authority, license and original feature mappings need
  authorized provenance evidence.
- The source and interpretation of kidney `stage`, `grf`, and other features,
  exact target lineage, and the perfect small-cohort results remain unresolved.
- Parkinson recording prefixes need reconciliation with the source's 31-person
  description; prefix separation is not proven person-level independence.
- Pinned dependency resolution and old-model compatibility in a clean
  environment have not been established.
- Historical exact training commands, complete environment, and legacy
  input/split identity remain unknown; current hashes cannot recover them.

## 16. Deferred Changes

No zero recoding, dataset replacement, duplicate removal, new split protocol,
model retraining/promotion, new dependency pins, survey-design analysis,
calibration change, or notebook rewrite was performed. Any changes that
alter data or model evaluation require separate versioned outputs and a
predeclared protocol.

## 17. Research Risks Remaining

The existing CKD and anemia scores can be overinterpreted; target-defining
and correlated or temporally unavailable features need domain review. ILPD
row-wise duplicates can affect held-out estimates. BRFSS estimates classify
self-reported prior diagnoses; access variables can reflect contact and
diagnosis awareness. Respondent weights and bootstrap intervals are not
complex-survey-design inference. Small holdouts and single-split selection
limit uncertainty and generalization claims.

## 18. Recommended Phase 2 Tasks

1. Obtain authorized legacy source documentation and checksums; settle diabetes
   sentinel semantics and kidney feature/label lineage before any new run.
2. Predeclare duplicate-aware liver and person-reconciled Parkinson evaluation,
   with grouped folds and separately versioned results.
3. Establish an isolated, reproducible environment, run dependency resolution
   and artifact-loading checks, then document supported versions.
4. Predeclare repeated/group-aware uncertainty, calibration and external
   evaluation; keep final test data out of selection.
5. Add task-specific explainability and feature-group sensitivity analyses
   after the evaluation protocol is frozen, avoiding causal or prospective claims.
