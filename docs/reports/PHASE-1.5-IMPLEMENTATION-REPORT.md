# Phase 1.5 Implementation Report

Observed 2026-12-30. Status labels: **[VERIFIED]** is supported by an
observation or execution in this phase; **[DOCUMENTED]** identifies a source
statement or historical report; **[INFERRED]** is an interpretation, not a
demonstrated outcome; **[UNRESOLVED]** needs additional evidence. No model was
retrained or promoted for this investigation.

## 1. Executive Summary

- **[VERIFIED]** The existing environment passes 46 tests and all six copied
  serving models produce predictions with their recorded feature schemas.
- **[VERIFIED]** The declared pins install and pass `pip check` under isolated
  Python 3.12.10, but all six copied serving models fail inference there. The
  full isolated suite has 7 failures and 39 passes; do not treat these pins as
  a compatible serving environment.
- **[UNRESOLVED]** Exact legacy dataset provenance, diabetes zero coding,
  CKD feature/target lineage and Parkinson participant identity remain open.
- **[VERIFIED]** The accessible baseline's 147 protected files matched their
  original SHA-256 values; the three restricted raw CSVs were not hashed.
- **[DOCUMENTED]** Duplicate-aware liver evaluation and experiment versioning
  are prepared as opt-in future protocols, not completed model comparisons.

## 2. Baseline Repository State

**[VERIFIED]** HEAD was `5ce9535b0e81c39fd68c6b127ed66321367ec949`.
The original test command, `.\.venv\Scripts\python.exe -B -m pytest -p
no:cacheprovider -q`, passed 43 tests in 27.55 seconds. Git already contained
uncommitted Phase 1 work, which was retained:

- Modified: `README.md`, `SPEC.md`, `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`,
  `docs/project/PROBLEM_STATEMENT.md`, `src/features/public_disease_benchmarks.py`,
  `src/training/compare_models.py`, `src/training/logistic_baseline.py`,
  `tests/test_inference_pipeline.py`, `tests/test_logistic_training.py`, and
  `tests/test_model_comparison.py`.
- Untracked: `docs/datasets/LEGACY-DATASET-PROVENANCE.md`,
  `docs/reports/PHASE-1-IMPLEMENTATION-REPORT.md`, and
  `tests/test_public_disease_benchmarks.py`.

**[VERIFIED]** The baseline snapshot covered `data`, `models`, `reports`,
`notebooks`, and existing `docs/reports`: 147 accessible files and three
explicitly restricted raw files. The snapshot is in session storage, outside
the repository. There was no existing report at this report's path.

## 3. Tasks Completed

| Area | Status | Evidence / limitation |
|---|---|---|
| Baseline and preservation | **[VERIFIED]** Completed | Tests, Git state, versions, protected hashes and selected artifacts recorded. |
| Provenance and diabetes | **[UNRESOLVED]** Partial | Access policy prevents verifying raw checksums, identity and coding; no data was changed. |
| CKD lineage | **[UNRESOLVED]** Partial | Current code, prepared comparison and independent UCI documentation reviewed; local upstream construction unavailable. |
| Environment | **[VERIFIED]** Completed for Python 3.12 | Pins install but are incompatible with saved serving models; Python 3.11 is unavailable. |
| Parkinson | **[UNRESOLVED]** Partial | Prefix split verified; no authoritative participant mapping obtained. |
| Liver | **[VERIFIED]** Prepared | Duplicate statistics verified; opt-in grouping and proposed protocol added without running comparison. |
| Experiment versioning | **[VERIFIED]** Prepared | Exclusive directory reservation and documented manifest convention; old commands are not automatically protected. |
| Tests and documentation | **[VERIFIED]** Completed | Focused and complete suites run; findings and remaining risks recorded here. |

## 4. Legacy Dataset Provenance

**[UNRESOLVED]** Organization-enforced storage policy blocked direct reads of
`data/raw/diabetes.csv`, `data/raw/heart_disease_uci.csv`, and
`data/raw/ckd-dataset-v2.csv`. No alternate access, reconstruction of their
contents, or raw checksum was attempted. Exact publisher, copy, release,
download date, license, feature codebook, transformations and raw-file hashes
remain unknown for each. The prior assessment's raw counts were not reverified.
See [legacy provenance](../datasets/LEGACY-DATASET-PROVENANCE.md) for individual
fields, target mappings and current prepared/serving hashes.

**[DOCUMENTED]** [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
describes four databases and a `num` diagnosis from 0 to 4. The independent
[UCI CKD dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
describes 400 records, 24 features and `ckd`/`notckd` classes; its codebook
names hemoglobin, packed cell volume and serum creatinine. UCI states CC BY 4.0
for those releases. **[UNRESOLVED]** These sources neither identify the exact
local copies nor confer their terms on them. Authorized access to source
archives, acquisition records, codebooks, transformations and terms is needed.

## 5. Diabetes Zero-Value Investigation

**[DOCUMENTED]** The historical assessment reported zero counts for glucose 5,
blood pressure 35, skin thickness 227, insulin 374 and BMI 11; these raw counts
were not reverified. [NIDDK guidance](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
describes blood-glucose testing, but is not a codebook for the local CSV.
**[UNRESOLVED]** Exact units, dataset-specific measurement ranges, missing
codes and the semantics of each zero are not established. Physiological
implausibility alone does not establish a missing-value sentinel.

**[VERIFIED]** `src/training/logistic_baseline.py` uses median imputation for
missing numeric values; it does not recode zeros. `src/inference/predict.py`
permits zero within its glucose, blood-pressure, BMI and insulin warning ranges;
these thresholds are not validated clinical ranges. **[DOCUMENTED]** If an
authorized codebook confirms specific sentinel fields, predeclare a separate
sensitivity experiment comparing unchanged inputs to those specific recodes,
fit imputers only in training folds, and record new schema and artifacts.
Changing zero semantics would change inputs to existing models; nothing was
recoded or trained here.

## 6. CKD Feature and Target Lineage

**[VERIFIED]** The configured target is `class`; `src/inference/predict.py`
maps 0 to `ckd` and 1 to `notckd`. The notebook label-encodes non-null
categorical columns, but does not persist the fitted encoders. The training
builder coerces the target to numeric, drops missing targets and excludes
`affected`; the 27 remaining features include `hemo`, `pcv`, `sc`, `grf`
and `stage`. **[UNRESOLVED]** Their original transformations, measurement
timing, target construction and whether `stage`/`grf` are independently
available cannot be established from the independent UCI description.

**[VERIFIED]** The current prepared comparison has 200 eligible rows, a
140/30/30 split and 27 predictors. Current input SHA-256 is
`181f8471eeafd0998ba38737b02acfde3740d3f05dadf8de394bc305e7cdd922`;
train/validation/test index fingerprints respectively are
`2c2eca516ed18c4ffeea89031603a3f896ce22965eeb58cfa852bcb5f5152e4f`,
`10b48ba33abb514eab89dec6f5c29575873fa3cd4b08ef92d23c4adaf89475df`,
and `4bd797ac6fb51955cd5487329d2d7665422b8baa529daac05f312d5765f53e30`.
**[DOCUMENTED]** Phase 1 found these match the saved comparison, disjoint
indices and no duplicate eligible prepared profiles. Historical serving
configuration lacks input and split hashes; equivalence is unverified.

**[VERIFIED]** The guard in `src/training/logistic_baseline.py` checks
integer-like direct and inverse matches; warning threshold is 0.90 and hard
failure is 0.995. It does not establish absence of continuous, nonlinear,
combined or semantic proxies. **[DOCUMENTED]** Phase 1 reported descriptive
in-sample category-majority agreement of 92% for encoded `hemo` and 90.5% for
encoded `pcv`, and associations involving `stage`, `grf` and `sc`. Those are
not held-out scores, evidence of original clinical scale, or proof of leakage.

**[VERIFIED]** The generic comparison fits learned pipeline preprocessors and
models on training rows; it selects binary models by validation PR-AUC and
thresholds by validation F1 before reporting test results. The proxy guard
does inspect all eligible labels before splitting, and the notebook's upstream
categorical encoding is fitted before splitting. The generic report exposes test
metrics for all successful candidates after selection. Thus, train-fitted
pipeline preprocessing does not mean every upstream operation was train-only,
nor does procedural selection prevent subsequent human test-set peeking.
**[DOCUMENTED]** Four saved candidates achieved perfect validation/test PR-AUC
on the small comparison. **[INFERRED]** This warrants further investigation,
but does not by itself establish leakage or generalization. No feature or
target was changed.

## 7. Environment Compatibility

**[VERIFIED]** Current `.venv`: Python 3.14.3, NumPy 2.4.6, pandas 3.0.3,
scikit-learn 1.9.0, XGBoost 3.2.0, joblib 1.5.3, SciPy 1.17.1, pyarrow
25.0.1 and pytest 8.3.3. Python 3.11 was not installed; Python 3.12.10 was
available. A separate session-only venv initially lacked pytest. Installing
`requirements-all.txt` there succeeded and `pip check` reported
`No broken requirements found.` The resolved versions included NumPy 1.26.4,
pandas 2.2.2, scikit-learn 1.5.2, XGBoost 2.1.1, SciPy 1.17.1, joblib 1.6.0
and pyarrow 25.0.1. Unpinned transitive dependencies can change over time;
installation success is not a lockfile or Python 3.11 certification.

**[VERIFIED]** With copied trusted models/configs/schemas and identical sample
inputs, all six current-environment predictions worked and model
`feature_names_in_` matched the ordered saved schemas. In the isolated
environment:

| Model | Observed result |
|---|---|
| diabetes, heart, kidney | `AttributeError: 'LogisticRegression' object has no attribute 'multi_class'` at prediction |
| brfss_diabetes, brfss_heart, brfss_kidney | `ValueError: <class 'numpy.random._pcg64.PCG64'> is not a known BitGenerator module.` during loading |

The isolated environment warned that scikit-learn estimators serialized with
1.9.0 were being loaded with 1.5.2. Since inference failed, no cross-environment
probability comparison is possible. The isolated full suite also produced
SciPy L-BFGS and matplotlib/pyparsing deprecation warnings. Do not patch
serialized objects or replace the current environment to suppress failures.
No global installation, requirement change or modification of `.venv` occurred.

## 8. Parkinson Identifier Investigation

**[DOCUMENTED]** [UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons)
describes 31 participants and 195 voice recordings; its page summary also
lists 197 instances. It describes `name` as subject name and recording number,
but provides no authoritative mapping reconciling local prefixes to people.
**[VERIFIED]** Preparation removes the final underscore-delimited suffix,
checks status consistency within each resulting prefix, and yields 32 groups.
Current comparison partitions contain 132/30/33 recordings and 22/5/5
non-overlapping prefixes. **[UNRESOLVED]** A prefix could differ from a true
participant identifier; no groups were merged and participant-disjointness is
not established.

**[DOCUMENTED]** Before a corrected grouping experiment, obtain an authoritative
recording-to-participant mapping, account for every recording and the 31/32
discrepancy, verify label consistency, prove participant disjointness in every
partition and CV fold, preserve old results, and record new group/split hashes.

## 9. Liver Duplicate-Aware Evaluation Design

**[VERIFIED]** The 583 prepared rows yield 570 distinct predictor profiles,
13 repeated rows, no conflicting labels within identical profiles and three
profile groups crossing historical partitions of 408/87/88. Predictor equality
does not prove two records are the same patient.

**[DOCUMENTED]** For a separately versioned sensitivity comparison, keep all
rows, form groups from the complete ordered predictor schema including missing
values, stop and investigate conflicting labels, and use group-disjoint
train/validation/test partitions and grouped CV. Predeclare seed, class
support, scoring and threshold selection; inspect actual group counts, sizes
and class balance. Compare with historical results only as a different split
protocol. `group_predictor_profiles` implements grouping and conflict checks,
but does not change or automatically invoke splitting. Codes are deterministic
for the same row order, not a portable identifier independent of ordering.
No new comparison or patient-level conclusion was made.

## 10. Experiment Versioning

**[VERIFIED]** Existing trainers and comparison commands may overwrite their
default paths, including BRFSS serving paths. `reserve_experiment_directory`
atomically creates a new named directory under an existing root and refuses
reuse. It does not intercept later writes or force existing commands to use it.
**[DOCUMENTED]** [Experiment versioning](../project/EXPERIMENT-VERSIONING.md)
requires separate planned/final manifests, explicit fresh output paths, source
and input hashes, schema/target, group and split fingerprints, seed, model and
hyperparameters, selection and threshold/calibration procedures, versions,
command, output paths and final artifact hashes. Unknowns must be explicit.
Manifest writing and validation are a manual protocol, not automated safeguards.

## 11. Code Changes

**[VERIFIED]** Added `src/training/experiment_safety.py` with independent
profile grouping and exclusive directory reservation. Updated the future
Parkinson caveat text in `src/training/compare_models.py` to say prefix-disjoint
rather than claiming participant disjointness. No training interface, split,
target, inference rule, dataset, model, or existing report was changed.

## 12. Tests Added or Updated

**[VERIFIED]** Added `tests/test_experiment_safety.py`: deterministic identical
profile grouping including missing predictors; no group overlap in synthetic
holdouts or grouped CV; explicit rejection of conflicting/missing or
misaligned targets; and refusal to reuse a reserved directory or accept unsafe
identifiers. Existing tests also cover Parkinson suffix extraction, inconsistent
labels, CKD forced-drop safeguards, saved model inference and metadata.
Test fixtures use temporary artifacts; ordinary tests do not download data.

## 13. Verification Results

| Check | Result |
|---|---|
| Baseline full suite, existing `.venv` | **[VERIFIED]** 43 passed in 27.55 s |
| Focused safety/preparation/training tests, existing `.venv` | **[VERIFIED]** 13 passed in 59.53 s |
| Final full suite, existing `.venv` | **[VERIFIED]** 46 passed in 81.84 s |
| Safety and comparison tests, existing `.venv` | **[VERIFIED]** 17 passed in 22.52 s |
| Isolated Python 3.12 focused tests | **[VERIFIED]** 13 passed, 4 warnings in 54.05 s |
| Isolated Python 3.12 full suite | **[VERIFIED]** 39 passed, 7 failed, 59 warnings in 69.33 s; failures are the seven saved-model inference cases described above |
| Pylance syntax checks, new Python files | **[VERIFIED]** No syntax errors |
| Ruff, new Python files | **[VERIFIED]** All checks passed after import ordering correction |
| Liver helper on accessible prepared features | **[VERIFIED]** 583 rows retained, 570 groups, repeatable on the same ordered input |
| Current serving samples | **[VERIFIED]** Six predictions, ordered model/schema match for each; BRFSS thresholds 0.23353865235848908, 0.19664839566370437 and 0.11527058866416934 |
| Protected baseline | **[VERIFIED]** 147 hashes matched; no previously existing protected files missing; this report was the only added protected file; three restricted raw files excluded |

**[DOCUMENTED]** Tests include small temporary synthetic fits. No saved research
model was retrained, compared, promoted or overwritten. The full isolated
suite reads existing trusted repository artifacts; the dedicated cross-version
smoke check used copies.

## 14. Protected Artifact Integrity

**[VERIFIED]** Baseline SHA-256 values of selected serving artifacts:

| Artifact | SHA-256 |
|---|---|
| `models/diabetes/logistic_pipeline.joblib` | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
| `models/heart/logistic_pipeline.joblib` | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
| `models/kidney/logistic_pipeline.joblib` | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |
| `models/brfss_diabetes/selected_pipeline.joblib` | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` |
| `models/brfss_heart/selected_pipeline.joblib` | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` |
| `models/brfss_kidney/selected_pipeline.joblib` | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` |

The protected inventory comparison deliberately pruned `data/raw` before file
reads. Restricted raw-file integrity cannot be independently asserted. This new
report is an intentional addition, not a replacement of an existing report.

## 15. Files Modified

**[VERIFIED]** Phase 1.5 additions: `src/training/experiment_safety.py`,
`tests/test_experiment_safety.py`, `docs/project/EXPERIMENT-VERSIONING.md`, and
this report. Phase 1.5 also edited pre-existing uncommitted `README.md`,
`SPEC.md`, `docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`,
`docs/datasets/LEGACY-DATASET-PROVENANCE.md`, and
`src/training/compare_models.py`. Other Phase 1 changes listed in section 2
remain pre-existing work, not new Phase 1.5 changes.

## 16. Unresolved Issues

- **[UNRESOLVED]** Exact legacy source identity, raw checksums, terms and
  historical serving-input/split lineage.
- **[UNRESOLVED]** Diabetes zero-sentinel conventions and CKD target/feature
  derivations and timing.
- **[UNRESOLVED]** Parkinson 31-person/32-prefix discrepancy and
  participant-disjointness.
- **[UNRESOLVED]** A fully reproducible compatible serving environment;
  Python 3.11 was not available, and 3.12 with declared pins fails inference.
- **[UNRESOLVED]** Effects of duplicate-aware splitting, feature lineage
  review and external validation on model performance.

## 17. Deferred Changes

**[DOCUMENTED]** Deferred: source-dependent recoding, target/feature changes,
duplicate-aware liver comparison, participant-remapped Parkinson comparison,
dependency repinning, model migration or retraining, and promotion. No claims
of improved performance or clinical validity are made.

## 18. Phase 2 Readiness Assessment

**[INFERRED]** Ready for planning and controlled synthetic infrastructure work,
not for a defensible definitive comparative evaluation or clinical claims.
The pinned environment cannot run the saved models, target lineage and
participant grouping remain uncertain, and liver historical test partitions
share predictor profiles. Address or explicitly scope these limitations before
interpreting further results; preserve current artifacts and historical scores.

## 19. Recommended Phase 2 Implementation Plan

1. **[DOCUMENTED]** Obtain authorized legacy source archives, checksums,
   license terms, codebooks and transformation/label-construction records.
2. **[DOCUMENTED]** Establish and lock a tested serving environment separately
   from any new research environment; compare saved-model predictions only
   after compatible versions are verified.
3. **[DOCUMENTED]** Pre-register a liver grouped-profile evaluation with
   group-aware CV and an untouched test set; keep every record and record
   class/group counts, splits, hashes and uncertainty.
4. **[DOCUMENTED]** Request source-level Parkinson participant reconciliation;
   until then describe results as prefix-disjoint, not person-disjoint.
5. **[DOCUMENTED]** Review CKD feature/target timing and independent availability
   with domain and source owners; isolate a prospective or external test set.
6. **[DOCUMENTED]** Only after source confirmation, consider separately
   approved diabetes missing-code sensitivity work and independently versioned
   artifacts. Use the experiment protocol and never overwrite historical runs.
