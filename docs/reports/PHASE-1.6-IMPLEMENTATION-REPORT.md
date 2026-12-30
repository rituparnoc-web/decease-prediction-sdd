# Phase 1.6 Implementation Report

Status labels: **[VERIFIED]** denotes evidence observed in this phase;
**[DOCUMENTED]** denotes a source or historical statement; **[INFERRED]**
denotes interpretation; **[UNRESOLVED]** denotes missing evidence or work.

## 1. Executive Summary

- **[VERIFIED]** A fresh Windows x86-64 CPython 3.14.3 environment installed
  the exact inference dependency set in `requirements-serving.txt`, passed
  `pip check`, and reproduced all six trusted copied serving pipelines.
- **[VERIFIED]** A separate opt-in runner reserves isolated outputs and writes
  planned/final manifests for single-dataset logistic training and generic
  comparison. Historical commands remain unchanged.
- **[UNRESOLVED]** The specialized BRFSS comparison, external-year evaluation,
  metrics summarizer and preparation/report writers are not protected by this
  runner and may overwrite their historical outputs.
- **[VERIFIED]** No existing research model was retrained, promoted or changed.
  One small synthetic dataset was used for an isolated CLI test.

## 2. Baseline Repository State

**[VERIFIED]** HEAD: `5ce9535b0e81c39fd68c6b127ed66321367ec949`. Before
Phase 1.6, the working tree already had modifications to `README.md`, `SPEC.md`,
`docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md`,
`docs/project/PROBLEM_STATEMENT.md`, `src/features/public_disease_benchmarks.py`,
`src/training/compare_models.py`, `src/training/logistic_baseline.py`,
`tests/test_inference_pipeline.py`, `tests/test_logistic_training.py` and
`tests/test_model_comparison.py`. Existing untracked work comprised
`docs/datasets/LEGACY-DATASET-PROVENANCE.md`,
`docs/project/EXPERIMENT-VERSIONING.md`,
`docs/reports/PHASE-1-IMPLEMENTATION-REPORT.md`,
`docs/reports/PHASE-1.5-IMPLEMENTATION-REPORT.md`,
`src/training/experiment_safety.py`, `tests/test_experiment_safety.py` and
`tests/test_public_disease_benchmarks.py`. This work was retained.

**[VERIFIED]** The baseline test suite passed **46 tests in 68.01s**. The
baseline protected-file inventory contained 148 accessible files in data,
models, reports, notebooks and historical documentation reports. The restricted
`data/raw` directory was excluded, not read through an alternative route.

## 3. Model Compatibility Investigation

**[VERIFIED]** The serving loader selects the configured joblib file and saved
schema in `src/inference/predict.py`. The six copied pipelines matched their
ordered `feature_names_in_` to the saved schema. Legacy inference uses
estimator predictions; BRFSS inference uses the configured selected threshold.

**[VERIFIED]** A pre-existing isolated Python 3.12.10 environment with NumPy
1.26.4, scikit-learn 1.5.2, SciPy 1.17.1 and joblib 1.6.0 reproduced the
previously reported six failures on trusted copies. Legacy predictions raised
`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`.
BRFSS loading raised `ValueError: <class 'numpy.random._pcg64.PCG64'> is not a
known BitGenerator module.` scikit-learn issued inconsistent-version warnings
for estimators serialized with 1.9.0. No warning was suppressed as a fix.

## 4. Root Cause Findings

**[VERIFIED]** The saved diabetes logistic estimator has no `multi_class`
attribute. The installed scikit-learn 1.5.2 `LogisticRegression.predict_proba`
accesses `self.multi_class`; the installed 1.9.0 implementation does not. This
explains the observed legacy prediction exception when the newer serialized
state is used with the older implementation.

**[VERIFIED]** NumPy 1.26.4's random-state unpickling constructor expects a
registered string key, while NumPy 2.4.6's constructor also accepts a
BitGenerator class. The failing serialized input supplies the `PCG64` class;
the older constructor rejects it. This explains the observed BRFSS loading
exception. **[INFERRED]** These are version-specific serialization/API
incompatibilities, not evidence that the files are corrupted. The exact
original machine and complete historical training environment remain unknown.
No serialized internals were patched.

## 5. Verified Serving Environment

**[VERIFIED]** Fresh session-only venv: Windows x86-64, CPython 3.14.3,
pip 25.2. The exact resolved runtime closure was:

| Package | Version |
|---|---|
| joblib | 1.5.3 |
| narwhals | 2.22.0 |
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| python-dateutil | 2.9.0.post0 |
| scikit-learn | 1.9.0 |
| scipy | 1.17.1 |
| six | 1.17.0 |
| threadpoolctl | 3.6.0 |
| tzdata | 2026.2 |

**[VERIFIED]** These pins were installed directly from the checked-in
`requirements-serving.txt` with `--only-binary=:all:`. `pip check` returned
`No broken requirements found.` The copied-model comparison captured zero
warnings for each of the six models. Exact feature order, class and threshold
were checked, with probability tolerances declared in advance as relative
`1e-10` and absolute `1e-12`.

## 6. Dependency Reproducibility

**[VERIFIED]** The serving file pins both direct and resolved transitive runtime
packages used by these artifacts. It does not include XGBoost, pyarrow,
matplotlib or pytest, which are not needed for this six-model inference test.
The existing research files remain unchanged. The existing `.venv` has Python
3.14.3, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, XGBoost 3.2.0,
joblib 1.5.3, SciPy 1.17.1, pyarrow 25.0.1 and pytest 8.3.3.

**[UNRESOLVED]** The serving pins are not a hash-locked supply-chain lockfile;
wheel availability, other OS/architectures, Python 3.11 and future package
indexes are not verified. The older `requirements.txt` research pins are not
a supported serving set. A fresh complete training environment was not
certified; do not combine incompatible sets blindly.

## 7. Experiment Isolation Implementation

**[VERIFIED]** `python -m src.training.run_experiment` requires a workflow,
single configured dataset, explicit experiment ID and existing experiment
root. IDs reject traversal, uppercase, overly long names and Windows device
names. A fresh child directory is reserved atomically and reuse fails with an
actionable message. Outputs are fixed beneath that directory; the runner checks
resolved containment and refuses roots inside project data, models, reports,
docs, or the selected input/reference directories. Missing inputs and
inapplicable training output overrides fail before reservation.

**[VERIFIED]** The generic comparison reads reference configs but writes
candidates, JSON, Markdown and chart inside the reserved directory. The
logistic workflow writes model, schema, metrics and config there. Existing
direct CLI defaults and arguments are unchanged. **[UNRESOLVED]** These
safeguards do not intercept unsupported commands or hostile concurrent
filesystem/junction changes; use an access-controlled root.

**[VERIFIED]** Historical writer defaults inspected:

- Logistic training: `models/<dataset>/logistic_pipeline.joblib`,
  `metrics.json`, `feature_schema.json`, `train_config.json`, and for BRFSS
  `logistic_baseline_metrics.json`.
- Generic comparison: `models/comparison_candidates/<dataset>/<model>.joblib`,
  `reports/model-comparison.json`, `reports/figures/model-comparison.png` and
  `docs/reports/model-comparison.md`.
- Specialized BRFSS comparison: under `models/<brfss-dataset>/`, three
  `hist_gradient_boosting*_candidate.joblib` files,
  `calibrated_pipeline_candidate.joblib`, `selected_pipeline.joblib`,
  `metrics.json`, `train_config.json`, optionally `feature_schema.json`, and
  `logistic_baseline_metrics.json` if absent; also
  `reports/brfss-model-comparison.json` and
  `docs/reports/brfss-model-comparison.md`. Its models directory is both input
  and output, so redirecting only its reports is insufficient.
- External-year validation: `reports/brfss-2023-external-validation.json` and
  `docs/reports/brfss-2023-external-validation.md`. Metrics summarization:
  `reports/training-metrics-summary.json` and
  `docs/reports/training-metrics-summary.md`.
- BRFSS preparation: `data/processed/brfss_{diabetes,heart,kidney}.csv`,
  `docs/datasets/brfss-2024-eda.md`, `reports/brfss-2024-eda.json` and three
  `reports/figures/brfss_2024_*.png` plots. Public benchmark preparation:
  `data/processed/{uci_liver,uci_parkinsons,uci_breast,nhanes_anemia}.csv`
  and `reports/public-disease-dataset-preparation.json`. These preparation
  commands were not run.

## 8. Manifest and Metadata Improvements

**[VERIFIED]** `manifest.planned.json` and `manifest.final.json` are separately
created exclusively. They record experiment and dataset IDs, source version
and checksum as unknown when unavailable, prepared input checksum, target
column, schema, excluded columns, split strategy/fingerprints, seed, model
families and parameters, selection metric, calibration, thresholds, Python and
installed dependency versions, command arguments, output paths, SHA-256
artifact hashes and execution status. Unknown target semantics and provenance
have explanations; other null values are unknown, not yet available or not
applicable. Final hashes include the planned manifest but not the final
manifest itself.

**[VERIFIED]** Caught execution errors record `failed` and partial-output
hashes; generic comparison also fails if a candidate or test evaluation
fails. **[UNRESOLVED]** Process termination, disk errors, or manifest-write
errors may leave only partial results or the planned manifest. No historical
provenance was invented.

## 9. Code Changes

**[VERIFIED]** Added `src/training/run_experiment.py`; extended the existing
`src/training/experiment_safety.py` ID and collision checks. Existing direct
training, comparison, serving and dataset code was not modified in this phase.
No algorithm, target, split, threshold or calibration procedure was changed.

## 10. Tests Added or Updated

**[VERIFIED]** `tests/test_serving_compatibility.py` checks the six trusted
artifacts, ordered schemas, exact thresholds/classes and representative
probabilities. It runs with the Python standard-library unittest runner in the
serving-only environment. `tests/test_versioned_experiment.py` covers
reservation, unsafe IDs, path containment, protected roots, missing inputs,
collision preservation, manifest hashes/status/unknowns, candidate failure,
success routing and legacy CLI defaults. Fixtures are synthetic.

## 11. Verification Results

**[VERIFIED]** Commands run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_versioned_experiment.py tests\test_experiment_safety.py tests\test_serving_compatibility.py tests\test_inference_pipeline.py
.\.venv\Scripts\python.exe -m pytest -q
$base = 'C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase16-serving-py314'
& "$base\Scripts\python.exe" -m pip install --only-binary=:all: --no-input --disable-pip-version-check -r requirements-serving.txt
& "$base\Scripts\python.exe" -m pip check
& "$base\Scripts\python.exe" -m unittest discover -s tests -p test_serving_compatibility.py -v
git --no-pager diff --check
```

`$base` denotes the fresh session-only venv directory, not the project `.venv`.
Focused tests: **25 passed in 16.83s**. Final full suite:
**60 passed in 28.14s**. Serving-only unittest: **1 test passed**, containing
six dataset subtests; `pip check` passed. Pylance reported no syntax errors in
the new Python files and no diagnostics for the runner.

**[VERIFIED]** An inline, session-only synthetic fixture executed
`python -m src.training.run_experiment train --dataset diabetes
--experiment-id synthetic-check --experiment-root <temporary-root>
--data-dir <temporary-input> --max-iter 200`. It completed, produced a final
manifest with five prior artifact hashes, and an identical second invocation
failed with `Choose a new experiment ID` without changing the final manifest.
This did not use or replace a saved research model.

## 12. Model Compatibility Results

**[VERIFIED]** Representative results in the current and fresh environments:

| Dataset | Feature count | Class | Threshold | Class probabilities (ordered) |
|---|---:|---:|---:|---|
| diabetes | 8 | 1 | none | 0.19782261633386133, 0.8021773836661387 |
| heart | 14 | 4 | none | 0.14246132278197718, 0.07701523702832348, 0.20069870608850554, 0.23676906955370397, 0.3430556645474898 |
| kidney | 27 | 0 | none | 0.809715555739413, 0.19028444426058702 |
| brfss_diabetes | 15 | 0 | 0.23353865235848908 | 0.9656904596444326, 0.034309540355567415 |
| brfss_heart | 15 | 0 | 0.19664839566370437 | 0.9908386499111306, 0.009161350088869473 |
| brfss_kidney | 15 | 0 | 0.11527058866416934 | 0.9890368070619939, 0.010963192938006048 |

**[VERIFIED]** These are representative smoke inputs, not evidence of
clinical validity or equality over every possible input.

## 13. Protected Artifact Integrity

**[VERIFIED]** All 148 accessible baseline files matched their recorded SHA-256
hashes; none were missing. The only added file in the protected inventory was
this report. The six serving pipeline hashes are:

| Dataset | SHA-256 |
|---|---|
| diabetes | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
| heart | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
| kidney | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |
| brfss_diabetes | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` |
| brfss_heart | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` |
| brfss_kidney | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` |

**[UNRESOLVED]** Organization policy restricted three legacy raw CSVs; their
contents and hashes could not be verified. No alternate access was attempted.

## 14. Files Modified

**[VERIFIED]** Phase 1.6 added `requirements-serving.txt`,
`src/training/run_experiment.py`, `tests/test_serving_compatibility.py`,
`tests/test_versioned_experiment.py` and this report. It extended the existing
untracked `src/training/experiment_safety.py` and
`docs/project/EXPERIMENT-VERSIONING.md`, and integrated documentation updates
into the already-modified `README.md` and `SPEC.md`. Earlier unrelated work
listed in section 2 was preserved.

## 15. Unresolved Issues

**[UNRESOLVED]** Unsafe legacy defaults and unintegrated BRFSS/external/report
writers remain. Manifest data cannot recover missing historical provenance.
Legacy raw source identity and diabetes zero semantics, CKD lineage and perfect
scores, Parkinson 31 participants versus 32 parsed prefixes, liver duplicate
profiles across historical partitions, and BRFSS/NHANES interpretive
limitations remain open. No current result establishes clinical safety.

## 16. Deferred Changes

**[DOCUMENTED]** No saved-model retraining, promotion, new algorithm, dataset,
target, split, performance optimization or research methodology change was
performed. Full training-environment certification, other-platform serving
checks and isolated support for the specialized BRFSS/external/report workflows
are deferred.

## 17. Phase 2 Readiness Assessment

**[INFERRED]** The verified serving environment and opt-in runner provide a
safer foundation for controlled single-dataset experiments. They do not resolve
the provenance, leakage, grouping, overwrite risks in unsupported commands or
clinical limitations. Phase 2 should remain explicitly research-only until
those uncertainties are addressed and protocols are approved.

## 18. Recommended Phase 2 Tasks

**[DOCUMENTED]** Obtain authorized dataset provenance and codebooks; resolve
CKD lineage and Parkinson identifiers; predeclare a duplicate-aware liver
sensitivity protocol; validate train-only preprocessing and group-disjoint
splits; extend isolated output handling to the specialized workflows; certify a
fresh full research environment; preserve all existing artifacts and compare
new results only with their stated protocols and limitations.
