# Phase 2A Implementation Report

Evidence labels: **[VERIFIED]** means observed by executed tests, commands, or
hash comparison; **[DOCUMENTED]** means recorded in project files or prior
reports; **[INFERRED]** means a conclusion from verified behavior;
**[UNRESOLVED]** means evidence or work is still missing.

## 1. Executive Summary

- **[VERIFIED]** Versioned output modes now cover generic single-dataset
  logistic training/comparison, specialized BRFSS comparison, frozen
  BRFSS external-year evaluation, metrics summarization, and BRFSS/public
  benchmark dataset preparation.
- **[VERIFIED]** Each supported versioned run reserves a fresh directory,
  records planned/final manifests, checks input hashes, rejects collisions and
  unsafe output containment, and hashes generated artifacts. Model/reference
  directories are explicitly protected as read-only inputs.
- **[VERIFIED]** A separate Windows x86-64 CPython 3.14.0 research environment
  installed the 117 pinned requirements, passed `pip check`, ran the complete
  test suite, fit synthetic Logistic Regression and XGBoost models, round-tripped
  them through joblib, and passed six saved-model inference checks.
- **[VERIFIED]** No project dataset preparation, full BRFSS comparison,
  full external-year evaluation, saved-model retraining, or model promotion
  was performed.
- **[UNRESOLVED]** Legacy commands, notebook writers, and caller-selected
  inference output paths remain available for compatibility and can still
  overwrite their configured destinations when run directly.

## 2. Baseline Repository State

- **[VERIFIED]** Baseline commit: `5ce9535b0e81c39fd68c6b127ed66321367ec949`.
  The commit remained unchanged throughout Phase 2A; no commit or push was made.
- **[VERIFIED]** Before implementation, the existing worktree already
  contained uncommitted Phase 1/1.5/1.6 changes. These included edits to
  `README.md`, `SPEC.md`, public benchmark documentation and code, logistic
  training/comparison code, and existing tests; untracked work included prior
  phase reports, `requirements-serving.txt`, the experiment runner/safety
  helper, and serving-compatibility tests. That work was preserved.
- **[VERIFIED]** Baseline automated tests passed **60 tests**. Baseline Python
  was CPython 3.14.3; its `pip check` passed.
- **[VERIFIED]** The pre-edit inventory recorded SHA-256 for **162 accessible
  protected files** and six serving model artifacts. The three
  organization-restricted legacy raw CSVs were not accessed or hashed.
- **[DOCUMENTED]** Historical Phase 1.6 findings are in
  `docs/reports/PHASE-1.6-IMPLEMENTATION-REPORT.md`; the baseline for this
  phase is also recorded in session-only `phase2a-baseline.json`.

## 3. Output-Writer Inventory

| Entry point | Historical/default outputs | Versioned handling and remaining risk |
|---|---|---|
| `src.training.train_logistic` / `src.training.logistic_baseline` | `models/<dataset>/` pipeline, metrics, feature schema and training config; BRFSS can also write `logistic_baseline_metrics.json`. | `src.training.run_experiment train` routes one configured dataset beneath the reserved run directory. Direct CLI output paths remain historical. |
| `src.training.compare_models` | Candidate pipelines under `models/comparison_candidates/<dataset>/`; `reports/model-comparison.json`, `reports/figures/model-comparison.png`, and `docs/reports/model-comparison.md`. | `src.training.run_experiment compare` routes a single configured dataset's candidates and reports into the experiment. Direct multi-dataset comparison and custom direct overrides are not automatically reserved. |
| `src.training.compare_brfss_models` | Under each `models/brfss_*`: candidate and calibrated pipelines, `selected_pipeline.joblib`, metrics, config/schema and possibly baseline metrics; plus BRFSS JSON/Markdown reports. It reads and writes the same model tree in legacy mode. | Versioned mode separates the reference model directory from the experiment's candidate model directory; report and every candidate/config/schema output are listed under that run. It produces no figure today. |
| `src.training.validate_brfss_external` | `reports/brfss-2023-external-validation.json` and `docs/reports/brfss-2023-external-validation.md`. | Versioned mode writes both reports under the run and treats the external source, frozen model files, configs, and schemas as hash-checked inputs. |
| `src.training.summarize_metrics` | `reports/training-metrics-summary.json` and `docs/reports/training-metrics-summary.md`; reads `models/*/metrics.json`. | Versioned mode hashes/reads metrics without writing to model directories and routes both reports into the run. |
| `src.features.brfss_2024` | Three `data/processed/brfss_*.csv` files, EDA Markdown/JSON, and three `reports/figures/brfss_2024_*.png` files. | Versioned mode routes the datasets, reports, and figures into a fresh experiment and records source/output hashes. |
| `src.features.public_disease_benchmarks` | Four `data/processed/{uci_liver,uci_parkinsons,uci_breast,nhanes_anemia}.csv` files and `reports/public-disease-dataset-preparation.json`. | Versioned mode routes the prepared CSVs and provenance manifest into the run; source and output hashes are recorded. |
| `notebooks/01_eda/dataset_preprocessing.ipynb` | Cleaned, token-standardized, and encoded CSVs under `data/processed`. | No versioned notebook mode was added. Direct notebook execution remains unprotected and may overwrite these paths. |
| `src.inference.predict` | Standard output by default; optional caller-selected JSON `--output` path. | Not an experiment workflow. An explicitly reused output path can be overwritten; no versioned inference mode was added. |

**[VERIFIED]** The inventory was checked against writer calls (`to_csv`,
`write_text`, `joblib.dump`, and `savefig`) in `src/` and the preprocessing
notebook, together with the corresponding CLI defaults.

## 4. BRFSS Comparison Isolation

- **[VERIFIED]** `compare_brfss_models` accepts `--experiment-id` and
  `--experiment-root` together. Versioned runs read the existing serving
  pipelines, configs, schemas, metrics, source Parquet, and prepared cohorts;
  newly generated candidate pipelines, calibrated/selected pipeline,
  metrics/config/schema files, JSON report, and Markdown report are routed
  beneath the reserved experiment directory.
- **[VERIFIED]** Existing model-selection, validation PR-AUC, calibration,
  threshold selection, feature definitions, and targets were not changed.
  The selected pipeline produced by a versioned run is not promoted into the
  original serving directory.
- **[VERIFIED]** Synthetic CLI tests asserted that all reference model files
  remained byte-for-byte unchanged, outputs were isolated, manifests included
  hashes, duplicate IDs failed, and calibration output paths were inside the
  run.
- **[VERIFIED]** No full BRFSS comparison was run.

## 5. External-Year Evaluation Isolation

- **[VERIFIED]** `validate_brfss_external` has the same paired version flags.
  Its versioned mode hashes and reads the external source, saved model
  pipelines, training configs, and feature schemas; JSON and Markdown reports
  are written only under the reserved run directory.
- **[VERIFIED]** Saved 2024 thresholds are consumed without retuning. A
  deterministic 20-row synthetic Parquet fixture and frozen fake pipelines
  verified unchanged thresholds, read-only model artifacts, output paths, and
  manifest output hashes.
- **[VERIFIED]** No full external-year evaluation on project data was run.

## 6. Metrics Summarization Isolation

- **[VERIFIED]** Versioned summarization reads saved `metrics.json` files,
  checks their hashes before/after execution, and writes JSON and Markdown
  summaries under the run directory without modifying model inputs.
- **[VERIFIED]** Missing model directories and missing metrics produce
  actionable `FileNotFoundError` messages. Synthetic fixtures verified
  output hashes, input preservation, and duplicate-ID rejection.
- **[DOCUMENTED]** The legacy direct mode retains its prior report paths and
  can overwrite them.

## 7. Dataset Preparation Safety

- **[VERIFIED]** Both preparation CLIs accept paired experiment flags and
  route their CSVs, provenance/EDA reports, and figures to reserved output
  paths while keeping preprocessing code and target semantics unchanged.
- **[VERIFIED]** BRFSS source-check behavior remains in place. Its versioned
  manifest records the pinned source revision and source hash, target
  definitions, feature schema, output paths, and output hashes. No prepared
  input checksum is claimed for a preparation-only workflow.
- **[VERIFIED]** Public benchmark preparation records per-source hashes and
  output hashes in its provenance file and outer experiment manifest.
- **[VERIFIED]** Small synthetic fixtures exercised both CLIs and verified
  source preservation and isolated output locations. Full preparation of
  project data was not run.
- **[DOCUMENTED]** Direct invocations without version flags preserve their
  historical paths and overwrite behavior. The notebook workflow is also
  unchanged and unprotected.

## 8. Research Environment Certification

- **[VERIFIED]** A fresh environment was created outside the repository at
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2a-research-py314`.
  The existing repository `.venv` was not modified.
- **[VERIFIED]** Platform/interpreter: Windows x86-64, CPython 3.14.0,
  pip 25.2. `requirements-research.txt` pins 117 distributions; all 117
  matched the installed versions. The only installed distribution not in
  that application lock was pip itself. `pip check` printed
  `No broken requirements found.`
- **[VERIFIED]** Core pinned versions:

  | Package | Version |
  |---|---:|
  | NumPy | 2.4.6 |
  | pandas | 3.0.3 |
  | scikit-learn | 1.9.0 |
  | XGBoost | 3.2.0 |
  | SciPy | 1.17.1 |
  | pyarrow | 25.0.1 |
  | matplotlib | 3.10.9 |
  | seaborn | 0.13.2 |
  | pytest | 8.3.3 |
  | joblib | 1.5.3 |

- **[VERIFIED]** The environment imported the required scientific/development
  packages, fit a synthetic Logistic Regression pipeline and a small XGBoost
  classifier, serialized/deserialized both with joblib, and confirmed
  prediction equality on three rows.
- **[VERIFIED]** Full automated tests and six saved-model compatibility checks
  passed in this environment; see section 12.
- **[UNRESOLVED]** This certifies only the tested Windows x86-64 environment.
  The lock pins dependencies, not the Python interpreter patch. Python 3.11,
  other OS/architectures, and future package indexes/wheel availability were
  not tested. See `requirements-research.txt` for the complete resolved set.

## 9. Experiment Manifest Improvements

- **[VERIFIED]** The shared `VersionedRun` manifest schema records experiment
  and workflow identifiers; dataset identifiers; source and prepared-input
  hashes when applicable; target definition; feature schema and exclusions;
  split strategy/fingerprints; random seed; model family and hyperparameters;
  selection metric; calibration and threshold configuration; Python and
  installed dependency versions; execution command; input/output paths and
  hashes; execution status; and caught failure details.
- **[VERIFIED]** `field_status` distinguishes `available`, `unavailable`,
  `unknown`, and `not_applicable`; unknown/unavailable values include
  explanatory `unknown_reasons`. Workflows do not fill unknown historical
  provenance with guesses.
- **[VERIFIED]** `manifest.planned.json` is created before workflow execution.
  `manifest.final.json` is created on success or a caught failure and includes
  hashes for partial outputs where possible. Output artifact hashes exclude
  both manifest files themselves. Existing historical manifests were not
  rewritten.
- **[UNRESOLVED]** Process termination, disk failures, and manifest-write
  failures can leave partial output with only a planned manifest.

## 10. Code Changes

- **[VERIFIED]** Added the exact research dependency lock
  `requirements-research.txt`.
- **[VERIFIED]** Extended shared reservation, containment, input protection,
  hash checking, failure reporting, and manifest handling in
  `src/training/experiment_safety.py`; reused it from the generic
  `src/training/run_experiment.py`.
- **[VERIFIED]** Added versioned routing to BRFSS comparison, external-year
  evaluation, metrics summarization, and BRFSS/public preparation CLIs.
- **[VERIFIED]** Updated `README.md`, `SPEC.md`, and
  `docs/project/EXPERIMENT-VERSIONING.md`. No target, dataset, historical
  split, model-selection criterion, threshold, or calibration rule changed.

## 11. Tests Added or Updated

- **[VERIFIED]** Extended `tests/test_experiment_safety.py` and
  `tests/test_versioned_experiment.py` for output/input containment,
  protected directories, manifest statuses/hashes, collision behavior, and
  failure recording.
- **[VERIFIED]** Added `tests/test_versioned_workflows.py` with deterministic
  synthetic fixtures for BRFSS candidate isolation, frozen external evaluation,
  metrics summaries, BRFSS preparation, and public benchmark preparation.
- **[VERIFIED]** Existing training, serialization, model comparison, and
  `tests/test_serving_compatibility.py` checks were included in the complete
  suite. No large dataset or external download was used.

## 12. Verification Results

**[VERIFIED]** Commands and results:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 70 passed, 1 skipped

$base = 'C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2a-research-py314'
& "$base\Scripts\python.exe" -m pytest -q
# 70 passed, 1 skipped

.\.venv\Scripts\python.exe -m pytest -q tests\test_experiment_safety.py tests\test_versioned_experiment.py tests\test_versioned_workflows.py tests\test_brfss_2024.py tests\test_public_disease_benchmarks.py
# 40 passed, 1 skipped

& "$base\Scripts\python.exe" -m pytest -q tests\test_experiment_safety.py tests\test_versioned_experiment.py tests\test_versioned_workflows.py tests\test_brfss_2024.py tests\test_public_disease_benchmarks.py
# 40 passed, 1 skipped

.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_serving_compatibility.py -v
& "$base\Scripts\python.exe" -m unittest discover -s tests -p test_serving_compatibility.py -v
# Both: Ran 1 test; OK (six dataset subtests)

& "$base\Scripts\python.exe" -m pip check
# No broken requirements found.

git --no-pager diff --check
# No output; exit code 0.
```

The one skipped test is the directory-symlink escape test; directory-symlink
creation was unavailable to the test process in this environment.

The synthetic environment smoke imported joblib, NumPy, pandas, scikit-learn,
XGBoost, SciPy, pyarrow, matplotlib, and seaborn; it fit a logistic pipeline
and a five-estimator XGBoost classifier, round-tripped both using joblib, and
checked prediction equality. It printed:

```json
{"joblib": "1.5.3", "matplotlib": "3.10.9", "numpy": "2.4.6", "pandas": "3.0.3", "pyarrow": "25.0.1", "python": "3.14.0", "scikit_learn": "1.9.0", "scipy": "1.17.1", "seaborn": "0.13.2", "serialization_roundtrip": "passed", "synthetic_fits": 2, "xgboost": "3.2.0"}
```

## 13. Protected Artifact Integrity

- **[VERIFIED]** Compared with the saved baseline, **161 of 162** accessible
  protected files retained their exact SHA-256 hashes. The sole changed
  baseline entry was the intentionally synchronized
  `docs/project/EXPERIMENT-VERSIONING.md`; no baseline dataset, model, notebook,
  or historical report hash changed. The new Phase 2A report was not part of
  the pre-edit inventory.
- **[VERIFIED]** All six serving pipelines retained their baseline hashes:

  | Dataset | SHA-256 |
  |---|---|
  | diabetes | `8ce821300ee15771505270563340dd7b5029a870a05509cf97bbbbfde7b79d04` |
  | heart | `b23eebb5435909e9ed3a5f56efb9cba8c9a05fe7aeebd1345c74d5fde9d58d13` |
  | kidney | `ea5cc55822d7a37021f489cd400ea27f226b0bcacb24416faa223e0977daeafc` |
  | brfss_diabetes | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` |
  | brfss_heart | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` |
  | brfss_kidney | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` |

- **[VERIFIED]** The compatibility test checked ordered feature schemas,
  classes, thresholds, and representative probabilities against recorded
  values in both Python environments. Feature counts were 8 (diabetes), 14
  (heart), 27 (kidney), and 15 for each BRFSS task. The BRFSS thresholds
  remained 0.23353865235848908, 0.19664839566370437, and
  0.11527058866416934 respectively.
- **[UNRESOLVED]** Three restricted legacy raw CSVs remain outside the
  accessible hash inventory; no alternate access was attempted.

## 14. Files Modified

**[VERIFIED]** Phase 2A additions/updates:

- `README.md`
- `SPEC.md`
- `docs/project/EXPERIMENT-VERSIONING.md` (pre-existing untracked documentation
  was updated)
- `docs/reports/PHASE-2A-IMPLEMENTATION-REPORT.md`
- `requirements-research.txt`
- `src/features/brfss_2024.py`
- `src/features/public_disease_benchmarks.py`
- `src/training/compare_brfss_models.py`
- `src/training/experiment_safety.py` (pre-existing Phase 1.6 helper extended)
- `src/training/run_experiment.py` (pre-existing Phase 1.6 runner integrated)
- `src/training/summarize_metrics.py`
- `src/training/validate_brfss_external.py`
- `tests/test_experiment_safety.py` (pre-existing test file extended)
- `tests/test_versioned_experiment.py`
- `tests/test_versioned_workflows.py`

**[VERIFIED]** Other pre-existing worktree edits and untracked Phase 1/1.5/1.6
files were retained; no unrelated files were reverted.

## 15. Unresolved Issues

- **[UNRESOLVED]** Direct legacy training/comparison commands retain historical
  output paths. Multi-dataset `compare_models`, the preprocessing notebook,
  and caller-selected inference output are not covered by versioned modes.
- **[UNRESOLVED]** A fresh research environment was certified only for
  Windows x86-64 CPython 3.14.0; the interpreter patch is not pinned in the
  requirements file. Other Python versions/platforms and wheel availability
  are unverified.
- **[UNRESOLVED]** Three legacy raw CSVs were policy-restricted, so their
  contents and hashes remain unknown.
- **[UNRESOLVED]** Versioned manifests cannot recover missing historical
  source provenance or splits. Interrupted execution and malicious
  concurrent filesystem changes are outside the guarantees.
- **[UNRESOLVED]** Synthetic fixtures verify routing and invariants, not
  performance, clinical validity, or behavior on a full new cohort.

## 16. Deferred Changes

- **[DOCUMENTED]** No model retraining on project data, candidate promotion,
  dataset/target changes, historical split changes, model-selection changes,
  threshold changes, calibration changes, report deletion, or broad refactor
  was performed.
- **[DOCUMENTED]** No full BRFSS comparison, external-year evaluation, or
  dataset preparation was executed.
- **[DEFERRED]** Extending reservation support to the legacy notebook,
  direct multi-dataset comparison, and inference output would require separate
  compatibility decisions and is not included in this phase.

## 17. Phase 2B Readiness Assessment

- **[INFERRED]** The scoped workflows are ready for a controlled future
  research run when supplied a fresh ID, a trusted existing output root, and
  approved source inputs. Existing serving artifacts are protected from these
  versioned runs.
- **[UNRESOLVED]** This is infrastructure readiness only. It is not approval
  to interpret results scientifically, evidence of model performance, or
  certification for platforms other than the tested environment.

## 18. Recommended Phase 2B Tasks

1. **[RECOMMENDED]** Obtain authorized raw-source access, codebooks, and
   dataset revision details; record provenance before any new model comparison.
2. **[RECOMMENDED]** Pre-register a narrow comparison question and validation
   protocol, then run only versioned workflows with fresh IDs and preserve
   their manifests.
3. **[RECOMMENDED]** Decide separately whether to add versioned output
   routing to notebook preprocessing, direct multi-dataset comparison, and
   inference output.
4. **[RECOMMENDED]** Treat newly produced metrics as research evidence only;
   do not promote candidate models or claim clinical utility without a
   separately approved evaluation.
