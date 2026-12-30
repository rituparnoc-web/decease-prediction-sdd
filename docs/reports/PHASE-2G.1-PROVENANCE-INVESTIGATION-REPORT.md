# Phase 2G.1: BRFSS 2023 artifact-provenance investigation

Date: 2026-12-30. Research-only; not a clinical or prospective evaluation.

Evidence labels: **[VERIFIED]** directly observed in this investigation;
**[DOCUMENTED]** recorded by an identified source; **[INFERRED]** interpretation
of evidence, not proof; **[UNRESOLVED]** not established. In particular,
current hashes and Git co-occurrence do not prove historical runtime identity.

## 1. Executive Summary

**[VERIFIED]** The first recorded local commits containing the archived BRFSS
2023 report also contain model, config, and schema files for all three tasks.
The committed model bytes equal today's model bytes; the committed JSON files
are semantically identical to the current files, with different raw SHA-256
values due to CRLF versus LF line endings. Neither commit records which bytes
were loaded when the report was generated. The report itself records no
model, config, or schema hashes. **[UNRESOLVED]** Exact historical runtime
identities remain unproven for all three tasks; Phase 2G remains
`PARTIALLY_COMPLETED`.

**[VERIFIED]** The current BRFSS 2023 source file, archived source digest, and
the public upstream LFS digest at the recorded pinned revision agree. This
verifies current source-byte identity with that upstream object; it does not
establish historical model identity or independently prove runtime input use.

**[VERIFIED]** Future versioned external evaluations now capture thresholds,
families, feature orders, evaluation configuration, and input hashes before
scoring; they check input hashes and reconcile report provenance against that
plan. Unknown source revisions are not assigned from an arbitrary filename.
No historical scoring, model fitting, artifact replacement, or report rewrite
was performed.

## 2. Investigation Scope

Inspected the requested project documentation, BRFSS evaluator, comparison,
experiment and inference code, BRFSS and versioning tests, current configs,
schemas, archived reports, current trusted model metadata, accessible session
audit manifests, repository refs and history, and public upstream source
metadata. No historical evaluation was rerun. Automated suite tests include synthetic
temporary model fits; none retrained a saved research model.

## 3. Baseline Repository State

- **[VERIFIED]** HEAD `98035b77d1c41f1731c0882c4193b9205da66d97`;
  `git status --short --branch --untracked-files=all` showed clean
  `main...origin/main`. This report did not exist.
- **[VERIFIED]** Baseline focused tests: `38 passed, 1 skipped in 13.29s`.
- **[VERIFIED]** Windows x86-64, CPython 3.14.3; NumPy 2.4.6, pandas 3.0.3,
  scikit-learn 1.9.0, joblib 1.5.3, pyarrow 25.0.1, pytest 8.3.3.
- **[VERIFIED]** Baseline SHA-256 inventory covered 157 accessible files under
  `data/external`, `data/processed`, `models`, `reports`, `notebooks`, and
  existing `docs/reports`. The session-only baseline is
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2g1-protected-baseline.json`.
  The organization-restricted legacy raw CSVs were excluded and not accessed
  by another route.

## 4. Historical Evidence Inventory

| Evidence path or record | Revision / time and type | Identity claim and relationship | Assessment |
|---|---|---|---|
| [Archived JSON](../../reports/brfss-2023-external-validation.json) | First recorded in Git commit `54d41fdbc9ce45a282999f00b631484aaf99b3f8` at 2026-12-30T00:30:07+05:30; also in `b75e9a21d87d55bdf6d781adf7615fcca668a441`, committer time 00:43:30+05:30 | Records per-task family, filename and threshold, source revision and SHA-256; no `model_sha256`, `train_config_sha256`, or `feature_schema_sha256`. | **[VERIFIED]** Contemporaneously committed with artifacts; no independently recorded loaded-artifact identity. Commit time is not a recorded execution time. |
| [Archived Markdown](brfss-2023-external-validation.md) | Same first two local commits | Describes historical cross-year evaluation and source digest, not loaded model/config/schema hashes. | **[VERIFIED]** Corroborates reported context, not exact runtime bytes. |
| `models/brfss_{diabetes,heart,kidney}/selected_pipeline.joblib`, `train_config.json`, `feature_schema.json` | First local commits above; same relevant Git-tree contents in both | Exact committed model hashes equal current model hashes; committed config/schema hashes are listed below. | **[VERIFIED]** These files existed together in the Git snapshots. **[UNRESOLVED]** Co-commitment does not establish that the earlier evaluation loaded them. |
| `src/training/validate_brfss_external.py` at `b75e9a2` | Original committed evaluator | Hashes source and reads model/config/schema by configured names, but did not record their hashes. It hardcoded source revision. | **[VERIFIED]** Describes a possible execution path, not a contemporaneous execution log or proof of its exact inputs. |
| [BRFSS comparison JSON](../../reports/brfss-model-comparison.json) and current task configs/schemas | Existing saved selection metadata | Record family, selection, threshold, features and input/split fingerprints. | **[DOCUMENTED]** Contextual selection evidence, not an external-evaluation manifest linking exact files to the historical predictions. |
| `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2g-brfss-calibration-threshold-audit-v2\manifest.final.json` | Later Phase 2G audit | Records hashes of files as seen by the later audit and the archived JSON. Manifest SHA-256 `6c2d967358d3382e59c4f670b06af819e9746b7ae70862bd07cb1e584bdd05fb`. | **[VERIFIED]** Useful later-state inventory, not contemporaneous evidence of the original evaluation's loaded bytes. |
| Git local branches, refs, reflog, and GitHub Actions run listing | Local history inspected; `gh run list --repo rituparnoc-web/decease-prediction-sdd --limit 30` returned `[]` | Reflog exposed `54d41fd`, followed by `b75e9a2`; relevant report and artifact tree entries did not change between them. | **[UNRESOLVED]** No original execution manifest or log was found in the records inspected. Absence in these records is not proof that no other authorized record exists. |

**[VERIFIED]** For the earliest committed JSON report, raw Git-object SHA-256
is `24798db2f8b6664eda9d352f1019f758f17c02c53f759213ab28ebe731dd625a`;
the current checkout report has SHA-256
`b6d1ed566c1be092221d66aa125dfe83946fc4e8fef6c3daf0a1d3785a275a02`.
Their parsed JSON and LF-normalized bytes match. This line-ending distinction
also applies to the config/schema files in sections 5-7.

## 5. BRFSS Diabetes Artifact Lineage

- **[DOCUMENTED]** The archived record names
  `hist_gradient_boosting_access_features_sigmoid_calibrated`,
  `selected_pipeline.joblib`, and threshold `0.23353865235848908`; it does not
  explicitly name or hash a config/schema.
- **[VERIFIED]** The original committed evaluator reads
  `models/brfss_diabetes/train_config.json` and `feature_schema.json` and
  resolves the model from the config. This path describes the committed code,
  not proof that those files were loaded in the original run.
- **[VERIFIED]** Earliest Git snapshot model SHA-256
  `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375`;
  config raw Git-object SHA-256
  `a9fbd53a99083d348da1a8886dc635c7845c17834f4102a21a192af414963a49`;
  schema raw Git-object SHA-256
  `7e6630a18bf215f5c8f15cab32c8316d1d0ee1bf1bdd52a9b9f356984468867a`.
  These are snapshot identities, not contemporaneous runtime hashes.
- **[INFERRED]** Matching family, threshold, names, and co-committed files
  partially support continuity; **[UNRESOLVED]** exact loaded bytes.

## 6. BRFSS Heart Artifact Lineage

- **[DOCUMENTED]** The archive names the same family and
  `selected_pipeline.joblib`, threshold `0.19664839566370437`, and omits the
  three artifact hashes.
- **[VERIFIED]** The original code reads the corresponding
  `models/brfss_heart/train_config.json` and `feature_schema.json`, but the
  archived report does not name or hash these input files.
- **[VERIFIED]** Earliest Git snapshot model SHA-256
  `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046`;
  config raw Git-object SHA-256
  `beaaa56129d735c597c07166cd08757385e1c373d1fa5fbedbd3bfb00f7fce20`;
  schema raw Git-object SHA-256
  `7e6630a18bf215f5c8f15cab32c8316d1d0ee1bf1bdd52a9b9f356984468867a`.
  These are snapshot identities, not runtime hashes.
- **[INFERRED]** Co-committed matching metadata partially supports continuity;
  **[UNRESOLVED]** exact loaded bytes.

## 7. BRFSS Kidney Artifact Lineage

- **[DOCUMENTED]** The archive names the same family and
  `selected_pipeline.joblib`, threshold `0.11527058866416934`, and omits the
  three artifact hashes.
- **[VERIFIED]** The original code reads the corresponding
  `models/brfss_kidney/train_config.json` and `feature_schema.json`, but the
  archived report does not name or hash these input files.
- **[VERIFIED]** Earliest Git snapshot model SHA-256
  `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf`;
  config raw Git-object SHA-256
  `13d97dd90a1c1e8a64147ed42350964201cab803469f6a12515a42bf3bd04db3`;
  schema raw Git-object SHA-256
  `7e6630a18bf215f5c8f15cab32c8316d1d0ee1bf1bdd52a9b9f356984468867a`.
  These are snapshot identities, not runtime hashes.
- **[INFERRED]** Co-committed matching metadata partially supports continuity;
  **[UNRESOLVED]** exact loaded bytes.

All three archived task records share source revision and checksum in section
9; that source identity is not a substitute for any of the nine model/config/
schema runtime identities.

## 8. Current Artifact Fingerprints

**[VERIFIED - CURRENT ONLY]** Paths are `models/<task>/selected_pipeline.joblib`,
`models/<task>/train_config.json`, and `models/<task>/feature_schema.json`.
Hashes below describe current checkout bytes, not historical loaded bytes.

| Task | Current model SHA-256 | Current config SHA-256 | Current schema SHA-256 |
|---|---|---|---|
| `brfss_diabetes` | `58a407d3c6f4acd83165d31aa81448654a8e3b4e69f4a6bdbb1e4e7737750375` | `de1dc163da06d8d1e7d06681c49bea06a22dc5bdc1846908c62a2555455f0952` | `b4f6bdaabac90655421b7982a1154ba5d783c4adc9ccd6a7c9574d6e2776b588` |
| `brfss_heart` | `9e9a290f58dce95bbb9ab63d9e8a2bacc66f94c7c309949809ab27b7623b8046` | `1b90a7fa59f3ee670ca293d5e0f1335006b824b40e4cec39538116d7a3eba7d7` | `b4f6bdaabac90655421b7982a1154ba5d783c4adc9ccd6a7c9574d6e2776b588` |
| `brfss_kidney` | `b1ba13a81260db92875f21721f849cb709cc9b987e3c84fbf8ab6fba3ee516cf` | `feeb9a124812b534a25a7d3fd9b6157bd5f9d21a5550b49c87c54e256b556d1b` | `b4f6bdaabac90655421b7982a1154ba5d783c4adc9ccd6a7c9574d6e2776b588` |

**[VERIFIED]** Current configs record the thresholds in sections 5-7 and
`hist_gradient_boosting_access_features_sigmoid_calibrated` for each task.
All three current models load as `CalibratedClassifierCV`, have classes
`[0, 1]`, and their ordered `feature_names_in_` match both current schema
`feature_columns` and config `selected_features` (15 features). Current
inference resolves the configured serving filename and applies the saved
selected threshold. The saved calibration metadata specifies sigmoid, three
training-only CV folds, and promotion by validation Brier.

**[VERIFIED]** Current prepared 2024 input hashes equal saved config values:

| Task | Prepared input SHA-256 | Train / validation / test index SHA-256 |
|---|---|---|
| Diabetes | `8f1eff87c7d48baa70046451e2109af79aecf298642ffc4c0cb995c997b5e247` | `17a610296c79a7bac449df6a51331b2c90adcb136ed8a607c7955c5db485716b` / `b0c2567829c3b5dcee4dff52c9ef810af2a323741247204959bb675ab2e6042b` / `d709f51555ca7b99e700ab9094b590e5ce225668977d3643aff84e8dd474003a` |
| Heart | `ba3636c1973381d12e115cfb3dcff834023883cf3c73190a3cab330f56dd1133` | `d0092ad2dd2fe4bc36108111c4675ed9bb7b0c432b81b7abfdda0577fdd3fb5a` / `3f44660c8aef01625d742444fc89d781c7e46190e07eb5daca0914c00c554f6a` / `56c9f29686ad197094d32d1d7183b0c3ad2c19623739f0785d93fb5e99ead853` |
| Kidney | `c203a56aa8c5c03153be0a0ecb34c11cb4217ee7285d02e5cbec424886c7698c` | `70e8af9103b9ae16a1e35df1a236e1370fca720d5dd45a3da64365c8d3e4f37c` / `d00b14a0fab0fdc0a9daf1c478d8e12bbf2d27352b59164ee5d267a58f1d81d4` / `aa1fa89d2a439d0b15e09fff77cef8d2aae388d71fbdb59dad31a5baba803740` |

Split values above are recorded fingerprints, not recomputed in this phase.
The saved split settings use seed 42 and 70/15/15 proportions. No model was
reserialized.

## 9. BRFSS 2023 Source Verification

- **[DOCUMENTED]** Archived source revision:
  `hesscl/quackrfss@4bfe403a04fea665db5b8495194d0f82471753dc`.
- **[DOCUMENTED]** Archived source checksum:
  `078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1`.
- **[VERIFIED]** Current `data/external/brfss_2023.parquet` has that SHA-256.
- **[VERIFIED]** The public upstream
  [pinned revision metadata](https://huggingface.co/api/datasets/hesscl/quackrfss/tree/4bfe403a04fea665db5b8495194d0f82471753dc/data?recursive=false)
  identifies `data/BRFSS_2023.parquet`, size 34,947,375 bytes, with Git LFS
  SHA-256 `078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1`.
  This independently supplies the expected digest; the file was not downloaded.
- **[VERIFIED]** The current file matches both the archived digest and pinned
  upstream object digest. The pre-change evaluator did not enforce an expected
  checksum and labeled arbitrary input with the pinned revision; the new
  evaluator labels that revision only on a digest match. A nonmatching source
  remains usable but has unknown revision.
- **[UNRESOLVED]** This source-byte match does not prove which model artifacts
  were used, or independently record the historical execution's complete
  input set.

## 10. Provenance Gap Classification

| Task | Classification | Reason |
|---|---|---|
| `brfss_diabetes` | **B: PARTIALLY SUPPORTED BUT NOT PROVEN** | Same-snapshot artifacts and matching metadata exist, but no runtime hashes or independent execution record. |
| `brfss_heart` | **B: PARTIALLY SUPPORTED BUT NOT PROVEN** | Same evidence boundary; historical loaded bytes are unverified. |
| `brfss_kidney` | **B: PARTIALLY SUPPORTED BUT NOT PROVEN** | Same evidence boundary; historical loaded bytes are unverified. |

No evidence proves a historical artifact mismatch either. The unsupported
claim is exact identity, not the mere existence of a report or current files.
Preserve the Phase 2G failed provenance gate.

## 11. Future Evaluation Safeguards

**[VERIFIED]** The existing `VersionedRun` captures planned input paths and
hashes, Python/dependency versions, execution arguments, experiment ID,
output paths/hashes, and planned/completed/failed status. External evaluation
now additionally records pre-scoring per-task model family, threshold,
feature order, and evaluation configuration. It checks all planned inputs
before and after scoring and before finalization; it rejects missing or
mismatching report hashes, source identity, family, model filename, threshold,
feature order, task set, or evaluation configuration. Failures are written to
the final manifest where possible. Versioned runs reject missing or invalid
selected threshold, missing family, and missing schema before reservation.

**[VERIFIED]** No separate prepared external file is used: cohorts are
created in memory from the hashed external source. The manifest marks
`prepared_input_checksum` not applicable, rather than inventing a hash.
The unversioned CLI preserves its legacy threshold fallback and lacks the
versioned manifest and immutability checks.

**[UNRESOLVED]** These are before/after checks, not immutable snapshots: an
input modified and restored between checks can escape detection. Process
termination or write errors can prevent final-manifest creation. Source
revision is tied to a known byte digest, not proof of chain of custody or
historical execution. Use trusted, access-controlled input/output directories.

## 12. Code Changes

- [validate_brfss_external.py](../../src/training/validate_brfss_external.py):
  digest-bound source revision; per-task feature order in future report JSON;
  planned provenance and thresholds; validation and consistency checks.
  Evaluation metrics and historical reports are unchanged.
- [EXPERIMENT-VERSIONING.md](../project/EXPERIMENT-VERSIONING.md),
  [README.md](../../README.md), and [SPEC.md](../../SPEC.md): document the
  behavior, unknown source revision, and limits.

## 13. Tests Added or Updated

[test_versioned_workflows.py](../../tests/test_versioned_workflows.py)
checks synthetic source and model/config/schema hashes against planned,
report, and final manifest; thresholds, schema ordering and output hashes;
missing or mismatched provenance; changed source/model/config/schema; failed
manifest details; unknown revision; and missing or invalid frozen metadata.
The existing historical audit remains unchanged and is not supplied with
current hashes as a substitute for absent historical hashes.

## 14. Verification Results

| Command | Actual result |
|---|---|
| Baseline focused test run (exact selector not retained) | 38 passed, 1 skipped in 13.29s. |
| `.\.venv\Scripts\python.exe -m pytest -q tests\test_versioned_workflows.py tests\test_brfss_calibration_audit.py tests\test_serving_compatibility.py` | 42 passed in 21.77s. |
| `.\.venv\Scripts\python.exe -m pytest -q` | 124 passed, 1 skipped in 44.64s. |
| `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_serving_compatibility.py -v` | 1 test passed, including six saved-model subtests, in 3.801s. |
| `.\.venv\Scripts\ruff.exe check src\training\validate_brfss_external.py tests\test_versioned_workflows.py --output-format concise` | Exit 1: seven findings. Comparing `git show HEAD:<path>` via Ruff found the same five evaluator and two test-file findings already present at baseline. |
| `git --no-pager diff --check` | No whitespace errors in the tracked diff. |

Pylance LSP initialization failed with a local transport error; no fresh
Pylance diagnostic result is claimed. No dependency was installed.

## 15. Protected Artifact Integrity

**[VERIFIED]** All 157 baseline accessible files matched their saved SHA-256
values; no baseline protected file was missing or changed. The only new file
in the inventoried directories is this report under `docs/reports`, not an
overwrite. The three
organization-restricted legacy raw CSVs were excluded; their bytes and
integrity were not independently checked. No source was downloaded, no
existing model was changed, and no archived report was rewritten.

## 16. Files Modified

- `src/training/validate_brfss_external.py`
- `tests/test_versioned_workflows.py`
- `docs/project/EXPERIMENT-VERSIONING.md`
- `README.md`
- `SPEC.md`
- `docs/reports/PHASE-2G.1-PROVENANCE-INVESTIGATION-REPORT.md` (new)

No commit or push was made.

## 17. Unresolved Issues

- Historical model/config/schema identities and original execution command,
  environment, and load-time file bytes lack independently linked evidence.
- The archived cross-year report has been exposed; it is not a fresh
  independent evaluation. Same-snapshot Git data and later audits do not
  repair that exposure or prove runtime identity.
- Hash checking cannot establish input stability between checks or identify a
  historical file that was never fingerprinted.
- The project remains exploratory and does not establish clinical utility,
  future disease prediction, or full complex-survey-design inference.

## 18. Deferred Changes

No full cross-year run, retraining, recalibration, threshold retuning, model
promotion, data modification, historical report update, source download, or
new experiment-tracking framework was introduced.

## 19. Research Readiness Implications

**[INFERRED]** The source verification and co-committed artifacts strengthen
the documentary lineage but do not close the Phase 2G artifact identity gate.
Future versioned evaluation has stronger evidence capture, not retrospective
proof. Cross-year BRFSS is historical, cross-sectional self-report evidence,
not prospective validation; respondent-weighted metrics do not provide full
survey-design variance.

## 20. Recommended Next Steps

1. Seek an authorized contemporaneous execution manifest, signed log, backup,
   or artifact inventory that explicitly binds each model/config/schema digest
   to this specific archived 2023 evaluation. Do not infer identity or rescore
   to fill missing history.
2. If separately approved, freeze an independent cross-year protocol with
   exact source and model/config/schema SHA-256s, ordered features, thresholds,
   selection provenance, evaluation metrics, environment, command, and
   isolated fresh outputs. Require no retraining, recalibration, or threshold
   retuning, check provenance and input stability, and report historical
   exposure and survey limitations. Do not execute it automatically or
   present a future run as proof of the earlier run.
3. Keep Phase 2G `PARTIALLY_COMPLETED` unless adequate contemporaneous evidence
   resolves the specific artifact-identity gate.
