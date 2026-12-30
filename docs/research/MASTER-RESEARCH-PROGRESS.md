# Master research progress

Updated 2026-12-30. This file plus
[machine-readable state](MASTER-RESEARCH-STATE.json) is the persistent
checkpoint; do not rely on chat history to resume.

## Baseline and Phase 2B verification

| Item | Result |
|---|---|
| Git revision | `5ce9535b0e81c39fd68c6b127ed66321367ec949`; unchanged at baseline review. |
| Pre-existing worktree changes | Modified: `HISTORY.md`, `README.md`, `SPEC.md`, public benchmark docs, problem statement, BRFSS/public feature code, training/comparison code, and existing tests. Untracked: Phase 1-2B docs/research, requirements locks, experiment/versioning modules/tests, and provenance docs. The complete listing is in the recorded baseline command output; preserve every entry. |
| Full tests | `.venv`: baseline `74 passed, 1 skipped in 34.07s`; after Phase 2C, `77 passed, 1 skipped in 46.92s`; final after Phases 2F-2H `93 passed, 1 skipped in 44.59s`. |
| Research runtime | Windows x86-64 CPython 3.14.0; NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, XGBoost 3.2.0. Existing `.venv` is CPython 3.14.3. |
| Inference compatibility | `python -m unittest discover -s tests -p test_serving_compatibility.py -v`: 1 test passed, 6 saved-model subtests; `pip check`: `No broken requirements found.` |
| Phase 2B | `COMPLETED`, not rerun. Frozen protocol digest `e13ce285a7471cbb2447f50dd8c869b9e91b103b4013bc48ee4387fb205f59e1`; run `phase2b-ilpd-v1`, final manifest digest `5d25f6948341228e595c0543e26e679bf2aac9251b681b3970854a3f0529d419`. Independently rechecked 13 input hashes, 11 output hashes, protocol bytes, 583 unique row assignments, and zero profile-group overlap. Test was not rescored. |
| Phase 2B dataset/evaluation | Prepared ILPD SHA-256 `18d70bde22b2a33c130c52630d6ead72e1da9dea5fb5608fe3f81d2e2318e190`; source SHA-256 `60e18fbfe7f84daf58c178ea280ba5fe8db7e2507aabce01b57425b3b822cf0b`. Logistic Regression was frozen as winner. Saved test specificity is `0.0800` (2 true negatives, 23 false positives, 1 false negative, 62 true positives), a critical threshold lesson. Historical and new evaluation sets are not causally comparable. |
| Protected data | The earlier Phase 2B inventory recorded accessible-file hashes; 161/163 baseline files unchanged, two intended guidance-document updates, no deletions. Three restricted legacy raw CSVs were excluded and must not be accessed by alternate means. Verify all accessible protected hashes again before finalizing each phase. |
| Experiment roots | Project has no experiment output directory in its root. Versioned runs are kept under the session `files` directory. Existing `phase2b-ilpd-v1` is historical/frozen. |

Phase 2B report: [docs/reports/PHASE-2B-LIVER-EVALUATION-REPORT.md](../reports/PHASE-2B-LIVER-EVALUATION-REPORT.md).
Protocol: [docs/research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md](PHASE-2B-LIVER-EVALUATION-PROTOCOL.md).
Run root: `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2b-ilpd-v1`.

## Phase matrix

| Phase | Status | Protocol / experiment | Gate | Current evidence or blocker |
|---|---|---|---|---|
| 2B | `COMPLETED` | Frozen Phase 2B protocol; `phase2b-ilpd-v1` | `PASS` | Verified from saved artifacts only; never rescore test. |
| 2C | `COMPLETED` | Frozen protocol SHA-256 `c4932ff216b107401094d5e028701efd68d4d06b37022e3b9b2c23b3f092b7cd`; run `phase2c-parkinsons-v1`; final manifest SHA-256 `4a78b45b674b972cdf0454b59d73d2b91f8b286c6a21caf8540d123319bb6b97` | `PASS` with documented manifest-count correction | Source/prepared match, 45 fold pipelines replayed, all populated fold metrics match, 14/14 input and 56/56 output hashes pass. Training-only grouped CV; held-out historical validation/test were not newly evaluated. No participant-level claim; specificity remains low. |
| 2D | `COMPLETED` | Frozen retrospective-audit protocol SHA-256 `f379f3bf492b53680eb00faf0ed6c4ae20a991e88ae4e53a31d32caa27001a52`; run `phase2d-brfss-feature-ablation-audit-v1`; final manifest SHA-256 `20977c1bb21a928d80f42785f65151ee3f375dccc90df5bc3087b23ee08ca2b7` | `PASS` | 32/32 inputs and the audit JSON output hash verified. Exact archived AP/ROC-AUC/Brier/fixed-threshold results and deltas reconciled for three separate targets. No fitting, prediction, scoring, or held-out row access. Report records trade-offs and survey/self-report limits. |
| 2E | `COMPLETED` | Frozen protocol SHA-256 `032aa2c0ab31fdc6eaf5917763686edf46f8e67aa3989e26d5ec09570b20df60`; run `phase2e-brfss-training-robustness-v1`; final manifest SHA-256 `d289747ef4783e86fd22fda5d9ccfb2152e507b41ce132cc0813260b16f93dc8` | `PASS` | 22/22 inputs and result output verified. 162 nested fits on historical training partitions only. Paired 12/15 HGB AP, ROC-AUC, Brier and operating-point results reconcile; no historical validation/test feature scoring. |
| 2F | `COMPLETED` | Frozen v2 protocol SHA-256 `12bd7d72a6856d9cea0b510ac7fd1f5143509df5a95bb7fdb1b52c15b18ce130`; run `phase2f-parkinsons-explanation-stability-v2`; manifest SHA-256 `cd6cccc3a2dee2b113e9ae8e61db58cf848538916d2f77d2a8c5e38118291c63` | `PASS` | Verified 28/28 input and 5/5 output hashes; replayed all 18 fold predictions/AP; 7,920 individual and 1,800 grouped AP permutation evaluations; no fitting or historical validation/test scoring. |
| 2G | `PARTIALLY_COMPLETED` | Frozen v2 audit protocol SHA-256 `da74621e0ff0ae71c0673a3126413af0b6cd0da62b82d48d4582d8b2ff0625b5`; run `phase2g-brfss-calibration-threshold-audit-v2`; manifest SHA-256 `6c2d967358d3382e59c4f670b06af819e9746b7ae70862bd07cb1e584bdd05fb` | `PARTIAL` | Reconciled 21/21 inputs, 2/2 outputs, thresholds, Brier, subgroup, missingness and cross-year aggregate arithmetic without scoring. Archived 2023 JSON omits model/config/schema hashes, so exact evaluated-artifact identity cannot be verified. |
| 2H | `COMPLETED` | [Comparative synthesis and risk register](../reports/PHASE-2H-COMPARATIVE-RESEARCH-SYNTHESIS.md); SHA-256 `f5f382587d92080b8425dec67f6e378ecd840cad7f30b3392635f3d9f5e1651d` | `PASS` | Frozen Phase 2B-2G evidence consolidated without rescoring or cross-task ranking. Phase 2G remains partial because 2023 artifact hashes were not recorded. |

## Phase 2C research facts and design decision

- Official UCI documentation says 31 people and 195 voice recordings; the
  metadata header also says 197 instances. Archive 174, DOI `10.24432/C59C74`,
  source file `parkinsons.data`, CC BY 4.0 as stated by UCI.
- The source zip SHA-256 is
  `9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab`;
  prepared CSV SHA-256 is
  `1cb44608bb398b897d2b2891017262199a37e9e6a510a30977b356cae1a8e3a5`.
- Current preparation removes the last underscore-delimited name token and
  calls the remainder `subject_id`. All 195 names have a final numeric suffix;
  that operation gives 32 groups: 24 positive / 8 negative groups, with 147 /
  48 recordings, no group-label conflict, 29 groups of six and 3 of seven.
  These IDs are parsed recording prefixes, not verified people; no mapping
  correction is justified.
- Existing split is 132/30/33 recordings across 22/5/5 prefixes. Training has
  102 positive / 30 negative rows across 17 / 5 prefixes. Validation has
  24 / 6 rows across 4 / 1 prefixes. Test has 21 / 12 rows across 3 / 2
  prefixes; historical all-candidate test exposure already occurred and its
  selected threshold predicted every test record positive (specificity zero).
- Phase 2C kept the historical 30-record validation and 33-record test
  untouched by new fitting/scoring and uses only the 132-row historical
  training set for repeated nested group CV. Assignment reconstruction reads
  the prepared table to reproduce historical indices; these rows are not
  evaluated. This is intentionally not an independent test and all data
  originate from the same small UCI file.
- Models: existing Logistic Regression, Random Forest, XGBoost, Linear SVM,
  and MLP builders. All run on the same features/rows; `subject_id` is only a
  split key. Fit/fold-local preprocessing, training-only Logistic C tuning,
  training-only OOF thresholds, raw SVM decision margins, no candidate
  promotion. It used macro-fold metrics (not pooled scores across fold models)
  and group bootstrap intervals conditional on cross-fitted predictions.
- Phase 2C report: [PHASE-2C-PARKINSONS-EVALUATION-REPORT.md](../reports/PHASE-2C-PARKINSONS-EVALUATION-REPORT.md).
  The final manifest's custom `inner_fit_fold_count` overstates actual nested
  fits (450 vs source-recounted 180 inner + 45 outer/refit); the immutable
  manifest was preserved and the report records the correction. MLP fit and
  Matplotlib deprecation warnings are explicitly reported.

## Phase 2D completed retrospective audit

- The audit protocol is frozen at
  `f379f3bf492b53680eb00faf0ed6c4ae20a991e88ae4e53a31d32caa27001a52`.
- This is a retrospective audit: original validation/test metrics were
  already exposed in the historical BRFSS comparison. Phase 2D adds no new
  fits, predictions, calibration, thresholds or test scores.
- Primary contrast is archived unweighted `hist_gradient_boosting` (12
  baseline features) versus `hist_gradient_boosting_access_features` (same
  HGB settings plus `PERSDOC3`, `MEDCOST1`, `CHECKUP1`) on the same saved task
  partitions. The shared comparison path reuses one split and checks that the
  expanded cohort labels align to the same indexes. Saved configurations carry
  the train/validation/test fingerprints; model candidates expose their
  fitted 12/15 feature names and matching HGB settings.
- Across each task, the 15-feature archive has higher AP and ROC-AUC and lower
  Brier score on validation and historical test; operating-point tradeoffs
  remain, including lower specificity at validation-F1-selected thresholds.
  These are archival descriptive contrasts, not fresh test evidence or
  uncertainty estimates. Logistic 12-feature and respondent-weighted 15-feature
  HGB remain separate comparators.
- Report:
  [PHASE-2D-BRFSS-FEATURE-ABLATION-AUDIT-REPORT.md](../reports/PHASE-2D-BRFSS-FEATURE-ABLATION-AUDIT-REPORT.md).
  Run directory:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2d-brfss-feature-ablation-audit-v1`.
  The manifest and JSON hashes are recorded in the report and state file.

## Phase 2E completed nested training-only robustness

- The training-only repeated nested resampling protocol is frozen at
  `032aa2c0ab31fdc6eaf5917763686edf46f8e67aa3989e26d5ec09570b20df60`.
- It evaluates the matched 12/15-feature unweighted HGB contrast separately
  in the historical training partition of each BRFSS task: three repeat
  seeds, three stratified outer folds, and two inner folds for threshold
  selection, for 162 planned fits.
- The target-only historical split reconstruction matched all three saved
  partition fingerprints per task. Feature values were materialized only for
  original training indexes. Both feature profiles used the same
  source-preparation function; historical validation/test were not scoring
  sets in Phase 2E.
- Preflight passed for all three tasks. Historical training rows/class counts:
  diabetes 309,353 (263,287 negative / 46,066 positive); heart 316,724
  (287,087 / 29,637); kidney 318,983 (302,357 / 16,626). Each task passed
  9 outer and 18 inner class-support checks. All 162 planned fits completed;
  no historical validation/test predictor rows entered modeling/scoring.
- Across each task, the 15-feature profile improved AP, ROC-AUC and Brier
  consistently across the three repeat means. Fixed-0.5 F1 and specificity
  also improved in all repeats, while inner-selected threshold specificity
  was less consistent for diabetes and kidney. Fold-level metrics/confusions,
  repeat-by-repeat values, threshold stability, and all deltas are in the
  versioned JSON.
- Report:
  [PHASE-2E-BRFSS-TRAINING-ROBUSTNESS-REPORT.md](../reports/PHASE-2E-BRFSS-TRAINING-ROBUSTNESS-REPORT.md).
  Run directory:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2e-brfss-training-robustness-v1`.

## Phase 2F completed training-fold explanations

- The explanation protocol is frozen at
  `12bd7d72a6856d9cea0b510ac7fd1f5143509df5a95bb7fdb1b52c15b18ce130`
  (v2). Phase 2C's saved Logistic Regression and Random Forest pipelines
  were reused across nine grouped outer folds each; no new model fits or
  historical validation/test scoring occurred.
- All 28 run inputs and five output hashes passed. Across all 18 model-folds,
  row/target identities and AP matched exactly; probabilities differed from
  saved CSV values by no more than `1.1102230246251565e-16`, within the
  registered `2e-16` floating-point tolerance.
- The shimmer family had the largest grouped-permutation AP drop in both
  models and was positive in all nine folds. Individual-feature and
  coefficient stability varies; see the report for the complete limitations
  and fold-level results.
- Report:
  [PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-REPORT.md](../reports/PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-REPORT.md).
- Run directory:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2f-parkinsons-explanation-stability-v2`.

## Phase 2G completed with an external-artifact provenance gap

- The read-only audit protocol is frozen at
  `da74621e0ff0ae71c0673a3126413af0b6cd0da62b82d48d4582d8b2ff0625b5`.
- The v2 audit verified all 21 inputs and both outputs, checked 2024
  calibration/Brier and threshold consistency, reconciled subgroup and
  missingness arithmetic, and validated the archived 2023 bins and
  weighted/unweighted operating summaries. No model was loaded, no row-level
  data accessed, and no fit or score run.
- Archived 2023 task JSON contains model family, filename and frozen
  threshold but omits hashes for the model, train config, and feature schema.
  The current config family/threshold matches, but the exact historical
  evaluated artifacts cannot be established. This is a failed audit check,
  not a reason to rescore; Phase 2G remains `PARTIALLY_COMPLETED`.
- The 2024 comparison Markdown has a narrative-only difference from the
  current renderer; all 64 numeric lines reconcile. The 2023 Markdown exactly
  matches its archived JSON renderer.
- Report:
  [PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-REPORT.md](../reports/PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-REPORT.md).
- Run directory:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2g-brfss-calibration-threshold-audit-v2`.

## Phase 2H completed comparative synthesis

- The final report is
  [PHASE-2H-COMPARATIVE-RESEARCH-SYNTHESIS.md](../reports/PHASE-2H-COMPARATIVE-RESEARCH-SYNTHESIS.md),
  SHA-256 `f5f382587d92080b8425dec67f6e378ecd840cad7f30b3392635f3d9f5e1651d`.
  It summarizes the evidence by study, separates archived from new
  training/holdout evidence, records twelve unresolved risks and future
  gates, and explicitly retains Phase 2G's partial status.
- Final validation: `.venv` full suite `93 passed, 1 skipped in 44.59s`;
  Pylance diagnostics were empty for both new Python modules and their tests;
  `git --no-pager diff --check` passed.
- Independent final artifact check: all six Phase 2B-2G final-manifest
  digests and protocol digests matched the state record; all 76 output
  artifact hashes matched their manifests. Phase-specific input-hash audits
  remain recorded in their respective reports and manifests.
- Phase 2G's report SHA-256 is
  `53aafba4c3a408e46f73f32c3ab5b7db1b3aac76f917327cb94c92418af3fd8d`,
  matching the machine-readable state. The missing 2023 artifact hashes
  remain unresolved; no inference or rescoring was used to close that gate.

## Research sequence status

Phases 2B-2H are recorded in the machine-readable state. Phase 2H is
complete; Phase 2G's audit work is complete but its scientific gate remains
partial. Any later research should begin with a new, explicit protocol and
must preserve all previous reports, outputs, and historical test results.

## Reproducibility boundaries

This checkout has pre-existing uncommitted changes. Do not clean, stage,
commit, or push them. The previous status snapshot is the baseline; append
intentional new phase files/changes without reverting any other entry. The
three storage-policy-restricted legacy raw CSVs are excluded from all hashing
and data scans. No project dataset, serving artifact, historical report, or
existing comparison candidate is an output target for new experiments.
