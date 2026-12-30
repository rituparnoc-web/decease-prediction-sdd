# Phase 2E protocol: BRFSS training-partition robustness (v1)

Protocol date: 2026-12-30. Register before any Phase 2E model fit. This is a
new development-only nested resampling experiment; it does not reopen or
rescore the historical validation or test partitions. The frozen feature
construction uses the same source-preparation path for both candidates;
prepared CSVs supply target-only labels and historical split reconstruction.

## A. Question and estimand

Across repeated, matched outer folds drawn only from each BRFSS task's
historical training partition, how stable are the archived unweighted
HistGradientBoosting (HGB) performance and threshold operating points for the
12-feature baseline versus the same model with `PERSDOC3`, `MEDCOST1`, and
`CHECKUP1` added?

The estimand is descriptive performance variability under the specified
training-only resampling and fitting procedure. It is not a population,
causal, clinical, external-validation, or significance estimand. Keep
diabetes, heart, and kidney as separate cross-sectional self-report tasks.

## B. Inputs, outcomes, and isolation

- Source: pinned BRFSS 2024 QuackRFSS parquet revision
  `4bfe403a04fea665db5b8495194d0f82471753dc`, SHA-256
  `652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6`.
- Inputs: the source parquet; target-only portions of the three prepared
  BRFSS task CSVs; saved training configurations and feature schemas; Phase 2D
  frozen protocol and audit output; source feature,
  comparison, split, HGB-pipeline, metric, threshold and run-safety code; and
  dependency manifests.
- Reconstruct each task's original 70/15/15 partition using target labels only
  and the saved stratified split seed. Verify the SHA-256 fingerprints of
  train, validation and test index sequences against `train_config.json`
  before fitting.
- The historical validation/test predictor rows are not model inputs, metric
  inputs or analysis observations. Reconstruct task row assignments from
  target-only values in the prepared CSV and source target column; verify all
  saved split fingerprints and the prepared/source target order. Then
  materialize source feature values only for historical training indexes.
  Do not report or score historical validation/test targets.
- Build both the 12-feature baseline and 15-feature extended profile from the
  same training-only source rows with `prepare_brfss_features`. Do not use
  feature values from the prepared baseline CSV in either candidate. This
  ensures identical row alignment and feature transformation in the paired
  contrast while preserving the original saved partition assignments.
- Use only the historical training partition for all outer and inner
  resampling. Exclude `_LLCPWT`; this is an unweighted respondent analysis,
  not full complex-survey inference. Do not select or promote a model.
- Target mappings, eligible codes and self-reported positive classes are
  fixed to the BRFSS source definitions recorded in Phase 2D.

## C. Matched nested resampling design

- Tasks: `brfss_diabetes`, `brfss_heart`, `brfss_kidney`, analyzed separately.
- Candidates: unweighted HGB with the 12 baseline features, and unweighted
  HGB with the same features plus the three access/checkup variables.
- Use `StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)` for each
  outer repeat, with seeds `42`, `101`, and `211`. Apply identical outer
  indices to both feature profiles within every task/repeat.
- For each outer training fold and candidate, generate inner out-of-fold
  probabilities with `StratifiedKFold(n_splits=2, shuffle=True,
  random_state=seed + 1000 + outer_fold_index)`. Select the F1 threshold on
  these inner out-of-fold probabilities, choosing the highest threshold among
  ties. Then fit one candidate on the complete outer training fold and
  evaluate once on the untouched outer fold.
- Reuse the historical HGB pipeline: median imputation for numeric fields;
  most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`)
  for categorical fields; `learning_rate=0.1`, `max_iter=150`,
  `max_leaf_nodes=15`, `l2_regularization=1.0`, `class_weight="balanced"`,
  early stopping enabled, and the repeat seed as `random_state`.
- Total planned fitting work: 3 tasks × 2 profiles × 3 repeats × 3 outer
  folds × (2 inner fits + 1 outer fit) = 162 fits. There is no hyperparameter
  search, calibration, or tuning outside the inner threshold procedure.
- For each outer fold, record AP, ROC-AUC, Brier, fixed-0.5 F1/precision/
  recall/specificity and confusion matrix, plus inner-selected threshold,
  outer-fold F1/precision/recall/specificity and confusion matrix at that
  threshold. Use label order `[0, 1]`; derive specificity from the confusion
  matrix.

## D. Summaries and interpretation

- Report fold-level results, the macro mean across three outer folds per
  repeat, and the range of those three repeat means. Compute paired
  15-feature-minus-12-feature deltas on matched folds and summarize them by
  repeat and range. Do not pool scores across fold-fitted models.
- Report the train-partition positive prevalence as the no-skill AP reference.
- Repeated folds overlap in training data and are not independent inferential
  units. Do not conduct naive t-tests, significance tests, or label repeat
  ranges as confidence intervals. No bootstrap is planned.
- Threshold-selection metrics are evaluated only on the outer fold; inner
  OOF outcomes choose the threshold. This does not eliminate all model
  selection optimism from the overall research process, which includes
  historical feature-group inspection.
- Do not aggregate performance across target cohorts or interpret access
  features causally. Keep the Phase 2D historical comparison distinct from
  these new training-only estimates.

## E. Run, outputs, and invalidation

1. Freeze this protocol digest in `MASTER-RESEARCH-STATE.json` before any
   model fitting.
2. Preflight target mappings, source/prepared hashes, class support for every
   planned outer/inner fit, feature alignment and split fingerprints without
   fitting.
3. Execute one fresh `VersionedRun` named
   `phase2e-brfss-training-robustness-v1` outside project data/models/reports/
   docs. Hash every input and output. Store fold/repeat metrics and audit
   metadata only; do not write into the original artifacts.
4. Report methods, per-task variability and paired feature deltas, counts,
   thresholds, hashes, warnings and limitations in a versioned report.
5. Invalidate the affected task if hashes, assignments, target alignment,
   outer/inner support, pairing, fit counts, or metrics are inconsistent.
   Never repair a failed analysis by inspecting or scoring historical
   validation/test rows.

## F. Acceptance criteria

- Frozen protocol digest precedes fitting.
- Prepared/source hashes and target definitions match the saved protocol.
- All three split fingerprints match saved configurations; historical
  validation/test feature values and metrics are not used.
- Every outer/inner fold has both classes; outer partitions pair exactly
  between 12- and 15-feature variants.
- Exactly 108 inner and 54 outer fits complete; preprocessing is fitted
  within each training fold; selected thresholds use inner OOF predictions.
- Fold metrics, repeat summaries, and paired deltas reconcile from saved
  outputs. All manifest input/output hashes and protected-artifact checks
  pass.
- Report makes no significance, causality, clinical, external, or
  complex-survey inference claim.

## G. Known limitations

Repeated stratified folds do not account for BRFSS complex sampling design or
unobserved respondent dependence. The random split and training-only
resampling do not establish geographic or temporal transportability. The
historical validation/test sets had previously been exposed in the earlier
comparison; this phase's nested results are not independent of that broader
research history.
