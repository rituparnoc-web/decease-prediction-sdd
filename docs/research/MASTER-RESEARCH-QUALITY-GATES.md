# Master research quality gates

Status values use the master progress tracker: `NOT_STARTED`, `IN_PROGRESS`,
`COMPLETED`, `PARTIALLY_COMPLETED`, `BLOCKED`, `FAILED`, or `DEFERRED`.
A phase is `COMPLETED` only when all applicable gates pass and its report,
protocol, results, manifest, and unresolved limitations agree.

## Gates for every experimental phase

| Gate | Required evidence | Fail/stop condition |
|---|---|---|
| G1: Pre-registration | Dated protocol, frozen digest, method and acceptance criteria written before model fitting or new test inspection. | No protocol digest, post-result method change, or outcome-driven retries. |
| G2: Provenance and inputs | Source/prepared schema, target definition, missingness, class counts, hash comparison, input roles and limitations recorded. | Hash/schema/target mismatch, unknown target coding that affects validity, or restricted inputs accessed by workaround. |
| G3: Isolation and preservation | Fresh run ID, planned/final manifests, input/output hashes, no historical/serving writes, baseline status retained. | Collision, undeclared output path, changed protected artifact, or missing output hash. |
| G4: Split and leakage | Full assignment/disjointness where applicable; group exclusivity; fold class support; IDs/targets/weights excluded from predictors as required; transformations fit in training partitions. | Any leakage, overlap prohibited by protocol, invalid support, missing rows, or validation/test information used in fitting. |
| G5: Selection and threshold firewall | Model, tuning, features, calibration, and threshold selected only from the registered training/validation data and frozen before held-out evaluation. | Test/external metrics or explanations alter a decision, or the evaluated model/threshold differs from frozen metadata. |
| G6: Statistical integrity | Metric definitions match code; baselines, class support, uncertainty method and its conditional scope reported; dependent folds not used as independent inferential units. | Fabricated or miscomputed interval, ignored invalid draws/folds, or unsupported significance/generalization claim. |
| G7: Verification | Focused tests and relevant suite; report-to-JSON arithmetic/content checks; all run hashes; protected artifacts; whitespace and final Git status. | Verification not run, unresolved test failure caused by the phase, mismatch, or pre-existing changes removed. |
| G8: Interpretation | Population, estimand, class prevalence, discrimination versus operating threshold versus calibration, and clinical limitations stated. | Causal, patient-independent, clinical, prospective, fairness, or cross-population claim not supported by design. |
| G9: Reproducibility | Exact command, environment, protocol/input/code/output digests, seeds/splits, candidate settings, warnings, and run ID recorded. | Missing enough metadata to trace the reported results. |

`PARTIALLY_COMPLETED` is appropriate when core evidence exists but a
non-critical reproducibility or optional analysis remains missing. `BLOCKED`
means a scientific or access constraint prevents safe dependent work.
`DEFERRED` means an analysis is not needed for this deliverable or exceeds
available data/resources, with the reason recorded. Neither status is a pass.

## Phase-specific gates

### Phase 2C: Parkinson's

- Source archive SHA matches the UCI preparation manifest; re-preparing the
  archive matches the saved prepared table without rewriting it.
- Recording suffix/prefix syntax, unique groups, group sizes, status
  consistency, and UCI's 31-person versus observed 32-prefix discrepancy are
  reported. Prefix groups are not represented as verified people.
- New resampling is restricted to the historical training rows. All outer
  and inner folds are group-exclusive, have both classes in fit/score sets,
  assign each score row once per repetition, and exclude `subject_id`.
- The existing validation/test partitions are not fitted on, scored, opened
  for model selection, or rewritten in this phase. Historical all-candidate
  test results are quoted only from the saved report as documented prior
  evidence, including specificity zero at the selected threshold.
- Do not pool AP/ROC-AUC across outer folds; macro-average fold metrics.
  Bootstrap support requires at least 1,800/2,000 draws with two class-valid
  score folds, per the no-fit split-structure preflight.
- Any prefix mismatch, contradictory labels, invalid folds, or source drift
  stops execution. No participant-level uncertainty claim is allowed.

### Phase 2D: BRFSS feature groups

- Targets and eligibility reproduce existing mappings; each target remains a
  separate cohort. Access/checkup variables are separately identified.
- Feature ablations use the same rows, split fingerprints, family, fit policy,
  random state, and metric. Only the registered feature group changes for the
  controlled contrast.
- Phase 2D is explicitly a retrospective audit of previously exposed
  artifacts. No fitting, prediction, recalibration, held-out row inspection,
  or new test score is allowed.
- Survey-weighted sensitivity results remain distinct from primary
  unweighted results; no full BRFSS design variance claim without strata/PSU.
- Threshold-dependent specificity/sensitivity and class prevalence accompany
  AP/ROC-AUC; test results cannot select an ablation or threshold.

### Phase 2E: Statistical robustness

- Repeated CV uses group-aware splits where identity/grouping is required.
- Report fold/repeat dependence and instability; no naive t-test or
  significance test treating overlapping folds as independent.
- Bootstrap unit and resampled records/groups are explicit. Intervals state
  whether they condition on fixed models/thresholds and whether they exclude
  model selection, training, split, survey design, or external-population
  variation.
- Final test data are not used in resampling, tuning, or winner choice.

### Phase 2F: Explainability

- Models, feature groups, analysis sets, metrics, and stability method are
  predeclared; preprocessing is applied by the saved pipeline.
- Held-out permutation is applied only to a declared validation or evaluation
  partition, never used to revise a frozen model. Repeated permutations and
  feature correlation are addressed.
- Logistic coefficients state scale/reference encoding and are associations,
  not effects. BRFSS access features are interpreted as possible healthcare
  contact/diagnosis-awareness signals.
- Explanations are not clinical relevance or causality evidence.

### Phase 2G: Calibration and thresholds

- Calibration candidates fit on training folds only; choose calibration and
  thresholds on validation only. Never recalibrate or optimize on test or
  BRFSS 2023.
- Report no-skill AP/prevalence, always-positive/negative rules, calibration
  method and Brier/reliability summaries where probabilities exist, threshold
  confusion matrices including specificity, and threshold sensitivity.
- SVM margins are not probabilities. Weighted BRFSS results are respondent
  weighted, not full design-based inference.
- Subgroup/missingness results include denominators and class support; no
  fairness certification from descriptive summaries.

### Phase 2H: Consolidation

- Every statement traces to a phase report, protocol, manifest, or source.
- Separate historical from newly executed protocols, same-source from
  external data, and dataset-specific estimands. Do not compare raw scores as
  equivalent across disease tasks.
- Include incomplete/blocked phases and provenance/identity constraints.
- Verify referenced runs and hashes; do not recompute or modify completed
  experimental artifacts during consolidation.
