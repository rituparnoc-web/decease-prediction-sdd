# Phase 2D protocol: BRFSS healthcare-access feature ablation audit (v1)

Protocol date: 2026-12-30. This is a **retrospective audit of an existing
BRFSS 2024 comparison**, not a protocol registered before the original model
fits. The historical validation/test metrics have already been exposed and
reported. This audit performs no new fitting, calibration, prediction,
threshold selection, or scoring. It may read the archived comparison JSON
and configuration/model metadata only; do not read held-out row values.

## A. Question and estimand

What differences were reported when the existing fixed
HistGradientBoosting procedure used the baseline 12-feature profile versus
the same profile plus the three healthcare-access/checkup features, on the
same BRFSS 2024 task cohorts and split assignments? Describe this archived
feature-ablation contrast separately for each self-reported target. Do not
interpret it as a causal effect of access, an estimate of disease incidence,
or fresh held-out validation.

## B. Provenance and cohorts

- Source: QuackRFSS BRFSS 2024 parquet, pinned by source revision
  `4bfe403a04fea665db5b8495194d0f82471753dc` and SHA-256
  `652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6`.
- Audit the prepared inputs `brfss_diabetes.csv`, `brfss_heart.csv`, and
  `brfss_kidney.csv`, their saved `train_config.json` files, saved feature
  schemas, archived comparison JSON/Markdown and available candidate
  pipelines. Preserve every input; the new audit output belongs only in a
  fresh session-scoped `VersionedRun`.
- 12-feature baseline:
  `_AGE80`, `PHYSHLTH`, `MENTHLTH`, `_BMI5`, `GENHLTH`, `EXERANY2`,
  `_SMOKER3`, `SEXVAR`, `EDUCA`, `INCOME3`, `EMPLOY1`, `_RACE`.
- Access/checkup addition: `PERSDOC3`, `MEDCOST1`, `CHECKUP1`. The
  15-feature profile is exactly those three additions to the 12-feature set.
- The outcomes remain separate, cross-sectional self-reports:
  - Diabetes: `DIABETE4` codes 1=>1, 3=>0; codes 2, 4, 7, 9 excluded.
  - Heart: `_MICHD` codes 1=>1, 2=>0.
  - Kidney: `CHCKDNY2` codes 1=>1, 2=>0; codes 7, 9 excluded.
- `_LLCPWT` is not a predictor. A weighted comparison uses normalized
  respondent weights only; it is not full design-based inference because
  strata/PSU variance is not modeled.

## C. Primary archived contrast

For each task, pair only these saved unweighted candidates:

1. `hist_gradient_boosting`: 12-feature baseline.
2. `hist_gradient_boosting_access_features`: 15-feature profile.

Verify from source code, archived output, configuration, and saved pipeline
metadata that the candidates share task rows, training/validation/test index
fingerprints, seed, fixed HistGradientBoosting settings, class-weighting and
fit policy. The only registered change is the three-feature addition. If
these conditions do not hold for a task, mark that comparison invalid rather
than estimating an unpaired effect.

Report archived validation and test AP/PR-AUC, ROC-AUC and Brier as continuous
score measures; also report fixed-0.5 F1/precision/recall/confusion and the
validation-selected-threshold results as distinct operating points. Derive
specificity and false-positive rate from saved confusion matrices where they
are not explicitly stored. For each measure, report 15-feature minus
12-feature absolute difference. Do not aggregate across targets or compare
their raw performance as though cohorts were exchangeable.

The test numbers are historic exposed results. Quote them only as archived
descriptions, never as fresh evidence, feature-selection criteria, or
significance estimates. The stored bootstrap confidence intervals apply only
to the previously selected serving model; they are not uncertainty intervals
for this paired feature contrast. Do not manufacture a paired CI or p-value.

## D. Separately labeled comparators

- Logistic Regression with 12 features is a different-family reference, not
  part of the controlled HGB feature contrast.
- The survey-weighted 15-feature HGB changes sample weighting and class
  weighting as well as model fit. Report only as a separate sensitivity
  candidate; do not attribute its difference to the three added features.
- The original validation winner, calibrated serving pipeline, test
  bootstrap, subgroup table and 2023 external report are existing evidence,
  not part of the 12-vs-15 ablation. Do not reselect, recalibrate or rescore
  them in Phase 2D.

## E. Audit procedure, isolation and outputs

1. Freeze this protocol digest before extracting additional archived metric
   values.
2. Verify the source hash, prepared input hashes against saved configs,
   target/feature definitions, candidate feature schemas and unchanged split
   fingerprints. Load saved pipelines only to inspect fitted feature names
   and estimator settings; do not call fit, predict, predict_proba or score.
3. Extract the precomputed comparison JSON values and recompute only
   arithmetic differences between saved numbers. Verify the new audit JSON
   reproduces each extracted source value and paired delta. No row-level
   validation/test values enter the audit.
4. Create `phase2d-brfss-feature-ablation-audit-v1` with `VersionedRun`
   outside project `data`, `models`, `reports` and `docs`. Hash inputs and
   every audit output. Do not change original reports, models, configs,
   prepared data or serving files.
5. Write a report under `docs/reports/` with cohort definitions, paired
   archived results/deltas, comparator separation, source/run hashes and
   limitations.

Inputs include the pinned parquet, three prepared CSVs, source/preparation and
comparison reports, saved configurations/schemas/candidates, this protocol,
and every implementation file needed to reconstruct the historical
comparison. Record files actually present; missing candidate files block
pipeline-metadata verification but do not authorize a retrain.

## F. Acceptance and invalidation

Pass only if the three 2024 tasks are kept separate; source/prepared hashes
match; each primary pair has identical split fingerprints, family settings,
weight policy, thresholds' provenance, and 12/15 feature sets differing only
by the declared addition; all archived values and deltas reconcile; no model
fit/prediction/scoring or held-out row access occurs; all input/output hashes
verify; and no protected artifact changes.

Mark an affected task `PARTIALLY_COMPLETED` or `BLOCKED` if its archived
candidate, split or metric evidence is missing or inconsistent. Do not repair
it by rerunning the historical experiment inside this audit. Preserve failed
audit output and explain the mismatch. Never claim access-feature causality,
prospective prediction, patient-level effect, survey-population inference,
fairness, or clinical utility.

## G. Known limitations

Questionnaire reports of care access/checkups may reflect healthcare contact,
diagnosis awareness and ability to obtain diagnosis as much as underlying
health. Targets are self-reported prior diagnoses; no temporal ordering is
established. The source is one cross-sectional BRFSS year and the historical
random split does not establish geographic or temporal transportability.
Respondent weights alone do not provide full BRFSS complex-survey variance.
The original test was already inspected; archived test comparisons are
descriptive and no paired uncertainty estimate is available.
