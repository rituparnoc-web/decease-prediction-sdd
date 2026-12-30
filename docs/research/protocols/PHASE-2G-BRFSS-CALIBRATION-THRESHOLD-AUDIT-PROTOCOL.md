# Phase 2G protocol: BRFSS calibration, thresholds, subgroup, and cross-year audit (v2)

Protocol date: 2026-12-30. This is a retrospective, read-only audit of
already-published BRFSS 2024 and 2023 aggregate artifacts; their existing
Markdown reports were reviewed during scope discovery and their outcomes
were not used to change the registered checks. It does not fit,
load, or predict with a model; read raw/processed cohort rows; recalculate any
metric from predictions; or inspect individual held-out records. Historical
validation/test and 2023 results were already exposed before this audit.

## A. Questions and scope

1. Do archived 2024 model-comparison, serving-metric, configuration, and
   documentation records agree about selected family, calibration promotion,
   threshold rules, and saved threshold metrics for each separate BRFSS task?
2. Do archived 2024 subgroup and added-feature missingness summaries have
   internally coherent denominators and agree with published summaries?
3. Does the archived 2023 cross-year aggregate report use the exact frozen
   2024 model/config/schema hashes and thresholds, and are its threshold,
   calibration-bin, weighted/unweighted, and cohort aggregates structurally
   consistent with its own records?

Tasks remain separate: `brfss_diabetes`, `brfss_heart`, `brfss_kidney`.
Respondent-weighted figures are distinct from unweighted figures and do not
represent full BRFSS complex-survey variance.

## B. Inputs and data firewall

- Read only these existing aggregate records and documentation:
  - `reports/brfss-model-comparison.json` and
    `docs/reports/brfss-model-comparison.md`;
  - `reports/brfss-2023-external-validation.json` and
    `docs/reports/brfss-2023-external-validation.md`;
  - for each BRFSS task, `models/<task>/metrics.json`,
    `models/<task>/train_config.json`, `models/<task>/feature_schema.json`,
    and the selected serving-pipeline file named by its config (hash only);
  - relevant source functions in the BRFSS comparison and external-year
    evaluators.
- Do not read any raw or processed row-level dataset, load a model, access
  row-level predictions, regenerate probabilities, fit or calibrate a model,
  recompute performance metrics, or rescore historical validation/test or
  2023 records. Do not use any held-out result to select or change a model,
  threshold, or calibration method.
- Verify all audited file hashes as run inputs. For each archived 2023 task,
  require source-revision metadata and saved model/config/schema hashes to
  match the current frozen 2024 artifacts. The 2023 source parquet is
  explicitly out of scope.

## C. Predeclared audit checks

### 2024 model, calibration, and threshold records

- Confirm exactly the three registered BRFSS task records are audited and
  their model-comparison JSON, Markdown, task `metrics.json`, and
  `train_config.json` agree on selected family, calibrated serving family,
  selection basis, calibration method/fit partition/promotion, selected
  threshold, and precision-oriented threshold rule.
- Check the archived sigmoid calibration's validation Brier comparison and
  promotion flag against the written validation-Brier rule; reconcile test
  Brier only as an already-reported descriptive result.
- Reconcile the saved validation/test operating-point records and confusion
  matrices for the default 0.5 and frozen validation-selected thresholds
  without recomputing metrics from observations.
- Confirm respondent-weighted candidates and values are labeled separately
  from the unweighted primary results.

### Subgroup and missingness records

- Audit only the already-saved 2024 test subgroup summaries at the frozen
  serving threshold. Check non-negative row/class counts, prevalence and
  threshold-metric ranges, valid two-class metric support, and the reported
  group coverage. Do not infer fairness or compute significance tests.
- Audit the saved missing counts, missing percentages, and valid response
  code counts for `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`. Check arithmetic
  consistency within each saved aggregate. No performance-by-missingness
  analysis is authorized; if no such stratified results are archived, report
  that gap rather than deriving them from row-level data.

### 2023 frozen cross-year aggregates

- Require `thresholds_or_models_retuned_on_external_year` to be false at
  report and task level. Check the 2024 selected model identity, frozen
  threshold, source revision, model hash, train-config hash, and schema hash.
- For unweighted and respondent-weighted aggregates, check class counts sum
  to eligible N, calibration-bin record counts sum to eligible N, bin values
  are finite/in-range, and the number of bins does not exceed the registered
  ten quantile bins. For weighted bins, require finite positive weight sums.
- Reconcile displayed Markdown values to the archived JSON within half the
  displayed final decimal unit. Do not infer that cross-year performance is
  prospective, longitudinal, or independent of BRFSS survey-design effects.

## D. Outputs and invalidation

1. Freeze this protocol digest in `MASTER-RESEARCH-STATE.json` before the
   final v2 audit extraction. A v1 run already exercised the same checks;
   v2 makes the audited operating-point values explicit in the machine-
   readable output. The check criteria are unchanged.
2. Use a fresh `VersionedRun` named
   `phase2g-brfss-calibration-threshold-audit-v2` outside project data,
   models, reports, and docs. Do not modify the source artifacts.
3. Produce a machine-readable audit record listing each check, its source
   paths/hashes, pass/fail outcome, and archived 2024/2023 operating-point
   summaries. Produce a concise report with calibration, operating-point,
   subgroup/missingness, and cross-year limits.
4. Fail the affected check for stale/mismatched model/config/schema hashes,
   inconsistent thresholds, broken counts, invalid calibration bins,
   misleading weights, or Markdown/JSON numeric disagreement. Preserve
   discrepancies; do not repair published artifacts or repeat scoring.

## E. Interpretation boundaries

The 2024 and 2023 BRFSS samples are repeated cross-sectional, self-reported
cohorts, not a longitudinal panel. Survey weights are respondent weights, not
strata/PSU design variance estimates. Archived subgroup metrics are
descriptive test-set summaries with unequal prevalence and support; they do
not certify fairness. Added-feature missingness counts do not measure
missingness-related model performance. The external-year report is historical
cross-year transportability evidence, not prospective validation.
