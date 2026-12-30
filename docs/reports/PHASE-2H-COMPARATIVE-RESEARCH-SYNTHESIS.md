# Phase 2H: Comparative research synthesis and risk register

Status: **completed**. This synthesis reconciles the frozen Phase 2B-2G
reports, protocols, manifests, and audit records. It does not fit models,
inspect new outcomes, alter historical metrics, or combine incompatible
cohorts into a single ranking. The project is research software, not a
clinically validated system.

## Executive synthesis

The evidence supports several bounded conclusions, not a universally best
model or a deployment decision:

1. **ILPD (Phase 2B):** a duplicate-profile-disjoint 70/15/15 split produced
   a new within-source held-out test estimate for the frozen Logistic
   Regression winner (AP 0.9040, ROC-AUC 0.7848, F1 0.8378). Its selected
   threshold caught 62/63 positives but only 2/25 negatives (specificity
   0.0800). Exact-profile grouping does not establish patient independence,
   and this is not external validation.
2. **Parkinson's (Phase 2C):** training-only repeated grouped CV did not yield
   a stable family winner. Random Forest had the highest macro-fold AP
   (0.9358), but Logistic Regression led two repeat seeds and MLP led one.
   The F1-selected operating points had low mean specificity (0.0463-0.3241).
   No historical validation/test rows were newly scored, and recording-name
   prefixes are not verified participant identifiers.
3. **BRFSS archived feature comparison (Phase 2D):** the 15-feature HGB
   archive (adding `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`) had higher AP and
   ROC-AUC and lower Brier than the 12-feature HGB on archived validation and
   test records for diabetes, heart, and kidney. These were already-exposed
   results, not new held-out evidence.
4. **BRFSS development robustness (Phase 2E):** in matched training-only
   repeated nested resampling, the 15-feature HGB improved AP, ROC-AUC, and
   Brier in every repeat for each task. Mean paired AP deltas were +0.010734
   (diabetes), +0.012443 (heart), and +0.008358 (kidney). These are
   within-training-partition robustness results, not external confirmation
   or significance tests.
5. **Parkinson's explanations (Phase 2F):** the predeclared shimmer feature
   family had the largest mean grouped-permutation AP drop for both Logistic
   Regression and Random Forest and was positive in all nine folds for each.
   This is a predictive association in small training-fold evaluations, not
   a causal or clinical finding.
6. **BRFSS calibration and transport audit (Phase 2G):** the archived 2024
   calibration records show lower validation Brier for all three tasks, but
   the default 0.5 threshold had very low test recall (including zero
   predicted kidney positives); lower validation-selected thresholds traded
   specificity for recall. The archived 2023 summaries reconcile
   arithmetically, but exact identity of the evaluated historical model,
   configuration, and feature schema cannot be proven because their hashes
   were not recorded. Phase 2G therefore remains **PARTIALLY_COMPLETED**.

Raw metrics from these separate studies must not be used to rank disease
tasks: populations, targets, prevalence, collection, partitions, and
estimands differ. The BRFSS targets are self-reported prior diagnoses from
cross-sectional respondent data, not future disease onset.

## Evidence ledger

| Phase | Dataset and evidence type | New fits or scoring in phase | Bounded conclusion | Gate |
|---|---|---|---|---|
| 2B | UCI ILPD; newly created group-disjoint holdout, with model selection on validation | Registered development fits; only the frozen winner scored on the new test partition | Test AP 0.9040; threshold specificity 0.0800. Exact predictor-profile groups are not verified people; the cohort is not external. | Completed |
| 2C | UCI Parkinson's; nested recording-prefix grouped resampling on historical training rows | Training-only nested fits; no new historical validation/test scoring | No stable model-family winner; high F1 coexists with low specificity. Prefix grouping is only a conservative proxy. | Completed, with manifest bookkeeping correction disclosed |
| 2D | BRFSS 2024; retrospective comparison of archived validation/test aggregates | None | 15-feature HGB metrics improved on the archived comparisons, with operating-point trade-offs; no new test evidence or paired uncertainty estimate. | Completed |
| 2E | BRFSS 2024; matched nested resampling restricted to historical training partitions | 162 training-partition fits | 15-feature HGB improved AP, ROC-AUC, and Brier across repeats for all three tasks; survey design and sampling uncertainty remain unmodeled. | Completed |
| 2F | Parkinson's; saved Phase 2C pipelines replayed on training-only grouped folds | No fits; saved predictions replayed and permuted | Shimmer family importance was directionally consistent across folds; rankings and coefficients are descriptive and not causal. | Completed |
| 2G | BRFSS 2024 archive plus 2023 cross-year aggregate archive | None; no model load, row-level data, fit, or rescoring | 2024 calibration/threshold arithmetic reconciles. Exact 2023 artifact identity is unverified due to omitted hashes. | Partial; provenance gate unresolved |
| 2H | Frozen reports, protocols, manifests, and audit records | None | Cross-phase conclusions and unresolved risks consolidated without rescoring or cross-task ranking. | Completed |

Phase 2B's new held-out estimate is distinct from the already-exposed
historical comparison and from the training-only resampling in later phases.
Phase 2D and 2G are audits of prior outputs; Phase 2E and 2F add development
evidence but do not create an untouched external evaluation.

## Comparative interpretation

### Operating points matter

The ILPD held-out estimate and Parkinson's grouped CV both show why AP or F1
alone is insufficient. In Phase 2B, high recall at the selected threshold
came with 0.0800 specificity. In Phase 2C, family-level mean F1 was
0.8455-0.8655, below the training-cohort always-positive F1 of 0.8718, while
mean specificity ranged from 0.0463 to 0.3241. In BRFSS, the archived
calibrated models' default threshold missed most positives, especially for
kidney; lowering the threshold improved recall while reducing specificity.
None of these thresholds is established as clinically suitable.

### Feature-ablation signal is promising but bounded

Phases 2D and 2E point in the same direction for the BRFSS 15-feature HGB
profile. Phase 2D's differences come from archived, already-exposed
validation/test results. Phase 2E independently assessed matched profiles
inside historical training partitions, with repeat-to-repeat paired deltas.
The latter strengthens the development robustness observation but does not
replace a locked external test, account for complex-survey variance, prove
that access features cause better prediction, or certify fair performance.

### Explanations and subgroup summaries are not causal or fairness evidence

Phase 2F permutation drops describe how saved fold predictions respond to
feature shuffling under those particular pipelines and folds. Correlated
features can substitute for one another; coefficient magnitudes are
regularized conditional associations. Phase 2G subgroup summaries are
unweighted archived point estimates without uncertainty or fairness
certification. Age-group differences in prevalence and positive support
complicate direct comparisons. Aggregate feature missingness counts do not
answer whether performance varies by missingness.

## Unresolved-risk register

| ID | Priority | Risk and evidence boundary | Required control before stronger claims |
|---|---|---|---|
| R1 | High | Historical validation/test outputs were previously exposed in several studies; repeated references do not make those records fresh holdouts. | Do not rescore or retune against them. Use a newly authorized, prospectively locked cohort for independent evaluation. |
| R2 | High | Phase 2G's 2023 JSON omits model, training-config, and feature-schema hashes. Matching names and thresholds do not prove artifact identity. | Keep 2G partial. Do not infer identity or backfill provenance by rerunning the historical evaluation; require source records with immutable artifact hashes for any future transport study. |
| R3 | High | ILPD exact-profile grouping and Parkinson's parsed recording prefixes do not prove patient/participant identity; Parkinson's parsed group count (32) differs from UCI's documented 31 people. | Obtain and verify authoritative entity identifiers and evaluate entity-disjoint splits before claiming subject independence. |
| R4 | High | BRFSS outcomes are self-reported, cross-sectional prior diagnoses. Healthcare access/checkup variables may encode diagnosis awareness or healthcare contact. | Describe the outcome and predictors accurately; do not claim future risk, causal access effects, or clinical diagnosis. |
| R5 | High | Selected thresholds produce materially different recall/specificity trade-offs; high F1/AP does not establish an acceptable operating point. | Set application-specific harms and thresholds prospectively; validate calibration and operating characteristics in the intended population before use. |
| R6 | Medium | BRFSS respondent-weighted metrics are not full complex-survey estimates; repeated respondents or design effects may affect uncertainty. | For population inference, account for survey weights, strata, primary sampling units, and the intended survey estimand. |
| R7 | Medium | Dependent folds/repeats and bootstrap intervals conditional on fitted models do not represent all training, selection, identity, or population uncertainty. | Keep fold differences descriptive; use an inferential design aligned to the sampling unit and study question before claiming significance. |
| R8 | Medium | 2024 subgroup tables have no uncertainty/fairness certification; 2023 subgroup results are absent. | Pre-register subgroup definitions, support thresholds, uncertainty, and fairness criteria; do not infer disparity from raw point differences. |
| R9 | Medium | Phase 2G has aggregate feature-availability counts but no performance-by-missingness analysis. | Treat missingness robustness as unanswered unless separately registered and run using training-only fitting and leakage-safe evaluation. |
| R10 | Medium | Phase 2F feature importance and coefficients can be unstable under correlated predictors and small grouped folds. | Report the fold-specific ranges and model dependence; do not interpret as causal effects or stable universal rankings. |
| R11 | Medium | Metrics across ILPD, Parkinson's, and BRFSS differ in target, population, prevalence, and evaluation design. | Keep disease tasks separate; do not create a leaderboard or pooled score from raw metrics. |
| R12 | Operational | Three legacy raw CSV files are organization-restricted and excluded from this research activity. | Continue respecting the restriction; do not seek alternate access paths or reproduce their contents from other sources. |

Priority labels are qualitative research controls, not clinical or operational
risk scores.

## Recommended next research gates

1. Preserve all historical metrics, model files, thresholds, and manifests as
   frozen records. Do not overwrite or retune from the summaries in this
   report.
2. Resolve identity provenance before making person-level claims: authoritative
   ILPD repeat provenance and the Parkinson's recording-to-participant
   mapping are needed.
3. Keep Phase 2G partial unless immutable 2023 artifact provenance is
   recovered from contemporaneous records. A future cross-year study should
   be independently preregistered with explicit artifact hashes and a
   leakage-safe design.
4. Any future BRFSS population or subgroup inference should define the survey
   estimand and account for the complex sample design. A missingness analysis
   needs its own training-only, leakage-safe protocol.
5. Before any intended-use evaluation, define the target population, decision
   consequences, acceptable operating ranges, calibration criteria, and
   independent validation cohort in advance.
6. Continue treating all three disease tasks as separate research questions;
   no production model promotion or clinical recommendation follows from
   Phases 2B-2H.

## Reproducibility and source reports

The canonical protocols, run identifiers, manifest digests, and phase gates
are recorded in [MASTER-RESEARCH-STATE.json](../research/MASTER-RESEARCH-STATE.json)
and [MASTER-RESEARCH-PROGRESS.md](../research/MASTER-RESEARCH-PROGRESS.md).
The final manifests for Phases 2B-2G and their protocol digests were
rechecked during Phase 2H; every listed manifest/protocol digest matched the
state record, and all 76 final-manifest output hashes matched their artifacts.
The earlier phase records document their input-hash audits and detailed
methods.

- [Phase 2B ILPD evaluation](PHASE-2B-LIVER-EVALUATION-REPORT.md)
- [Phase 2C Parkinson's grouped evaluation](PHASE-2C-PARKINSONS-EVALUATION-REPORT.md)
- [Phase 2D BRFSS feature audit](PHASE-2D-BRFSS-FEATURE-ABLATION-AUDIT-REPORT.md)
- [Phase 2E BRFSS training robustness](PHASE-2E-BRFSS-TRAINING-ROBUSTNESS-REPORT.md)
- [Phase 2F Parkinson's explanation stability](PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-REPORT.md)
- [Phase 2G BRFSS calibration and threshold audit](PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-REPORT.md)
