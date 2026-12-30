# Master research plan: Phases 2C-2H

Last updated: 2026-12-30. Research objective: comparative evaluation of
machine-learning algorithms across separate, heterogeneous healthcare
classification tasks. This repository is research software, not a clinically
validated system. Do not pool incompatible cohorts or describe status
classification as future disease onset.

## Governance and operating rules

1. Treat the completed Phase 2B protocol, report, and run as frozen evidence;
   verify their hashes and metadata, never repeat their fit or test scoring.
2. Before each new fit or outcome inspection, freeze a protocol that names
   inputs, outcomes, exclusions, splits, model families, selection, metrics,
   uncertainty, invalidation conditions, and outputs.
3. Use a fresh `VersionedRun` ID and an existing experiment root outside
   project input and protected artifact directories. Keep candidates,
   metrics, figures, and manifests inside that run.
4. Do not change targets, silently recode data, promote candidates, overwrite
   history, commit, or push. Preserve unrelated worktree changes.
5. Mark estimates by evidence type and population. A repeated split, group
   identifier, confidence interval, importance score, or calibration curve
   does not establish participant identity, external validity, causality,
   fairness, or clinical utility.
6. Follow [MASTER-RESEARCH-QUALITY-GATES.md](MASTER-RESEARCH-QUALITY-GATES.md).
   Record failures rather than relaxing a gate after seeing model results.

## Phase sequence

| Phase | Objective | Dependencies | Protocol | Main expected evidence |
|---|---|---|---|---|
| 2C | Test model/ranking sensitivity under conservative Parkinson recording-prefix grouping; do not claim verified person IDs. | Phase 2B verification and orchestration. | `protocols/PHASE-2C-PARKINSONS-EVALUATION-PROTOCOL.md` | Training-only nested grouped resampling, fold-level metrics/thresholds, group-bootstrap uncertainty, preserved historical comparison. |
| 2D | Retrospectively audit the archived BRFSS 12-feature versus 15-feature HGB ablation on shared cohorts/splits, preserving self-report and survey-weight semantics. | 2C gate; existing BRFSS definitions/audit. | `protocols/PHASE-2D-BRFSS-FEATURE-ABLATION-AUDIT-PROTOCOL.md` | Matched archived validation/test metrics and deltas, source/config/hash checks, feature-access caveats; no new fitting or test scoring. |
| 2E | Quantify development variability and ranking/threshold sensitivity across eligible completed tasks. | 2C and 2D evidence; protocols define admissible data. | `protocols/PHASE-2E-BRFSS-TRAINING-ROBUSTNESS-PROTOCOL.md` | Matched training-only nested BRFSS HGB feature contrasts, fold/repeat stability, inner-selected thresholds; no significance tests on dependent folds. |
| 2F | Examine predictive associations and explanation stability for preselected models without test-driven model changes. | 2E gate; frozen inputs/models. | [Parkinson training-fold explanation protocol](protocols/PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-PROTOCOL.md) | Saved Logistic/RF coefficient and individual/group permutation stability on historical training-only grouped folds; no fitting or historical validation/test scoring. |
| 2G | Audit probability quality, threshold trade-offs, subgroup/missingness sensitivity, and frozen BRFSS cross-year results. | 2F gate; saved thresholds/models and external report. | [BRFSS archival calibration/threshold audit protocol](protocols/PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-PROTOCOL.md) | No-skill baselines, archived calibration/operating-point summaries, subgroup support, missingness coverage, frozen external-year caveats; no new scoring. |
| 2H | Reconcile all evidence and artifacts into a reproducible comparative report and risk register. | All prior phase gates or explicit blocked/deferred status. | Consolidation plan in progress tracker. | Source-linked, non-pooled, protocol-aware final report with incomplete work visible. |

Phase order is intentional. A failed scientific-integrity gate blocks dependent
model fitting or synthesis, but does not prevent independent read-only audits.
Do not silently substitute a different study when a gate fails.

## Scope decisions

- **Parkinson's:** UCI describes 31 people and 195 recordings; the exact local
  archive yields 32 mechanically parsed recording prefixes. Use only these
  prefixes as conservative split groups. Do not invent a mapping or claim
  participant-disjointness. Existing historical validation/test scores have
  already been reported for every family; new Phase 2C performance analysis
  therefore stays within the historical training partition and makes no new
  holdout claim.
- **BRFSS:** Diabetes, heart, and kidney are separate 2024 self-reported prior
  diagnosis cohorts. Compare added healthcare access/checkup variables against
  the 12-feature baseline on matched records and settings; do not equate
  access variables with biological risk. Respondent weights are not full
  complex-survey variance.
- **Robustness:** Prefer repeat/group-aware validation on development data.
  Keep the original final evaluation artifacts read-only. Overlapping folds
  are descriptive, not independent samples for significance testing.
- **Explainability:** Explanations are predictive associations. Do not use
  final-test explanation results to revise the tested model.
- **Calibration:** Refit only inside training folds; choose candidates and
  thresholds from validation/training data. Apply frozen BRFSS thresholds to
  2023 only as historical cross-year transportability evidence.
- **Consolidation:** Never rank disease tasks by raw metric alone; their
  populations, targets, prevalences, and measurement processes differ.

## Resumption

The canonical phase status, protocol digests, run IDs, evidence locations,
gate outcomes, and next eligible phase are in
[MASTER-RESEARCH-PROGRESS.md](MASTER-RESEARCH-PROGRESS.md) and
[MASTER-RESEARCH-STATE.json](MASTER-RESEARCH-STATE.json). The session todo
ledger supplements but does not replace these repository records.
