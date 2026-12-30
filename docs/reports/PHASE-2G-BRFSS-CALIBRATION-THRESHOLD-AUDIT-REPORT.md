# Phase 2G report: BRFSS calibration, thresholds, subgroup, and cross-year audit

Status: **partially completed**. This read-only audit reconciles the
published 2024 and 2023 aggregate records without fitting, loading, predicting,
or rescoring. The 2023 report omits the model/config/schema hashes needed to
prove which exact artifacts generated its predictions; this provenance gate
remains failed rather than being inferred from matching names and thresholds.

## Audit design and integrity

- Frozen protocol SHA-256:
  `da74621e0ff0ae71c0673a3126413af0b6cd0da62b82d48d4582d8b2ff0625b5`.
- Tasks are kept separate: BRFSS diabetes, heart, and kidney.
- Read only the saved comparison/external-year JSON and Markdown, task
  metrics/config/schema files, and hashes of the configured serving
  pipelines. No raw or processed dataset rows were read; no model was loaded;
  no prediction, fit, calibration, or metric recomputation was performed.
- The archived comparison Markdown's **64 numeric lines** exactly match the
  JSON-rendered numeric lines. Its narrative sentence differs from the current
  renderer, so exact whole-file text equality does not hold. The archived
  external-year Markdown exactly matches its JSON renderer.
- The archived 2023 JSON records the BRFSS source revision
  `hesscl/quackrfss@4bfe403a04fea665db5b8495194d0f82471753dc`, source SHA-256
  `078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1`, and
  433,323 source rows. The source parquet was not accessed; these source
  metadata values are not independently re-hashed here.
- All 21 Phase 2G run inputs and both outputs match their recorded hashes.
  The audit manifest itself has SHA-256
  `6c2d967358d3382e59c4f670b06af819e9746b7ae70862bd07cb1e584bdd05fb`.
- **Failed provenance check:** every 2023 task record omits `model_sha256`,
  `train_config_sha256`, and `feature_schema_sha256`. The current model
  family, model filename, and frozen threshold match the current 2024
  configuration, and current artifact hashes are preserved in the audit JSON;
  however, this cannot prove the historical cross-year predictions were
  generated from those exact files. No output/source data were rerun to fill
  the gap. This failed check makes the phase partial.

## 2024 calibration and thresholds

The saved procedure uses a sigmoid `CalibratedClassifierCV`, three
training-only cross-validation folds, and validation Brier for promotion.
All three saved models show lower validation Brier after calibration. Test
Brier values below are archived descriptive values only; they did not
determine promotion.

| Task | Validation Brier, uncalibrated -> calibrated | Test Brier, uncalibrated -> calibrated | Frozen validation-selected threshold |
|---|---:|---:|---:|
| Diabetes | 0.18337 -> 0.10440 | 0.18486 -> 0.10512 | 0.233539 |
| Heart | 0.17591 -> 0.07246 | 0.17482 -> 0.07195 | 0.196648 |
| Kidney | 0.18878 -> 0.04600 | 0.18752 -> 0.04569 | 0.115271 |

The next table reports archived 2024 selected-serving-model test operating
points. Specificity is derived arithmetically from the saved confusion
matrix; other metrics are copied from the saved records. `Precision option`
is the validation-selected candidate constrained to validation recall
`>= 0.50`; it is not the selected serving threshold.

| Task | Rule / threshold | F1 | Precision | Recall | Specificity |
|---|---|---:|---:|---:|---:|
| Diabetes | Default 0.5 | 0.1849 | 0.5460 | 0.1113 | 0.9838 |
| Diabetes | Selected 0.233539 | 0.4593 | 0.3604 | 0.6331 | 0.8034 |
| Diabetes | Precision option 0.297909 | 0.4450 | 0.4046 | 0.4944 | 0.8727 |
| Heart | Default 0.5 | 0.0501 | 0.5971 | 0.0261 | 0.9982 |
| Heart | Selected 0.196648 | 0.3958 | 0.3064 | 0.5587 | 0.8694 |
| Heart | Precision option 0.214996 | 0.3944 | 0.3192 | 0.5162 | 0.8863 |
| Kidney | Default 0.5 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| Kidney | Selected 0.115271 | 0.2599 | 0.1769 | 0.4895 | 0.8748 |
| Kidney | Precision option 0.109651 | 0.2580 | 0.1722 | 0.5142 | 0.8640 |

The default 0.5 results have very low recall for these calibrated models,
including zero kidney positives predicted. The lower selected thresholds
increase recall while reducing specificity. These are threshold trade-offs,
not evidence that one operating point is clinically suitable.

The test-set positive prevalence equals no-skill AP for a prevalence-only
baseline. The following constant rules are derived from archived split class
counts, not newly scored predictions:

| Task / cohort | Test N, positives | Prevalence / no-skill AP | Always-positive precision / recall / F1 | Always-negative accuracy / recall / specificity |
|---|---:|---:|---:|---:|
| Diabetes 2024 test | 66,291; 9,872 | 0.14892 | 0.14892 / 1.000 / 0.2592 | 0.85108 / 0 / 1 |
| Heart 2024 test | 67,870; 6,350 | 0.09356 | 0.09356 / 1.000 / 0.1711 | 0.90644 / 0 / 1 |
| Kidney 2024 test | 68,354; 3,563 | 0.05213 | 0.05213 / 1.000 / 0.0991 | 0.94787 / 0 / 1 |
| Diabetes 2023 | 418,492; 59,786 | 0.14286 | 0.14286 / 1.000 / 0.2500 | 0.85714 / 0 / 1 |
| Heart 2023 | 428,738; 36,311 | 0.08469 | 0.08469 / 1.000 / 0.1562 | 0.91531 / 0 / 1 |
| Kidney 2023 | 431,431; 20,555 | 0.04764 | 0.04764 / 1.000 / 0.0910 | 0.95236 / 0 / 1 |

## Archived 2024 test subgroup summaries

These are already-published, unweighted metrics at the saved serving
threshold, with complete recorded row coverage in both groupings. They are
descriptive and have no uncertainty or fairness certification. Different
prevalence and small younger-age positive counts make raw group comparisons
especially difficult to interpret.

| Task | Sex group | N | Positives | Positive prevalence | F1 | Recall |
|---|---|---:|---:|---:|---:|---:|
| Diabetes | Male | 31,494 | 4,876 | 15.48% | 0.4706 | 0.6620 |
| Diabetes | Female | 34,797 | 4,996 | 14.36% | 0.4479 | 0.6049 |
| Heart | Male | 32,209 | 3,705 | 11.50% | 0.4301 | 0.6551 |
| Heart | Female | 35,661 | 2,645 | 7.42% | 0.3374 | 0.4238 |
| Kidney | Male | 32,328 | 1,531 | 4.74% | 0.2516 | 0.4709 |
| Kidney | Female | 36,026 | 2,032 | 5.64% | 0.2661 | 0.5034 |

| Task | Age band | N | Positives | Positive prevalence | F1 | Recall |
|---|---|---:|---:|---:|---:|---:|
| Diabetes | 18-44 | 20,390 | 774 | 3.80% | 0.2132 | 0.1693 |
| Diabetes | 45-64 | 20,741 | 3,499 | 16.87% | 0.4698 | 0.6385 |
| Diabetes | 65+ | 25,160 | 5,599 | 22.25% | 0.4716 | 0.6939 |
| Heart | 18-44 | 20,816 | 301 | 1.45% | 0.0453 | 0.0266 |
| Heart | 45-64 | 21,591 | 1,600 | 7.41% | 0.3203 | 0.3844 |
| Heart | 65+ | 25,463 | 4,449 | 17.47% | 0.4259 | 0.6575 |
| Kidney | 18-44 | 20,835 | 300 | 1.44% | 0.1174 | 0.1000 |
| Kidney | 45-64 | 21,748 | 966 | 4.44% | 0.2484 | 0.4141 |
| Kidney | 65+ | 25,771 | 2,297 | 8.91% | 0.2713 | 0.5721 |

The archived age-band recall is lower in the 18-44 group than in the 65+
group for all three tasks. The audit does not attribute this pattern to age
itself or infer disparity independent of prevalence, support, or other
factors. No 2023 subgroup metrics were present in the audited external report.

## Added-feature missingness

The archived feature-preparation summary reports the same aggregate counts
under all three BRFSS tasks, on a denominator of 457,670 records. This is
descriptive feature availability, **not** performance stratified by
missingness; no missingness-conditioned predictions or outcomes were
derived.

| Feature | Missing | Missing % | Archived valid response counts (including missing) |
|---|---:|---:|---|
| `PERSDOC3` | 4,613 | 1.008% | 1: 242,393; 2: 154,558; 3: 56,106; missing: 4,613 |
| `MEDCOST1` | 1,673 | 0.366% | 1: 43,363; 2: 412,634; missing: 1,673 |
| `CHECKUP1` | 5,334 | 1.165% | 1: 370,023; 2: 39,655; 3: 21,480; 4: 18,395; 8: 2,783; missing: 5,334 |

The recorded missing percentages reconcile to count/denominator arithmetic.
The audit found no archived analysis of model performance by missingness
status; that question remains unanswered without a separately registered
training-only analysis.

## Archived 2023 cross-year results

The archived report uses the 2024-selected model and frozen threshold without
retuning. Current family names and threshold values match the current 2024
configuration, but exact pipeline/config/schema provenance remains
unverified because the archived external JSON has no corresponding hashes.
Calibration bins contain ten quantile bins each; record totals equal each
eligible N, and the weighted confusion totals reconcile to the archived
weighted bin-weight totals.

| Task | Eligible N / positives | Frozen threshold | PR-AUC unweighted / weighted | Brier unweighted / weighted |
|---|---:|---:|---:|---:|
| Diabetes | 418,492 / 59,786 | 0.233539 | 0.40684 / 0.41698 | 0.10112 / 0.08819 |
| Heart | 428,738 / 36,311 | 0.196648 | 0.30402 / 0.28821 | 0.06680 / 0.05212 |
| Kidney | 431,431 / 20,555 | 0.115271 | 0.16719 / 0.15183 | 0.04225 / 0.03443 |

| Task | Frozen-threshold F1 unweighted / weighted | Recall unweighted / weighted | Specificity unweighted / weighted |
|---|---:|---:|---:|
| Diabetes | 0.45757 / 0.46308 | 0.63844 / 0.63104 | 0.80797 / 0.84345 |
| Heart | 0.37466 / 0.35776 | 0.55534 / 0.50285 | 0.86961 / 0.90944 |
| Kidney | 0.24502 / 0.23304 | 0.47891 / 0.43650 | 0.87842 / 0.90803 |

Weighted metrics use `_LLCPWT` as respondent weights. They are not
design-based estimates because BRFSS strata/PSU variance is not represented.
The 2023 release is a repeated cross-sectional year, not a longitudinal panel
or prospective validation set. The archived report contains no 2023
age/sex subgroup analysis.

## Reproducibility and unresolved items

- Audit implementation:
  [audit_brfss_calibration.py](../../src/training/audit_brfss_calibration.py).
- Focused checks:
  [test_brfss_calibration_audit.py](../../tests/test_brfss_calibration_audit.py).
- Frozen protocol:
  [PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-PROTOCOL.md](../research/protocols/PHASE-2G-BRFSS-CALIBRATION-THRESHOLD-AUDIT-PROTOCOL.md).
- Final read-only run:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2g-brfss-calibration-threshold-audit-v2`.
- Audit JSON SHA-256:
  `f4aa60dc92b99c34e0f5287c931c3810eccd618169ebc32d018d15b702db54c6`.
- Final manifest SHA-256:
  `6c2d967358d3382e59c4f670b06af819e9746b7ae70862bd07cb1e584bdd05fb`.
- Unresolved: exact historical model/config/schema hashes for the 2023
  aggregate output are absent. Do not repair by rescoring. Preserve the
  current model identities/hashes only as current-state context.
