# Public Disease Benchmark Cohorts

## Scope

These are four separate research benchmarks added for diseases not represented by the existing legacy/BRFSS tasks. They do not share a population or common input schema and must not be concatenated or compared as though they were one cohort. The outputs classify the dataset labels described below; none is prospective clinical validation.

Source downloads are stored in `data/external/`; deterministic prepared CSVs are in `data/processed/`. Source URLs, checksums, byte sizes, row counts, and class counts are recorded in `reports/public-disease-dataset-preparation.json`.

## Cohorts and Labels

| Task | Source / prepared rows | Positive label | Prepared class counts | Key caveat |
|---|---|---|---|---|
| `uci_liver` | UCI ILPD / 583 | `Selector=1` liver disease; `Selector=2` no liver disease | 416 / 167 | Small regional dataset; 4 missing feature cells are imputed inside each training pipeline. |
| `uci_parkinsons` | UCI Parkinsons / 195 recordings | `status=1` Parkinson's; `status=0` healthy | 147 / 48 | Voice measurements, not routine medical parameters. Splits and logistic CV use parsed name prefixes. UCI describes 31 participants, while the downloaded archive yields 32 prefixes; participant-disjointness is unverified. |
| `uci_breast` | Wisconsin Diagnostic Breast Cancer / 569 | `M` malignant; `B` benign | 212 / 357 | Features are computed from digitized fine-needle-aspirate images, not general symptoms or routine checkup measurements. |
| `nhanes_anemia` | NHANES 2021-2023 demographics + CBC / 5,710 eligible adults | Hemoglobin `<13.0 g/dL` for males and `<12.0 g/dL` for females | 612 / 5,098 | Threshold-derived current anemia label; correlated CBC indices can reconstruct hemoglobin status. Metrics are unweighted and are not a future-risk estimate. |

In the prepared liver cohort, 13 two-row profiles account for 13 repeats beyond
the first occurrence. Three profiles crossed partitions in the historical
row-wise comparison, with no conflicting labels. The separate
[Phase 2B evaluation](../reports/PHASE-2B-LIVER-EVALUATION-REPORT.md) retained
all records and confined each profile to a single holdout partition. The
[registered protocol](../research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md) uses
exact prepared predictors, including matching missing values. This is not
patient-level linkage and does not replace the historical results below.

For NHANES, participants are aged 20 or older, have a recorded hemoglobin value and sex code, and women ages 20-44 are retained only when the NHANES exam pregnancy status is explicitly not pregnant. The hemoglobin column (`LBXHGB`) is deliberately omitted from predictors because it defines the label. The CBC subsample weight is retained as `_SURVEY_WEIGHT` for traceability and excluded from model features. Survey weights, strata, and PSU are not used in the reported model metrics; use NHANES analytic guidance for population inference.

## Download and Prepare

Download the pinned UCI archive files and NHANES 2021-2023 public XPT files. These exact files were downloaded for the reported run:

```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip" -OutFile data/external/uci_ilpd_225.zip
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/174/parkinsons.zip" -OutFile data/external/uci_parkinsons_174.zip
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip" -OutFile data/external/uci_wdbc_17.zip
Invoke-WebRequest -Uri "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.xpt" -OutFile data/external/nhanes_2021_2023_DEMO_L.xpt
Invoke-WebRequest -Uri "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/CBC_L.xpt" -OutFile data/external/nhanes_2021_2023_CBC_L.xpt
```

Prepare all four cohorts and regenerate the source manifest:

```powershell
.\.venv\Scripts\python.exe -m src.features.public_disease_benchmarks
```

The UCI pages state CC BY 4.0. NHANES is CDC/NCHS public-use data; follow its data-use agreement, citation, and analytic guidance. Source citations and checksums are included in the generated manifest.

## Train and Compare

Run the shared five-family comparison (Logistic Regression, Random Forest, XGBoost, Linear SVM, and MLP) on these cohorts:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models `
  --dataset public-benchmarks `
  --candidate-dir models/public_benchmark_candidates `
  --output reports/public-disease-model-comparison.json `
  --markdown-output docs/reports/public-disease-model-comparison.md `
  --chart-output reports/figures/public-disease-model-comparison.png
```

The run selects binary candidates by validation PR-AUC, chooses any decision threshold on validation data, and reports test metrics separately. Candidate pipelines are isolated from production/serving artifacts. The Parkinson group split and grouped logistic cross-validation keep each parsed prefix within one partition/fold, but the unresolved prefix discrepancy prevents confirming that every person's recordings stay together. UCI's page also lists 197 instances in its summary while describing 195 recordings; the local prepared data contains 195.

Current validation leaders and test PR-AUC:

| Task | Validation leader | Validation PR-AUC | Test PR-AUC |
|---|---|---:|---:|
| `uci_liver` | Random Forest | 0.9026 | 0.8982 |
| `uci_parkinsons` | Logistic Regression (tie with Linear SVM) | 1.0000 | 0.9426 |
| `uci_breast` | Logistic Regression | 0.9939 | 0.9981 |
| `nhanes_anemia` | Logistic Regression | 0.9998 | 0.9979 |

These validation-selected winners are not evidence that the models are clinically useful. Small/specialized datasets, label construction from closely related measurements, and same-source random splits can produce optimistic results. Confirm results on independent, appropriately matched cohorts before making generalization claims or promoting any artifact to a user-facing tool.

## Primary Sources

- [UCI ILPD](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset)
- [UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons)
- [UCI Breast Cancer Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [CDC/NCHS Continuous NHANES](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx)
- [NHANES analytic guidance](https://wwwn.cdc.gov/nchs/nhanes/analyticguidelines.aspx)
- [WHO hemoglobin cutoff guideline](https://www.who.int/publications/i/item/9789240088542)