# Dataset Assessment and Recommendation

**Research date:** 2026-10-05  
**Purpose:** assess the datasets currently checked into this project, identify larger credible alternatives, and recommend a defensible dataset scope for a dissertation-scale study.

## Executive Recommendation

Use the CDC's **2024 Behavioral Risk Factor Surveillance System (BRFSS) annual respondent file** as the primary large cohort. It contains **457,670 respondent records** and the annual core includes self-reported diabetes, coronary heart disease/heart attack, and kidney disease fields in the same survey release. This enables three related binary classification experiments on a consistent population and feature collection process, rather than combining unrelated small datasets.

Use **2023 BRFSS as a separate temporal validation dataset** (433,323 records), after harmonizing variable definitions and checking both releases' documentation. Do not concatenate years without accounting for year effects, changed questions, weighting, and the CDC's release notes. The two releases together represent 890,993 respondent records before eligibility and missing-label filtering, but they are not one already-harmonized dataset.

BRFSS is a large, public-use survey, not a longitudinal clinical record. Frame the tasks as prediction/classification of **self-reported prior diagnosis**, not prospective disease onset or clinical diagnosis. If the dissertation specifically requires laboratory-confirmed disease or longitudinal clinical outcomes, pursue NHANES or credentialed PhysioNet data instead; those options bring more data engineering and/or access overhead.

There is no universal IISc dissertation minimum row count that can be established from these dataset pages. A 457k-record primary cohort, explicit label eligibility rules, survey-aware evaluation, and independent year-based validation is a defensible scale. Final usable sample sizes must be reported per outcome after label and feature filtering; raw row count alone is not sufficient.

## Current Project Data

Counts below were measured directly from the three files under `data/raw`. The training artifacts confirm that CKD has two rows removed because their target is invalid or missing.

| Dataset in repo | Raw rows | Raw columns | Target distribution | Assessment |
|---|---:|---:|---|---|
| Diabetes (`diabetes.csv`) | 768 | 9 | `Outcome`: 500 negative, 268 positive | Too small for a strong standalone study; only 8 input variables and a simple binary task. |
| Heart (`heart_disease_uci.csv`) | 920 | 16 | `num`: 411 class 0, 265 class 1, 109 class 2, 107 class 3, 28 class 4 | Small, imbalanced five-class task. The smallest class has only 28 examples before splitting, limiting reliable class-specific evaluation. |
| Kidney (`ckd-dataset-v2.csv`) | 202 | 29 | `class`: 128 CKD, 72 not-CKD, 1 noisy `discrete`, 1 missing | Only 200 rows enter training. The project already excludes `affected` because it is an inverse target proxy, which is an important leakage warning. |

The existing datasets are useful as small baselines and for keeping the current pipeline exercised, but they are not enough on their own to support strong generalization claims. The repository also does not currently keep consistent source citations or license/provenance metadata beside these raw CSVs; record that information before redistributing them or relying on them as the main research cohort.

## Candidate Datasets Reviewed

| Candidate | Size and relevant outcomes | Access / fit | Recommendation |
|---|---|---|---|
| **CDC BRFSS 2024** | 457,670 records. The core file includes `DIABETE4`, `CVDINFR4`, `CVDCRHD4`, and `CHCKDNY2`; the official layout also identifies `_MICHD` as a derived coronary-heart-disease-or-myocardial-infarction indicator. | CDC provides ASCII and SAS transport downloads plus codebooks and weighting documentation. Core fields support three related self-reported diagnosis tasks. Survey design and weights must be respected. | **Primary choice.** Large, one-year common cohort, suitable for three parallel binary outcomes. Validate exact response codes and missingness against the release codebook. |
| **CDC BRFSS 2023** | 433,323 records. Its core layout includes the same diabetes, heart disease/attack, and kidney disease variables. | Same annual public-use structure. CDC notes that survey data are modified and that omissions can appear as inconsistent/missing values; check release notes before harmonizing with 2024. | **Use for temporal validation**, not automatic pooling. Train on 2023/test on 2024 or reverse only if the research protocol justifies the direction. |
| **UCI CDC Diabetes Health Indicators** | 253,680 records, with a diabetes target and survey/demographic/health indicators. Includes a heart disease/attack attribute, but is not a CKD prediction dataset and the heart field is an input, not the target. | Convenient curated benchmark. UCI directs users to the linked source for licensing/acknowledgement terms, so verify the original terms before redistribution. The UCI page describes the data as based on BRFSS 2015. | Good diabetes-only benchmark or comparison dataset; not the best single replacement for this three-condition project. |
| **UCI Diabetes 130-US Hospitals (1999-2008)** | 101,766 inpatient encounters and 47 features; outcome is readmission within 30 days among patients already diagnosed with diabetes. | UCI dataset with a stated CC BY 4.0 license. Contains repeated encounters/patient identifiers and substantial preprocessing choices. | Strong alternative dissertation task for **readmission prediction**, but it changes the research question and should not be treated as diabetes diagnosis data. Keep patient-level grouping to avoid encounter leakage. |
| **Continuous NHANES** | Repeated two-year cycles since 1999. Combines questionnaire, examination, and laboratory components; diabetes and kidney outcomes can be defined using diagnosed status and/or measurements such as HbA1c and kidney markers. | Public CDC/NCHS data and documentation. It is distributed as multiple component files, requires participant-ID joins, complex survey design handling, and cycle-specific harmonization. A pooled analysis can reach a useful tens-of-thousands scale, but exact eligible N depends on cycles and endpoint definitions. | **Best alternative when measured clinical biomarkers matter more than maximum sample size.** Define clinically defensible labels and pool compatible cycles; do not assume every cycle/component contains every measurement. |
| **MIMIC-IV v3.1** | 364,627 unique people, 546,028 hospitalizations, and 94,458 ICU stays in the documented v3.0 counts; hospital and ICU records include diagnoses, labs, medications, and outcomes. | Restricted PhysioNet access requires credentialing, CITI training, and a signed data-use agreement. Single-center ED/ICU/hospital EHR population; substantial cohort construction and leakage control needed. | High-value advanced option if access and clinical-record expertise are available. More suitable for a focused hospital outcome study than a broad three-disease screening comparison. |
| **eICU Collaborative Research Database v2.0** | More than 200,000 ICU admissions, over 139,000 unique patients, 208 hospitals, and 335 units, collected during 2014-2015. Includes diagnoses, vitals, labs, treatments, and severity measures. | Restricted PhysioNet access with credentialing, CITI training, and DUA. Relational, multi-table data with differences in available interfaces across units. | Good multi-center ICU alternative for a focused acute-care prediction question; not a drop-in replacement for the current tabular disease-classification targets. |
| **UCI ILPD** | 583 patient rows, 10 predictors, 416 liver-positive and 167 liver-negative labels. | Public UCI benchmark; source states CC BY 4.0. Small regional dataset with missing predictors. | Useful exploratory liver classification benchmark, not an independent clinical validation cohort. |
| **UCI Parkinsons** | 195 voice recordings; UCI describes 31 participants. The downloaded archive yields 32 parsed subject IDs; labels are consistent within each observed ID. | Public UCI benchmark; source states CC BY 4.0. Repeated recordings require subject-level splitting. | Useful signal-processing benchmark for Parkinson's voice classification, but not routine patient medical parameters and not a robust population validation set. |
| **UCI Breast Cancer Wisconsin (Diagnostic)** | 569 cases, 30 numerical measurements from digitized fine-needle aspirate images, malignant/benign labels. | Public UCI benchmark; source states CC BY 4.0. | Suitable for a narrow image-derived diagnostic classification benchmark; its features do not match the proposed generic medical questionnaire input. |
| **NHANES 2021-2023 anemia cohort** | 5,710 eligible adults in the prepared cohort; anemia is threshold-derived from measured hemoglobin. | Public CDC/NCHS component files. Requires demographic/CBC joins, documented cutoffs and pregnancy handling; complex sample weights are not used in the current model comparison. | Useful measured-biomarker classification task, but same-visit CBC indices can reconstruct the hemoglobin-defined label. Do not claim future anemia risk or population-representative performance from unweighted metrics. |

## Recommended Study Design

1. **Primary cohort:** download one official BRFSS release (2024) and its matching codebook, layout, overview, and weighting documentation. Preserve a source/version manifest and the original file checksum.
2. **Outcomes:** define separate binary endpoints from `DIABETE4`, `_MICHD` (or its documented source fields), and `CHCKDNY2`. Recode only valid yes/no answers. Exclude prediabetes, pregnancy-only diabetes, refused, don't-know, and other nonbinary responses from the relevant endpoint rather than treating them as negative or imputing targets.
3. **Features:** choose a fixed set of common demographic, behavior, and general-health inputs before modeling. Exclude IDs, survey design variables as predictive features, and any variables that directly encode the endpoint or its treatment/management. Document whether other diagnosed conditions are allowed as predictors; they can inflate apparent predictive performance and change the intended use.
4. **Evaluation:** report per-endpoint eligible N, positive/negative counts, missingness, and class prevalence. Use a held-out geographic or year-based evaluation and, where the estimator/metric supports it, BRFSS survey weights. Report discrimination, calibration, class-sensitive metrics, and subgroup performance; compare weighted and unweighted results where meaningful.
5. **Temporal check:** after harmonization, hold out 2024 as an independent year from 2023 (or follow a preregistered alternative). Do not use rows from the same respondent across splits if cross-year files can be linked or repeated respondents are possible.
6. **Scope statement:** results estimate associations/classification of survey-reported prior diagnoses in a population sample. BRFSS is cross-sectional and self-reported; it cannot establish disease onset timing or support clinical diagnosis.
7. **Retain existing datasets:** keep current diabetes/heart/CKD sources as legacy baseline benchmarks, clearly label their small sample sizes, and do not blend records across them with BRFSS. The datasets have different populations, feature semantics, and outcome definitions.

Before fixing the final cohort, verify the CDC release's exact code mappings and calculate usable row counts and positive counts for each endpoint after filtering. If any target has too few valid positives for the chosen split and subgroup evaluation, change the study design or use a compatible additional BRFSS year rather than oversampling the test set.

## Sources

- [CDC BRFSS 2024 annual data, download, and release notes](https://www.cdc.gov/brfss/annual_data/annual_2024.html)
- [CDC BRFSS 2024 variable layout](https://www.cdc.gov/brfss/annual_data/2024/llcp_varlayout_24_onecolumn.html)
- [CDC BRFSS 2024 calculated-variable summary matrix](https://www.cdc.gov/brfss/annual_data/2024/summary_matrix_24.html)
- [CDC BRFSS 2023 annual data, download, and release notes](https://www.cdc.gov/brfss/annual_data/annual_2023.html)
- [CDC BRFSS 2023 variable layout](https://www.cdc.gov/brfss/annual_data/2023/llcp_varlayout_23_onecolumn.html)
- [CDC BRFSS questionnaire information](https://www.cdc.gov/brfss/questionnaires/index.htm)
- [UCI CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
- [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- [CDC Continuous NHANES](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx)
- [PhysioNet MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)
- [PhysioNet eICU Collaborative Research Database v2.0](https://physionet.org/content/eicu-crd/2.0/)