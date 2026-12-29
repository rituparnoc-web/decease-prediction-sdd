# BRFSS 2024 EDA and Preparation

Source: [CDC BRFSS 2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html)

Rows: 457,670; selected raw columns loaded: 19
Source-file SHA-256: `652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6`

## Outcomes

| Task | Source variable | Eligible rows | Excluded rows | No | Yes | Unweighted prevalence | Survey-weighted prevalence |
|---|---|---:|---:|---:|---:|---:|---:|
| brfss_diabetes | `DIABETE4` | 441,934 | 15,736 | 376,125 | 65,809 | 14.891% | 12.981% |
| brfss_heart | `_MICHD` | 452,464 | 5,206 | 410,126 | 42,338 | 9.357% | 6.801% |
| brfss_kidney | `CHCKDNY2` | 455,691 | 1,979 | 431,939 | 23,752 | 5.212% | 4.125% |

![Target counts](figures/brfss_2024_target_counts.png)

## Preparation and Features

Each outcome is written to a separate target-specific CSV. Respondents from BRFSS are not appended to the legacy Pima, heart, or CKD files.

- Diabetes is positive for `DIABETE4=1` and negative for `DIABETE4=3`; pregnancy-only diabetes, prediabetes, and nonresponse values are excluded.
- Heart disease is positive/negative from the CDC-derived `_MICHD` variable (`1`/`2`).
- Kidney disease is positive/negative from `CHCKDNY2` (`1`/`2`).
- `_AGE80`, `PHYSHLTH`, `MENTHLTH`, and `_BMI5` are numeric. BMI is converted from the CDC hundredths scale; code `88` for unhealthy days becomes zero, while nonresponse/invalid values become missing.
- Coded categorical predictors are restricted to documented valid ranges; nonresponse codes become missing and will be imputed inside the training pipeline.
- Predictors exclude disease outcome fields, IDs, and survey weights. `_LLCPWT` is retained only for weighted EDA and later excluded by the model schema.

Numeric features: _AGE80, PHYSHLTH, MENTHLTH, _BMI5

Categorical features: GENHLTH, EXERANY2, _SMOKER3, SEXVAR, EDUCA, INCOME3, EMPLOY1, _RACE

### Feature Missingness

| Feature | Missing / recoded nonresponse |
|---|---:|
| `INCOME3` | 87,423 (19.10%) |
| `_BMI5` | 43,037 (9.40%) |
| `_SMOKER3` | 32,022 (7.00%) |
| `PHYSHLTH` | 11,067 (2.42%) |
| `_RACE` | 9,103 (1.99%) |
| `EMPLOY1` | 8,402 (1.84%) |
| `MENTHLTH` | 8,156 (1.78%) |
| `EDUCA` | 2,363 (0.52%) |
| `EXERANY2` | 1,315 (0.29%) |
| `GENHLTH` | 1,310 (0.29%) |
| `_AGE80` | 0 (0.00%) |
| `SEXVAR` | 0 (0.00%) |

![Feature missingness](figures/brfss_2024_feature_missingness.png)

### Numeric Summary

| Statistic | _AGE80 | PHYSHLTH | MENTHLTH | _BMI5 |
|---|---:|---:|---:|---:|
| count | 457,670.000 | 446,603.000 | 449,514.000 | 414,633.000 |
| mean | 55.085 | 4.608 | 4.415 | 28.557 |
| std | 18.128 | 8.930 | 8.360 | 6.586 |
| min | 18.000 | 0.000 | 0.000 | 12.000 |
| 25% | 40.000 | 0.000 | 0.000 | 24.140 |
| 50% | 58.000 | 0.000 | 0.000 | 27.440 |
| 75% | 71.000 | 4.000 | 5.000 | 31.750 |
| max | 80.000 | 30.000 | 30.000 | 99.840 |

![Numeric feature distributions](figures/brfss_2024_numeric_distributions.png)

### Categorical Level Frequencies

| Feature | Code | Respondents |
|---|---:|---:|
| `GENHLTH` | 1.0 | 64,217 |
| `GENHLTH` | 2.0 | 145,791 |
| `GENHLTH` | 3.0 | 156,229 |
| `GENHLTH` | 4.0 | 67,919 |
| `GENHLTH` | 5.0 | 22,204 |
| `GENHLTH` | missing | 1,310 |
| `EXERANY2` | 1.0 | 350,061 |
| `EXERANY2` | 2.0 | 106,294 |
| `EXERANY2` | missing | 1,315 |
| `_SMOKER3` | 1.0 | 33,118 |
| `_SMOKER3` | 2.0 | 13,976 |
| `_SMOKER3` | 3.0 | 119,598 |
| `_SMOKER3` | 4.0 | 258,956 |
| `_SMOKER3` | missing | 32,022 |
| `SEXVAR` | 1.0 | 217,487 |
| `SEXVAR` | 2.0 | 240,183 |
| `EDUCA` | 1.0 | 723 |
| `EDUCA` | 2.0 | 9,226 |
| `EDUCA` | 3.0 | 17,200 |
| `EDUCA` | 4.0 | 115,877 |
| `EDUCA` | 5.0 | 120,732 |
| `EDUCA` | 6.0 | 191,549 |
| `EDUCA` | missing | 2,363 |
| `INCOME3` | 1.0 | 10,258 |
| `INCOME3` | 2.0 | 10,542 |
| `INCOME3` | 3.0 | 13,662 |
| `INCOME3` | 4.0 | 19,841 |
| `INCOME3` | 5.0 | 41,702 |
| `INCOME3` | 6.0 | 49,686 |
| `INCOME3` | 7.0 | 60,709 |
| `INCOME3` | 8.0 | 51,700 |
| `INCOME3` | 9.0 | 55,778 |
| `INCOME3` | 10.0 | 26,675 |
| `INCOME3` | 11.0 | 29,694 |
| `INCOME3` | missing | 87,423 |
| `EMPLOY1` | 1.0 | 186,378 |
| `EMPLOY1` | 2.0 | 39,146 |
| `EMPLOY1` | 3.0 | 8,953 |
| `EMPLOY1` | 4.0 | 10,812 |
| `EMPLOY1` | 5.0 | 17,832 |
| `EMPLOY1` | 6.0 | 11,473 |
| `EMPLOY1` | 7.0 | 146,916 |
| `EMPLOY1` | 8.0 | 27,758 |
| `EMPLOY1` | missing | 8,402 |
| `_RACE` | 1.0 | 329,346 |
| `_RACE` | 2.0 | 35,172 |
| `_RACE` | 3.0 | 6,460 |
| `_RACE` | 4.0 | 12,646 |
| `_RACE` | 5.0 | 2,074 |
| `_RACE` | 6.0 | 3,737 |
| `_RACE` | 7.0 | 10,486 |
| `_RACE` | 8.0 | 48,646 |
| `_RACE` | missing | 9,103 |

### Numeric Features by Outcome

Unweighted descriptive means and medians; these are not adjusted effect estimates.

| Task | Feature | Mean (no) | Mean (yes) | Median (no) | Median (yes) |
|---|---|---:|---:|---:|---:|
| brfss_diabetes | `_AGE80` | 53.321 | 64.694 | 55.000 | 67.000 |
| brfss_diabetes | `PHYSHLTH` | 3.959 | 7.995 | 0.000 | 2.000 |
| brfss_diabetes | `MENTHLTH` | 4.256 | 5.006 | 0.000 | 0.000 |
| brfss_diabetes | `_BMI5` | 27.950 | 31.476 | 26.960 | 30.340 |
| brfss_heart | `_AGE80` | 53.644 | 68.300 | 56.000 | 71.000 |
| brfss_heart | `PHYSHLTH` | 4.074 | 9.409 | 0.000 | 2.000 |
| brfss_heart | `MENTHLTH` | 4.310 | 5.244 | 0.000 | 0.000 |
| brfss_heart | `_BMI5` | 28.474 | 29.286 | 27.410 | 28.250 |
| brfss_kidney | `_AGE80` | 54.421 | 66.701 | 57.000 | 70.000 |
| brfss_kidney | `PHYSHLTH` | 4.290 | 10.142 | 0.000 | 3.000 |
| brfss_kidney | `MENTHLTH` | 4.335 | 5.705 | 0.000 | 0.000 |
| brfss_kidney | `_BMI5` | 28.481 | 29.852 | 27.410 | 28.700 |

## Interpretation Notes

BRFSS is cross-sectional and self-reported. These models classify reported prior diagnoses, not future onset or clinical diagnosis. Outcomes have different eligible row counts; compare each task on its own held-out split. Weighted prevalence is descriptive and does not make the unweighted logistic training procedure survey-design-adjusted.
