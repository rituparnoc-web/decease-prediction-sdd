# BRFSS Model Comparison

Logistic regression and fixed HistGradientBoosting baselines were evaluated on matching training, validation, and test rows. The third model adds healthcare-access/checkup-recency variables. Validation PR-AUC selects the serving model; test metrics are reported only after fitting and are not used for selection.

Primary model comparisons are unweighted. A separate survey-weighted HistGradientBoosting candidate uses _LLCPWT for fitting and weighted validation/test metrics. Weighted metrics use respondent weights but do not account for full BRFSS complex-design variance. The dataset remains cross-sectional and self-reported.

| Task | Model | Added features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 (0.5) | Test F1 (val threshold) | Test precision | Test recall | Brier | Fit seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brfss_diabetes | logistic_regression | - | 0.3841 | 0.3714 | 0.7942 | 0.4303 | 0.4392 | 0.3305 | 0.6542 | 0.1902 | 16.8 |
| brfss_diabetes | hist_gradient_boosting | - | 0.4055 | 0.3926 | 0.8033 | 0.4324 | 0.4489 | 0.3623 | 0.5900 | 0.1888 | 7.1 |
| brfss_diabetes | hist_gradient_boosting_access_features | PERSDOC3, MEDCOST1, CHECKUP1 | 0.4163 | 0.4049 | 0.8127 | 0.4418 | 0.4593 | 0.3604 | 0.6331 | 0.1849 | 6.4 |
| brfss_diabetes | hist_gradient_boosting_survey_weighted | PERSDOC3, MEDCOST1, CHECKUP1 | 0.4199 | 0.4242 | 0.8419 | 0.2393 | 0.4703 | 0.3785 | 0.6208 | 0.0892 | 9.2 |

Validation PR-AUC winner and promoted serving model: **hist_gradient_boosting_access_features_sigmoid_calibrated**. Logistic artifacts remain available as the baseline.

Additional-feature missingness and valid response-code counts:
- `PERSDOC3`: 4,613 missing (1.01%); codes `{'1.0': 242393, '2.0': 154558, '3.0': 56106, 'nan': 4613}`.
- `MEDCOST1`: 1,673 missing (0.37%); codes `{'1.0': 43363, '2.0': 412634, 'nan': 1673}`.
- `CHECKUP1`: 5,334 missing (1.17%); codes `{'1.0': 370023, '2.0': 39655, '3.0': 21480, '4.0': 18395, '8.0': 2783, 'nan': 5334}`.

Sigmoid calibration fit on training-only cross-validation: validation Brier 0.1834 -> 0.1044; promoted by validation Brier.

Stratified respondent-bootstrap 95% CIs (not survey-design based):

| Metric | 95% interval |
|---|---:|
| pr_auc | [0.3972, 0.4141] |
| roc_auc | [0.8092, 0.8166] |
| f1 | [0.4540, 0.4661] |
| precision | [0.3558, 0.3657] |
| recall | [0.6253, 0.6426] |
| brier_score | [0.1044, 0.1058] |

Test subgroup results at the validation-selected threshold (unweighted):

| Grouping | Group | N | Positive prevalence | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sex | male | 31,494 | 15.482% | 0.4706 | 0.3650 | 0.6620 | 0.8179967522455307 | 0.42201476658214593 |
| sex | female | 34,797 | 14.358% | 0.4479 | 0.3556 | 0.6049 | 0.8069820172771889 | 0.38735370703043115 |
| age_band | 18-44 | 20,390 | 3.796% | 0.2132 | 0.2879 | 0.1693 | 0.8282994409984361 | 0.19411892673034045 |
| age_band | 45-64 | 20,741 | 16.870% | 0.4698 | 0.3717 | 0.6385 | 0.7900615232038558 | 0.41359241780741596 |
| age_band | 65+ | 25,160 | 22.254% | 0.4716 | 0.3572 | 0.6939 | 0.7329041509170587 | 0.4200289373745433 |

| brfss_heart | logistic_regression | - | 0.3107 | 0.3144 | 0.8243 | 0.3442 | 0.3889 | 0.3084 | 0.5265 | 0.1789 | 15.0 |
| brfss_heart | hist_gradient_boosting | - | 0.3158 | 0.3214 | 0.8273 | 0.3435 | 0.3921 | 0.3188 | 0.5091 | 0.1781 | 9.8 |
| brfss_heart | hist_gradient_boosting_access_features | PERSDOC3, MEDCOST1, CHECKUP1 | 0.3258 | 0.3322 | 0.8334 | 0.3516 | 0.3958 | 0.3064 | 0.5587 | 0.1748 | 8.5 |
| brfss_heart | hist_gradient_boosting_survey_weighted | PERSDOC3, MEDCOST1, CHECKUP1 | 0.2968 | 0.3052 | 0.8523 | 0.0430 | 0.3633 | 0.2799 | 0.5175 | 0.0536 | 5.0 |

Validation PR-AUC winner and promoted serving model: **hist_gradient_boosting_access_features_sigmoid_calibrated**. Logistic artifacts remain available as the baseline.

Additional-feature missingness and valid response-code counts:
- `PERSDOC3`: 4,613 missing (1.01%); codes `{'1.0': 242393, '2.0': 154558, '3.0': 56106, 'nan': 4613}`.
- `MEDCOST1`: 1,673 missing (0.37%); codes `{'1.0': 43363, '2.0': 412634, 'nan': 1673}`.
- `CHECKUP1`: 5,334 missing (1.17%); codes `{'1.0': 370023, '2.0': 39655, '3.0': 21480, '4.0': 18395, '8.0': 2783, 'nan': 5334}`.

Sigmoid calibration fit on training-only cross-validation: validation Brier 0.1759 -> 0.0725; promoted by validation Brier.

Stratified respondent-bootstrap 95% CIs (not survey-design based):

| Metric | 95% interval |
|---|---:|
| pr_auc | [0.3244, 0.3449] |
| roc_auc | [0.8296, 0.8379] |
| f1 | [0.3893, 0.4037] |
| precision | [0.3010, 0.3135] |
| recall | [0.5474, 0.5713] |
| brier_score | [0.0713, 0.0724] |

Test subgroup results at the validation-selected threshold (unweighted):

| Grouping | Group | N | Positive prevalence | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sex | male | 32,209 | 11.503% | 0.4301 | 0.3201 | 0.6551 | 0.8324239456128609 | 0.36960085095203266 |
| sex | female | 35,661 | 7.417% | 0.3374 | 0.2803 | 0.4238 | 0.8247439003051966 | 0.2723912013881463 |
| age_band | 18-44 | 20,816 | 1.446% | 0.0453 | 0.1538 | 0.0266 | 0.8007234800239351 | 0.0799506710954224 |
| age_band | 45-64 | 21,591 | 7.410% | 0.3203 | 0.2746 | 0.3844 | 0.7977656976889601 | 0.23419002579543252 |
| age_band | 65+ | 25,463 | 17.472% | 0.4259 | 0.3149 | 0.6575 | 0.7421023441692738 | 0.3727572712220256 |

| brfss_kidney | logistic_regression | - | 0.1584 | 0.1696 | 0.7912 | 0.2064 | 0.2508 | 0.1748 | 0.4437 | 0.1924 | 8.9 |
| brfss_kidney | hist_gradient_boosting | - | 0.1645 | 0.1718 | 0.7946 | 0.2030 | 0.2572 | 0.1906 | 0.3955 | 0.1909 | 3.2 |
| brfss_kidney | hist_gradient_boosting_access_features | PERSDOC3, MEDCOST1, CHECKUP1 | 0.1744 | 0.1785 | 0.8015 | 0.2091 | 0.2599 | 0.1769 | 0.4895 | 0.1875 | 4.0 |
| brfss_kidney | hist_gradient_boosting_survey_weighted | PERSDOC3, MEDCOST1, CHECKUP1 | 0.1601 | 0.1685 | 0.8150 | 0.0000 | 0.2581 | 0.1837 | 0.4336 | 0.0366 | 3.6 |

Validation PR-AUC winner and promoted serving model: **hist_gradient_boosting_access_features_sigmoid_calibrated**. Logistic artifacts remain available as the baseline.

Additional-feature missingness and valid response-code counts:
- `PERSDOC3`: 4,613 missing (1.01%); codes `{'1.0': 242393, '2.0': 154558, '3.0': 56106, 'nan': 4613}`.
- `MEDCOST1`: 1,673 missing (0.37%); codes `{'1.0': 43363, '2.0': 412634, 'nan': 1673}`.
- `CHECKUP1`: 5,334 missing (1.17%); codes `{'1.0': 370023, '2.0': 39655, '3.0': 21480, '4.0': 18395, '8.0': 2783, 'nan': 5334}`.

Sigmoid calibration fit on training-only cross-validation: validation Brier 0.1888 -> 0.0460; promoted by validation Brier.

Stratified respondent-bootstrap 95% CIs (not survey-design based):

| Metric | 95% interval |
|---|---:|
| pr_auc | [0.1705, 0.1874] |
| roc_auc | [0.7958, 0.8082] |
| f1 | [0.2510, 0.2666] |
| precision | [0.1705, 0.1817] |
| recall | [0.4721, 0.5041] |
| brier_score | [0.0455, 0.0459] |

Test subgroup results at the validation-selected threshold (unweighted):

| Grouping | Group | N | Positive prevalence | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sex | male | 32,328 | 4.736% | 0.2516 | 0.1717 | 0.4709 | 0.8094928088014545 | 0.16486036165680248 |
| sex | female | 36,026 | 5.640% | 0.2661 | 0.1809 | 0.5034 | 0.7936998217957869 | 0.19047696853601065 |
| age_band | 18-44 | 20,835 | 1.440% | 0.1174 | 0.1422 | 0.1000 | 0.7579696453209965 | 0.06994678353865416 |
| age_band | 45-64 | 21,748 | 4.442% | 0.2484 | 0.1775 | 0.4141 | 0.7945885992277519 | 0.16063338008849454 |
| age_band | 65+ | 25,771 | 8.913% | 0.2713 | 0.1778 | 0.5721 | 0.7245128587139212 | 0.19652073502480016 |

## Interpretation

A sigmoid calibrator is fit using training-only cross-validation and promoted only when validation Brier score improves. Brier scores are reported on validation/test data. Threshold-derived metrics use validation-selected thresholds; weighted candidates are a sensitivity analysis and do not automatically replace the unweighted validation-PR-AUC winner.
