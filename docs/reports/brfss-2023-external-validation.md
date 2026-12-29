# BRFSS 2023 External-Year Validation

This is a historical cross-year transportability check: models and thresholds were selected on 2024 and evaluated on 2023 without retuning. It is not prospective validation, and BRFSS is repeated cross-sectional self-report data.

2023 records: 433,323
Source SHA-256: `078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1`

| Task | Model | Threshold | Eligible N | Prevalence (unweighted) | PR-AUC unweighted | PR-AUC weighted | ROC-AUC unweighted | F1 frozen threshold (unweighted) | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brfss_diabetes | hist_gradient_boosting_access_features_sigmoid_calibrated | 0.2335 | 418,492 | 14.286% | 0.4068 | 0.4170 | 0.8180 | 0.4576 | 0.3566 | 0.6384 |
| brfss_heart | hist_gradient_boosting_access_features_sigmoid_calibrated | 0.1966 | 428,738 | 8.469% | 0.3040 | 0.2882 | 0.8321 | 0.3747 | 0.2827 | 0.5553 |
| brfss_kidney | hist_gradient_boosting_access_features_sigmoid_calibrated | 0.1153 | 431,431 | 4.764% | 0.1672 | 0.1518 | 0.8005 | 0.2450 | 0.1646 | 0.4789 |

Detailed unweighted and survey-weighted confusion matrices, default-threshold results, frozen-threshold results, Brier scores, and calibration bins are in `reports/brfss-2023-external-validation.json`.
