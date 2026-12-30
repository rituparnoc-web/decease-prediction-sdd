# Phase 2F report: Parkinson training-fold explanation stability

Status: completed. This is a descriptive, training-only explanation of two
Phase 2C model families on grouped outer scoring folds from the historical
training partition. It does not create independent validation/test evidence,
select a production model, or establish causal effects.

## Design and verification

- Frozen protocol SHA-256:
  `12bd7d72a6856d9cea0b510ac7fd1f5143509df5a95bb7fdb1b52c15b18ce130`.
- Models: Phase 2C saved Logistic Regression and Random Forest pipelines,
  three seeds (`42`, `101`, `211`) by three grouped outer folds each.
- Data: only the 132 historical training rows (102 positive / 30 negative)
  entered the new replay and explanation calculations. `subject_id` was
  grouping metadata, never a predictor. No historical validation/test rows
  were used or scored.
- The Phase 2C final manifest and all its 14 input / 56 output hashes were
  verified; the frozen historical split and all nine grouped fold plans were
  reconstructed and matched. The Phase 2F run independently hashes its 28
  inputs and five outputs.
- All 18 saved model-fold probability vectors were within the registered
  absolute tolerance `2e-16`; row identities and targets matched exactly,
  as did all 18 saved AP fold metrics. The measured maximum probability
  difference was `1.1102230246251565e-16`.
- Protocol amendment audit: the first v1 replay attempted bitwise equality
  of reloaded probabilities with CSV values and stopped before any
  permutation. A training-only preflight across all 18 model-folds found
  small floating-point replay differences (maximum `1.1102230246251565e-16`)
  but exact row/target/AP agreement. Protocol v2 froze the `2e-16` probability
  tolerance before any permutation; the failed v1 run manifest was retained.
- No models were fitted. Each feature and each predeclared feature family
  received 20 deterministic permutations on every relevant outer fold:
  7,920 individual-feature and 1,800 feature-family AP evaluations.
- The archived Phase 2C fold AP values ranged from `0.827904` to `0.998538`
  for Logistic Regression and `0.858777` to `0.968579` for Random Forest.
  These small, repeated scoring folds differ in composition and are not an
  independent model comparison.

## Permutation importance

Importance is baseline AP minus AP after shuffling. Positive values mean AP
fell under permutation; negative values mean AP increased in that particular
fold/permutation. Feature means below average each feature's 20 permutation
drops within a fold, then average the nine fold means. “Top-5 folds” counts
folds where the feature ranked among the five largest drops; “positive folds”
counts folds with a positive mean drop. These are descriptive stability
counts, not inferential statistics.

### Logistic Regression

| Rank | Feature | Mean AP drop | Mean fold rank | Top-5 folds | Positive folds |
|---:|---|---:|---:|---:|---:|
| 1 | `NHR` | 0.02345 | 8.44 | 3/9 | 5/9 |
| 2 | `spread2` | 0.02229 | 2.78 | 8/9 | 8/9 |
| 3 | `spread1` | 0.00734 | 10.33 | 2/9 | 6/9 |
| 4 | `MDVP:APQ` | 0.00729 | 11.00 | 4/9 | 4/9 |
| 5 | `D2` | 0.00710 | 10.11 | 4/9 | 5/9 |
| 6 | `Shimmer:DDA` | 0.00606 | 12.89 | 1/9 | 6/9 |
| 7 | `Shimmer:APQ3` | 0.00599 | 11.56 | 1/9 | 6/9 |
| 8 | `MDVP:Shimmer(dB)` | 0.00464 | 9.11 | 2/9 | 6/9 |
| 9 | `DFA` | 0.00450 | 10.22 | 2/9 | 7/9 |
| 10 | `HNR` | 0.00447 | 12.67 | 3/9 | 4/9 |

| Feature family | Mean AP drop | SD across folds | Positive folds |
|---|---:|---:|---:|
| `shimmer` | 0.05014 | 0.04187 | 9/9 |
| `nonlinear_dynamics` | 0.03716 | 0.03462 | 8/9 |
| `noise_harmonics` | 0.02268 | 0.03121 | 6/9 |
| `jitter` | 0.00222 | 0.01248 | 5/9 |
| `frequency` | -0.00728 | 0.02643 | 3/9 |

### Random Forest

| Rank | Feature | Mean AP drop | Mean fold rank | Top-5 folds | Positive folds |
|---:|---|---:|---:|---:|---:|
| 1 | `MDVP:APQ` | 0.00997 | 6.67 | 4/9 | 6/9 |
| 2 | `spread2` | 0.00940 | 3.44 | 7/9 | 9/9 |
| 3 | `MDVP:Shimmer` | 0.00666 | 5.44 | 5/9 | 9/9 |
| 4 | `MDVP:Shimmer(dB)` | 0.00578 | 8.44 | 4/9 | 5/9 |
| 5 | `PPE` | 0.00565 | 7.00 | 5/9 | 7/9 |
| 6 | `Shimmer:APQ5` | 0.00428 | 9.56 | 4/9 | 6/9 |
| 7 | `spread1` | 0.00370 | 9.67 | 1/9 | 6/9 |
| 8 | `D2` | 0.00270 | 8.89 | 5/9 | 7/9 |
| 9 | `NHR` | 0.00155 | 11.33 | 2/9 | 6/9 |
| 10 | `MDVP:Fhi(Hz)` | 0.00154 | 12.22 | 3/9 | 4/9 |

| Feature family | Mean AP drop | SD across folds | Positive folds |
|---|---:|---:|---:|
| `shimmer` | 0.06801 | 0.03616 | 9/9 |
| `nonlinear_dynamics` | 0.01601 | 0.01851 | 7/9 |
| `jitter` | 0.00289 | 0.01460 | 5/9 |
| `frequency` | 0.00037 | 0.00682 | 5/9 |
| `noise_harmonics` | -0.00030 | 0.00410 | 3/9 |

The predeclared `shimmer` family had the largest mean grouped-permutation AP
drop for both estimators and a positive drop in all nine folds. `spread2` also
ranked comparatively consistently at the individual-feature level (top five
in 8/9 Logistic Regression folds and 7/9 Random Forest folds). Other
individual rankings were less stable: for example, Logistic Regression's
largest mean drop was `NHR`, but its mean fold rank was 8.44 and it was
positive in only 5/9 folds. Individual shuffling can understate shared
importance when correlated measures substitute for each other; joint
family shuffling answers a broader question and disrupts the family's
relationship with other predictors.

## Logistic Regression coefficient stability

Coefficients are for the saved fold pipeline after imputation and
fold-specific standardization. Values describe regularized conditional
log-odds association per one standard-deviation feature change; they are not
effects. The table shows the ten largest absolute median coefficients across
folds; all 22 feature-by-fold coefficients and selected `C` values are
preserved in the JSON output.

| Feature | Median coefficient | Range | Majority sign | Positive / negative folds |
|---|---:|---:|---|---:|
| `spread2` | 0.4346 | 0.0996 to 3.2459 | positive | 9 / 0 |
| `MDVP:APQ` | 0.1835 | -1.4810 to 1.0583 | positive | 8 / 1 |
| `MDVP:Fhi(Hz)` | -0.1717 | -0.5991 to 0.0005 | negative | 1 / 8 |
| `spread1` | 0.1557 | -0.1517 to 1.5541 | positive | 8 / 1 |
| `MDVP:Shimmer` | 0.1541 | 0.0704 to 0.4962 | positive | 9 / 0 |
| `MDVP:Shimmer(dB)` | 0.1481 | 0.0733 to 0.6996 | positive | 9 / 0 |
| `D2` | 0.1204 | 0.0794 to 1.0817 | positive | 9 / 0 |
| `PPE` | 0.1148 | -0.2925 to 0.4562 | positive | 8 / 1 |
| `HNR` | -0.1082 | -2.2252 to 0.7418 | negative | 2 / 7 |
| `MDVP:Flo(Hz)` | -0.1066 | -1.3890 to 0.1552 | negative | 2 / 7 |

The regularization setting varied across the nine saved Logistic Regression
pipelines (`C=0.01`: 3 folds; `0.1`: 3; `1.0`: 2; `10.0`: 1). Several
coefficients change sign or have wide ranges despite a majority direction,
consistent with substantial fold sensitivity and correlated predictors.
The sign stability of a coefficient is not interchangeable with permutation
reliance: for example, `NHR` has a positive coefficient in all nine folds,
but its individual permutation AP drop is positive in only five.

## Limits and interpretation

- The nine scoring folds are grouped by mechanically parsed recording
  prefixes, not verified participant identities. The unresolved UCI 31-person
  versus 32-parsed-prefix discrepancy remains.
- Each training row is scored once per repeat, so the nine fold summaries
  overlap in rows across seeds and are dependent. Reported standard
  deviations/ranks/counts are descriptive; no confidence intervals,
  significance tests, or independent-sample claims are made.
- Score folds are small. A negative permutation drop can arise from
  finite-sample variability and correlated features; it does not mean a
  feature is clinically protective.
- The source is one small UCI dataset; results do not establish clinical
  validity, causal effects, fairness, participant-level generalization, or
  external validity. Historical validation/test scores were already exposed
  in Phase 2C and are not revisited here.
- No explanation was used to alter a model, feature set, threshold, or
  production decision.

## Reproducibility artifacts

- Analyzer: [analyze_parkinsons_explanations.py](../../src/training/analyze_parkinsons_explanations.py).
- Focused tests: [test_parkinsons_explanation_stability.py](../../tests/test_parkinsons_explanation_stability.py).
- Protocol: [PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-PROTOCOL.md](../research/protocols/PHASE-2F-PARKINSONS-EXPLANATION-STABILITY-PROTOCOL.md).
- Versioned run directory:
  `C:/Users/ChatterR/.copilot/session-state/fb57d973-5646-437c-9b81-f24801a62a58/files/phase2f-parkinsons-explanation-stability-v2`.
- Final manifest SHA-256:
  `cd6cccc3a2dee2b113e9ae8e61db58cf848538916d2f77d2a8c5e38118291c63`.
- Result JSON SHA-256:
  `fe0887572e906d5a5169ffa6381b476289947081a7cbb4f8f26d6f9d762a203c`.
- Fold replay JSON SHA-256:
  `97a8499f2d9ca64708c233f02a51cc3d28391703e902abc84649c5625294cbe5`.
- Detailed fold explanations JSON SHA-256:
  `d803766397eef9769ec88b9dc35a97edc88cd41de45a1cddaf1e791b440078ce`.
