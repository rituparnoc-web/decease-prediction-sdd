# Phase 2C report: Parkinson's recording-prefix grouped evaluation

Status: completed with a documented run-manifest bookkeeping correction.
Evaluation date: 2026-12-30. This is exploratory same-source model-development
evidence; it is not participant-verified, clinical, prospective, or external
validation.

## Executive findings

- On the 132-row historical training partition, 3-repeat nested
  recording-prefix grouped CV produced mean outer-fold average precision
  (AP) from 0.8625 to 0.9358. Random Forest had the highest mean AP, but
  Logistic Regression led two repeat seeds and MLP led one. No family won
  consistently and no candidate was selected or promoted.
- The F1-selected operating points had low mean specificity: 0.0463 for
  Random Forest, 0.0648 for XGBoost, 0.0926 for Linear SVM, 0.2315 for
  Logistic Regression, and 0.3241 for MLP. Mean fold F1 was 0.8455-0.8655,
  below the training-cohort always-positive F1 of 0.8718; the always-positive
  rule itself has zero specificity. The apparent F1 is therefore not a useful
  stand-alone success criterion.
- Group-bootstrap intervals are broad and overlap substantially. These are
  conditional on the fitted cross-validation predictions and fold assignment;
  they do not establish which family generalizes better.
- The data do not support participant-level claims: UCI describes 31 people,
  whereas the current numeric-suffix name parser yields 32 consistent-label
  prefixes. All new Phase 2C fits and scores were restricted to the historic
  training rows. No new historical validation/test metric was produced.

## Registered question and design

Protocol: [Phase 2C frozen protocol](../research/protocols/PHASE-2C-PARKINSONS-EVALUATION-PROTOCOL.md),
SHA-256 `c4932ff216b107401094d5e028701efd68d4d06b37022e3b9b2c23b3f092b7cd`.
The 3-outer/3-inner design failed class-support preflight; the registered
3-outer/2-inner design passed on all 9 planned outer folds before fitting.

The prepared UCI cohort has 195 recordings, 147 Parkinson's / 48 healthy
recordings, 22 predictors and no missing cells. The historical group holdout
contains 132 training recordings/22 parsed prefixes, 30 validation
recordings/5 prefixes, and 33 test recordings/5 prefixes. Training has
102 positive / 30 negative rows across 17 / 5 prefixes. The only model
features were the 22 voice-measurement predictors; `subject_id` was used only
as a split group.

Each of three seeds (42, 101, 211) defined three stratified group-exclusive
outer folds. Each outer training portion used two stratified group-exclusive
inner folds. Logistic C was selected from `{0.01, 0.1, 1, 10, 100}` by mean
inner-fold F1; all families selected the operating threshold from inner OOF
scores using the existing highest-threshold-among-F1-ties rule. Outer scores
were generated once. AP and ROC-AUC are **unweighted means of the three
outer-fold metrics**, not pooled cross-fold scores, because score scales vary
between fitted folds (especially Linear SVM margins). Fold SDs below are
descriptive and the overlapping folds are not independent inferential units.

Five existing families were evaluated: Logistic Regression, Random Forest,
XGBoost, Linear SVM and MLP. Preprocessing remained within model pipelines.
No probability calibrator was fit; SVM margins are not probabilities, so
SVM Brier score is not applicable.

## Results

AP, ROC-AUC, F1, sensitivity, specificity and Brier show the mean across nine
outer folds, sample SD across those folds, and the min-max fold range. The
3-seed macro-fold AP/F1 means are the values summarized in the executive
findings. Specificity and sensitivity are computed at the
inner-OOF-selected threshold.

| Family | AP mean (SD; range) | ROC-AUC mean (SD; range) | F1 mean (SD; range) | Sensitivity mean (SD; range) | Specificity mean (SD; range) | Brier mean (SD; range) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9358 (0.0383; 0.8588-0.9686) | 0.7724 (0.0949; 0.6227-0.8972) | 0.8528 (0.0591; 0.7273-0.9231) | 0.9531 (0.0857; 0.8000-1.0000) | 0.0463 (0.1111; 0.0000-0.3333) | 0.1700 (0.0469; 0.1296-0.2691) |
| Logistic Regression | 0.9306 (0.0561; 0.8279-0.9985) | 0.7892 (0.1408; 0.5370-0.9954) | 0.8456 (0.0623; 0.7576-0.9474) | 0.9025 (0.1058; 0.7500-1.0000) | 0.2315 (0.2693; 0.0000-0.8333) | 0.1784 (0.0506; 0.0989-0.2429) |
| XGBoost | 0.9184 (0.0690; 0.7880-0.9789) | 0.7680 (0.1257; 0.5486-0.9236) | 0.8455 (0.0524; 0.7826-0.9231) | 0.9395 (0.0869; 0.7500-1.0000) | 0.0648 (0.1303; 0.0000-0.3333) | 0.1664 (0.0693; 0.0923-0.2740) |
| MLP | 0.9030 (0.1176; 0.6604-0.9962) | 0.7728 (0.2114; 0.4972-0.9884) | 0.8542 (0.0859; 0.6774-0.9730) | 0.8981 (0.1370; 0.5833-1.0000) | 0.3241 (0.3266; 0.0000-0.7500) | 0.1690 (0.0850; 0.0732-0.3218) |
| Linear SVM | 0.8625 (0.0902; 0.6572-0.9671) | 0.6174 (0.1502; 0.3278-0.8148) | 0.8655 (0.0472; 0.7887-0.9231) | 0.9654 (0.0732; 0.7778-1.0000) | 0.0926 (0.1837; 0.0000-0.4167) | N/A |

| Family | Group-bootstrap 95% AP endpoint span | Group-bootstrap 95% ROC-AUC endpoint span | Group-bootstrap 95% F1 endpoint span |
|---|---:|---:|---:|
| Random Forest | 0.7456-0.9874 | 0.5467-0.9546 | 0.5983-0.9323 |
| Logistic Regression | 0.6954-0.9910 | 0.5339-0.9717 | 0.6305-0.9321 |
| XGBoost | 0.6483-0.9854 | 0.4483-0.9390 | 0.6325-0.9197 |
| MLP | 0.6644-0.9942 | 0.3914-0.9808 | 0.6343-0.9414 |
| Linear SVM | 0.5473-0.9560 | 0.2550-0.8475 | 0.6499-0.9419 |

Each bootstrap entry above is the **minimum lower endpoint to maximum upper
endpoint across three repeat-specific intervals**, not one pooled interval.
The resampling unit was the parsed prefix; every draw retained a prefix's
whole set of rows and computed metrics within outer folds, macro-averaging
folds with both classes. Each model/repeat retained 1,810-1,819 of 2,000
draws; invalid draws had fewer than two class-valid outer folds. The intervals
condition on model fits, thresholds and folds, and do not account for
hyperparameter/threshold selection, participant identity, or population
sampling.

The training-cohort no-skill AP and prevalence are both 0.7727. The
always-positive rule has accuracy 0.7727, F1 0.8718, sensitivity 1.0000 and
specificity 0; always-negative has accuracy 0.2273, F1 0 and specificity
1.0000. This baseline comparison is descriptive because it is computed on
the full training partition, whereas model scores summarize outer folds.
Selected thresholds varied across folds: 0.0171-0.4925 (Logistic
Regression), 0.0453-0.6266 (Random Forest), 0.0799-0.4925 (XGBoost),
0.1740-0.5331 (MLP), and -3.5861 to -0.2463 (Linear SVM). Probability
outputs and five-quantile reliability tables are descriptive only; none is
calibrated.

The mean-AP ordering is not a robust winner claim: Random Forest ranks first
by mean AP, while Logistic Regression has the highest AP in two repeat seeds
and MLP in one. Logistic C selection also varied across the nine outer folds
(0.01 selected three times, 0.1 three times, 1.0 twice, 10 once, 100 never).
No significance test was applied to dependent folds.

## Comparison with previously reported evidence

The existing public comparison had selected Logistic Regression threshold
0.2667 and reported validation AP 1.0000, then historical test AP 0.9426,
ROC-AUC 0.8770 and F1 0.7778. At that threshold it predicted all 33 historic
test recordings positive: specificity 0.0000 and confusion matrix
`[[0, 12], [0, 21]]`. These values are quoted from the archived report only;
Phase 2C did not fit or score on that validation/test partition. They are
prior exposed results, not a new independent test and not directly comparable
to the training-only repeated CV estimand.

## Provenance and reproducibility

- UCI Parkinsons, archive 174, DOI `10.24432/C59C74`; source archive SHA-256
  `9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab`.
- Prepared CSV SHA-256
  `1cb44608bb398b897d2b2891017262199a37e9e6a510a30977b356cae1a8e3a5`;
  re-preparing the archive matched the prepared table exactly.
- Python 3.14.0, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0,
  XGBoost 3.2.0. The exact evaluator code hash and all 14 input hashes are in
  the final run manifest.
- Run ID: `phase2c-parkinsons-v1`; run root:
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2c-parkinsons-v1`.
- Final manifest SHA-256:
  `4a78b45b674b972cdf0454b59d73d2b91f8b286c6a21caf8540d123319bb6b97`.
  All 14 input hashes and all 56 output hashes verified; no unmanifested
  outputs were found. Outputs include 45 fold pipelines, 45 fold-metric
  records, 1,980 outer OOF rows, 3,960 inner OOF rows, fold plan, no-skill
  baselines, reliability bins, group-bootstrap intervals and a summary plot.
- The 45 saved outer-fold pipelines were replayed on their registered outer
  score folds. Maximum absolute score difference from saved OOF predictions
  was `1.7763568394002505e-15`; every populated independently recomputed
  fold-metric value matched exactly (maximum difference `0.0`); every
  repeat's 132 outer predictions covered the historical training indices
  only.
- Synthetic Phase 2C tests: 3 passed. The pre-change full baseline was 74
  passed / 1 skipped; final full suite: 77 passed / 1 skipped in 46.92s.
- Execution command:
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2a-research-py314\Scripts\python.exe -m src.training.evaluate_parkinsons --run-root C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files`

### Warnings and audit correction

MLP reached its frozen 35-iteration limit without convergence in each fit.
Its inner-fit batch size was clipped by scikit-learn when the outer-fit
configured batch size exceeded an inner training fold. These 45 captured MLP
warning events (18 batch-size clipping, 27 convergence) were not suppressed;
they are a material optimization limitation. Plot export also emitted three
non-fatal Matplotlib deprecation warnings because the installed version now
prefers `tick_labels` over the `labels` boxplot parameter. The PNG was created
and visually checked; metric computation is unaffected.

The final manifest's custom `inner_fit_fold_count` value is 450, an
overcount: its calculation multiplies already model-expanded fold records by
the number of model families again. Recounting the frozen evaluator's
registered fit loops gives 180 inner model fits (90 Logistic C-grid CV fits,
18 Logistic threshold OOF fits and 72 other-family inner fits), plus 45 outer
refits, 225 total. This bookkeeping correction does not change model
artifacts, predictions or metrics. The immutable manifest was not edited;
this report records the correction alongside its exact evaluator hash.

## Quality-gate disposition and limitations

Gates G1-G9 pass with the documented manifest-count correction above.
Historical validation/test rows did not enter new fitting, thresholding,
prediction or scoring. The independent replay and hash audit passed; no
historical/serving model, data, report or project candidate artifact was
written by the evaluator. Phase 2C is exploratory only. The 22-prefix
training population contains just five negative prefixes, the 31-person vs
32-prefix discrepancy remains unresolved, historical test exposure is known,
and voice-recording status is not prospective disease prediction. The
specificity/F1 trade-off is not clinical utility evidence.

Continue to Phase 2D only under its own frozen protocol and gates. Do not use
this exploratory ranking as a winner-selection shortcut for another cohort.
