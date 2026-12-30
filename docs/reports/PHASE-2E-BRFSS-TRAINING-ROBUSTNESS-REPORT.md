# Phase 2E report: BRFSS training-partition robustness

Status: completed. This is a new, nested, training-partition-only robustness
analysis. It adds development evidence but does not replace the historically
exposed BRFSS validation/test results or create independent held-out evidence.

## Design and isolation

- Frozen protocol SHA-256:
  `032aa2c0ab31fdc6eaf5917763686edf46f8e67aa3989e26d5ec09570b20df60`.
- Tasks: BRFSS diabetes, heart, and kidney, each analyzed separately.
- Candidates: unweighted HGB with 12 baseline features, versus the same HGB
  with `PERSDOC3`, `MEDCOST1`, and `CHECKUP1` added.
- For each task, the historical 70/15/15 split was reconstructed using
  target-only data and the saved seed. All train, validation, and test index
  fingerprints exactly matched the saved `train_config.json`; prepared/source
  target ordering also matched.
- The pinned source parquet was streamed in bounded batches to select the
  historical training records. Only training-index records were retained and
  passed to feature preparation/modeling. Both feature profiles were derived
  from those same training rows using the same source-preparation function.
  The prepared CSVs supplied target labels and historical split reconstruction,
  not predictor values. The test/validation predictor rows were not scored,
  selected, or used to fit any model. Their target values were used only to
  recreate the registered stratified assignment.
- Outer resampling: 3-fold stratified CV, repeated with seeds `42`, `101`,
  and `211`. Both profiles use identical indices within each seed/fold.
- Threshold selection: each outer training partition uses 2-fold inner
  cross-fitted probabilities; the threshold maximizes inner OOF F1, choosing
  the highest threshold among ties. The selected threshold is evaluated only
  on that outer scoring fold.
- Pipeline: numeric median imputation; categorical most-frequent imputation
  and one-hot encoding with unknown categories ignored; HGB
  `learning_rate=0.1`, `max_iter=150`, `max_leaf_nodes=15`,
  `l2_regularization=1.0`, `class_weight="balanced"`, early stopping, and the
  repeat seed as estimator `random_state`. `_LLCPWT` was excluded.
- Total: **162 fits** (108 inner and 54 outer; 54 per task). All planned fits
  completed. Nine outer and eighteen inner split structures per task passed
  class-support checks.
- Fold metrics, confusion matrices, thresholds, repeat means, paired deltas,
  and repeat ranges are in the machine-readable output. The report's means
  are equal-weight macro means of the three outer-fold metrics within each
  repeat; no scores were pooled across fold-fitted models.

## Training cohorts

| Task | Historical training rows | Negative / positive rows | Positive prevalence / no-skill AP |
|---|---:|---:|---:|
| Diabetes | 309,353 | 263,287 / 46,066 | 0.148911 |
| Heart | 316,724 | 287,087 / 29,637 | 0.093574 |
| Kidney | 318,983 | 302,357 / 16,626 | 0.052122 |

These are respondent-level descriptive results from one cross-sectional
survey year. They do not account for BRFSS strata/PSU design variance or
unobserved respondent dependence.

## Repeat stability and paired profile differences

Each cell is `mean of the three repeat macro means [minimum, maximum]`.
`Delta` is the mean of the three matched repeat deltas and their range. The
range is **not** a confidence interval. Values are rounded for display only.

### Diabetes

| Metric | 12-feature | 15-feature | Delta (15 - 12) |
|---|---:|---:|---:|
| AP | 0.400210 [0.399799, 0.400711] | 0.410944 [0.410654, 0.411098] | +0.010734 [+0.010367, +0.010979] |
| ROC-AUC | 0.806609 [0.806369, 0.806774] | 0.815693 [0.815536, 0.815837] | +0.009085 [+0.009025, +0.009167] |
| Brier | 0.186209 [0.186091, 0.186384] | 0.182564 [0.182475, 0.182660] | -0.003645 [-0.003724, -0.003596] |
| F1 at 0.5 | 0.434457 [0.434135, 0.434761] | 0.443485 [0.443375, 0.443675] | +0.009028 [+0.008901, +0.009271] |
| Precision at 0.5 | 0.299910 [0.299729, 0.300256] | 0.307241 [0.307032, 0.307562] | +0.007331 [+0.007286, +0.007402] |
| Recall at 0.5 | 0.787978 [0.787088, 0.789237] | 0.796864 [0.795945, 0.797573] | +0.008886 [+0.008336, +0.009986] |
| Specificity at 0.5 | 0.678160 [0.677401, 0.678830] | 0.685626 [0.685036, 0.686452] | +0.007466 [+0.007140, +0.007634] |
| F1 at inner-selected threshold | 0.453741 [0.453520, 0.453942] | 0.462879 [0.462424, 0.463481] | +0.009138 [+0.008662, +0.009539] |
| Precision at inner threshold | 0.354753 [0.354415, 0.355252] | 0.362054 [0.360568, 0.364587] | +0.007301 [+0.005315, +0.009995] |
| Recall at inner threshold | 0.629539 [0.628750, 0.630118] | 0.642094 [0.632528, 0.648852] | +0.012555 [+0.002410, +0.020102] |
| Specificity at inner threshold | 0.799629 [0.799280, 0.800294] | 0.801934 [0.798596, 0.807047] | +0.002304 [-0.001698, +0.007733] |

### Heart

| Metric | 12-feature | 15-feature | Delta (15 - 12) |
|---|---:|---:|---:|
| AP | 0.315597 [0.315365, 0.315771] | 0.328041 [0.327806, 0.328290] | +0.012443 [+0.012150, +0.012925] |
| ROC-AUC | 0.821999 [0.821861, 0.822261] | 0.828676 [0.828529, 0.828815] | +0.006677 [+0.006555, +0.006821] |
| Brier | 0.179420 [0.179320, 0.179508] | 0.175974 [0.175807, 0.176060] | -0.003446 [-0.003513, -0.003377] |
| F1 at 0.5 | 0.338699 [0.338350, 0.339035] | 0.346584 [0.346201, 0.347099] | +0.007886 [+0.007741, +0.008064] |
| Precision at 0.5 | 0.215094 [0.214618, 0.215413] | 0.221364 [0.221064, 0.221776] | +0.006270 [+0.006000, +0.006446] |
| Recall at 0.5 | 0.796336 [0.794311, 0.799035] | 0.798011 [0.797888, 0.798090] | +0.001676 [-0.001147, +0.003745] |
| Specificity at 0.5 | 0.699995 [0.698109, 0.701038] | 0.710214 [0.709736, 0.710893] | +0.010220 [+0.008976, +0.011627] |
| F1 at inner-selected threshold | 0.380483 [0.380138, 0.380931] | 0.390585 [0.389906, 0.390973] | +0.010102 [+0.009768, +0.010497] |
| Precision at inner threshold | 0.292704 [0.291135, 0.294206] | 0.302183 [0.298669, 0.307247] | +0.009479 [+0.007534, +0.013041] |
| Recall at inner threshold | 0.544106 [0.538786, 0.547997] | 0.552980 [0.537909, 0.561764] | +0.008874 [-0.000877, +0.013767] |
| Specificity at inner threshold | 0.864185 [0.862160, 0.866518] | 0.867976 [0.863756, 0.874564] | +0.003791 [+0.001595, +0.008046] |

### Kidney

| Metric | 12-feature | 15-feature | Delta (15 - 12) |
|---|---:|---:|---:|
| AP | 0.167292 [0.166967, 0.167633] | 0.175650 [0.175261, 0.175942] | +0.008358 [+0.007628, +0.008975] |
| ROC-AUC | 0.790668 [0.790347, 0.791040] | 0.797665 [0.797159, 0.798062] | +0.006997 [+0.006812, +0.007158] |
| Brier | 0.190344 [0.189969, 0.190822] | 0.186951 [0.186553, 0.187265] | -0.003392 [-0.003687, -0.002933] |
| F1 at 0.5 | 0.201848 [0.201424, 0.202279] | 0.207460 [0.207377, 0.207585] | +0.005612 [+0.005098, +0.006162] |
| Precision at 0.5 | 0.116258 [0.115975, 0.116565] | 0.119916 [0.119829, 0.119965] | +0.003658 [+0.003263, +0.003991] |
| Recall at 0.5 | 0.765247 [0.764285, 0.766149] | 0.768535 [0.765849, 0.769939] | +0.003288 [-0.000301, +0.005534] |
| Specificity at 0.5 | 0.680117 [0.679207, 0.681486] | 0.689837 [0.689076, 0.691021] | +0.009720 [+0.007590, +0.011364] |
| F1 at inner-selected threshold | 0.248503 [0.247587, 0.249361] | 0.256722 [0.256340, 0.257377] | +0.008219 [+0.007779, +0.008864] |
| Precision at inner threshold | 0.180385 [0.178701, 0.182681] | 0.183374 [0.181706, 0.186532] | +0.002989 [-0.000798, +0.006759] |
| Recall at inner threshold | 0.401279 [0.384819, 0.413569] | 0.428686 [0.409780, 0.441056] | +0.027407 [+0.004331, +0.050403] |
| Specificity at inner threshold | 0.899499 [0.895422, 0.905155] | 0.894901 [0.890785, 0.901722] | -0.004597 [-0.012958, +0.003803] |

### Inner-selected threshold ranges

Ranges below are minimum/maximum thresholds across the nine outer folds
(three repeats × three folds); they describe threshold-selection variability,
not interval estimates.

| Task | 12-feature threshold range | 15-feature threshold range |
|---|---:|---:|
| Diabetes | 0.612738–0.627748 | 0.615862–0.638918 |
| Heart | 0.682331–0.707752 | 0.684530–0.716979 |
| Kidney | 0.702810–0.729482 | 0.707989–0.729255 |

## Interpretation

- The 15-feature profile had higher AP and ROC-AUC and lower Brier in every
  repeat for all three tasks. The paired repeat-delta ranges did not cross
  zero for those metrics.
- Fixed-0.5 F1 and specificity also improved in every repeat for all three
  tasks. Recall at 0.5 was much less stable: its repeat-delta range crossed
  zero for heart and kidney.
- At inner-selected thresholds, F1 improved in all repeats for all tasks.
  Recall gains were strongest for kidney but varied; selected-threshold
  specificity was mixed for diabetes and kidney. Threshold optimization thus
  changes operating trade-offs and should not be inferred from AP alone.
- The repeated macro means varied narrowly for AP within the original
  training partitions. This is only repeat-to-repeat stability under this
  specific split procedure; it omits training-set sampling uncertainty,
  complex-survey design, external transport, and broader model-selection
  uncertainty.
- No fold/repeat significance test or confidence interval was calculated.
  Overlapping folds are dependent. These descriptive results do not establish
  a causal effect of access variables, model superiority in a new population,
  fairness, clinical utility, or prospective prediction.
- The Phase 2D archived single-split comparison and these new nested
  training-only estimates answer related but different questions. Do not
  substitute the Phase 2E means for its historical test figures.

## Reproducibility

- Experiment ID: `phase2e-brfss-training-robustness-v1`
- Protocol SHA-256:
  `032aa2c0ab31fdc6eaf5917763686edf46f8e67aa3989e26d5ec09570b20df60`
- Run directory:
  `C:\Users\ChatterR\.copilot\session-state\fb57d973-5646-437c-9b81-f24801a62a58\files\phase2e-brfss-training-robustness-v1`
- Machine-readable fold/repeat output:
  `training_robustness_results.json` in that run directory.
- Final manifest SHA-256:
  `d289747ef4783e86fd22fda5d9ccfb2152e507b41ce132cc0813260b16f93dc8`
- Fold/repeat result JSON SHA-256:
  `5ba943ec2cce7c89e1070c5fc6a85e5a9ad23876caec5d353e5a79ce6cb16871`
- The completed manifest includes 22 hashed inputs and one hashed output.
  Independent verification confirmed all input/output hashes, candidate
  pairing, 162 fit records, and repeat-summary arithmetic.
