# Phase 2C protocol: Parkinson recording-prefix grouped evaluation (v1)

Protocol date: 2026-12-30. Freeze this file's exact bytes and SHA-256 before
training. This is an exploratory evaluation of the existing UCI voice
recordings, not participant-verified, clinical, or external validation.
Amendments require a dated new protocol and fresh experiment ID; preserve this
version and every run.

## A. Question and estimand

How do the existing five classifier families' development estimates,
threshold behavior, and ranking vary when the available recording-name
prefixes are kept together? Estimate performance of the registered training
procedure by repeated nested grouped resampling of the historical training
partition only. Prefix grouping does not establish that each prefix is one
unique person.

## B. Provenance, target and eligible data

- Source: UCI Parkinsons, archive 174, DOI `10.24432/C59C74`, CC BY 4.0 as
  stated by UCI; source zip SHA-256
  `9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab`,
  member `parkinsons.data`.
- Prepared file SHA-256:
  `1cb44608bb398b897d2b2891017262199a37e9e6a510a30977b356cae1a8e3a5`.
  Re-prepare source in memory and require exact row/column/value equality
  ignoring dtype only. Never rewrite the prepared CSV or source archive.
- Target remains UCI `status`: 1 Parkinson's, 0 healthy. Retain all 195
  recordings; expected rows 147 positive, 48 negative. There are 22 model
  predictors; remove the recording `name` and derived `subject_id` from X.
- Audit source/prepared shapes, schema, target/missingness, duplicate rows,
  final numeric recording suffix, prefix-group size and label counts. Fail on
  missing/nonbinary targets, missing/invalid name suffix, conflicting status
  within a parsed group, source/prepared mismatch, or manifest hash mismatch.
- UCI describes 31 people, 195 recordings and about six recordings per
  person; its metadata reports 197 instances. The archive has 195 rows and
  yields 32 parsed prefixes. Record this as unresolved. Do not merge prefixes,
  infer aliases from gaps in S-numbers, or say prefixes are participants.

## C. Historical partition and firewall

Reconstruct historical deterministic group split using the saved public
comparison metadata and verify its three row-index fingerprints before
selecting data. The split is 132 train / 30 validation / 33 test recordings
and 22 / 5 / 5 parsed groups. Saved index SHA-256 fingerprints are train
`00bde5b9a76f312f971044bbecbcc416da2a22f81025e19efd427905edd50547`,
validation `f6093489f1c9eac27ac73d38dbdf01ac12c2c8f585542a8e3bb7492c5bb395b5`,
and test
`7bdb6a63a8e2b89b1694fd9cb7efcb77a01bd75b6630117e3d2bec8a67ffc020`.
Reproduction uses the saved default settings (seed 42, train/validation/test
ratios 0.70/0.15/0.15), 256 group-shuffle candidates per holdout, both-class
support, and the existing size/class-balance objective. Reproducing the
assignment requires loading the
prepared table and deriving row indices from the existing deterministic
split algorithm; this is partition reconstruction, not new model evaluation.
After partitioning, only the 132 historical training rows enter Phase 2C
resampling, fit, threshold, bootstrap, explanation, or prediction outputs.
Do not calculate any new descriptive metric, predict, fit, score, threshold,
resample, bootstrap, or select based on the historical validation/test rows.
Existing published metrics may be quoted from the saved historical report
only, with prior-test-exposure limitations.

This restriction prevents new Phase 2C test access; it does not erase the
historical fact that all candidate test metrics were previously computed and
reported on this same dataset. New nested-CV results are development
estimates, not a new independent test or prospective validation.

## D. Prefix grouping

Reuse configured `subject_id`, created by removing the final underscore
token from source `name`. Assert current names match the source's final
numeric recording-suffix form and there are exactly 32 nonmissing prefixes.
Keep every row and prefix intact. Expected 24 positive/8 negative parsed
groups, 29 six-recording groups and three seven-recording groups; group labels
must be constant. The group column is split metadata only and never a model
predictor.

## E. Nested grouped resampling

- Development rows: historical train only (132 rows, 22 parsed groups).
- Outer: 3 repeats of shuffled `StratifiedGroupKFold(n_splits=3)` with seeds
  42, 101, 211. Each repeat scores every training row exactly once. Within
  every outer fold, no prefix crosses fit/score.
- Inner: 2 shuffled `StratifiedGroupKFold` folds on outer-fit rows, seed
  `outer_seed * 10 + one_based_outer_fold`. Precompute and validate all outer
  and inner fold indices before fitting. Every fit and score partition must
  contain both labels; each inner score row occurs exactly once and has no
  prefix overlap with its fit partition.
- A prior no-fit preflight found a class-support failure during the
  three-inner-fold design (first reported at seed 42, outer fold 1, inner fold
  1); the 2-inner-fold design passed all 9 planned outer folds. Do not increase
  folds or choose another seed after model outcomes.
- For each outer fold and each family, fit on inner-fit rows and predict
  inner-score rows to obtain training-only out-of-fold (OOF) scores. Choose a
  classification threshold from the concatenated inner OOF scores using the
  existing highest-threshold-among-F1-ties rule. Tune Logistic C on those same
  inner fits by mean fold F1 (fixed grid `0.01, 0.1, 1, 10, 100`; deterministic
  first maximum). Refit the selected configuration on all outer-fit rows;
  freeze its OOF-selected threshold; score the outer-score fold once.
- There is no final fitted winner and no fresh held-out test claim. No
  algorithm is chosen for deployment or promotion. Outer metrics are
  descriptive repeated-CV estimates; do not use them to change parameters.

## F. Models and preprocessing

Use only current shared builders and five existing families in order:
Logistic Regression, Random Forest, XGBoost, Linear SVM, MLP. Keep all 22
numeric predictors and common rows. Imputation/scaling are fitted inside each
pipeline/fold. Logistic Regression uses median imputation, standard scaling,
balanced class weights, lbfgs and max_iter 2,000; tune C over the registered
grid by mean inner-fold F1. Random Forest uses 100 trees, depth 16, sqrt
features, min leaf 5 and balanced_subsample weights. XGBoost uses 180 trees,
depth 4, learning rate 0.05, subsample/column sample 0.8, lambda 1, histogram
tree method, logistic/logloss objective and negative/positive class ratio
weight. Linear SVM is LinearSVC with C=1, balanced weights, max_iter 5,000
and `dual="auto"`. MLP uses one 32-unit ReLU layer, Adam, alpha 0.0001,
learning rate 0.001, max_iter 35, batch size equal to outer-fit row count and
no row-wise early stopping. Use model random state outer seed plus one-based
outer fold. Set Random Forest and XGBoost workers to one; record effective
parameters and all fit warnings. Do not calibrate or report raw Linear SVM
margins as probabilities.

## G. Outcomes and no-skill baselines

Per outer fold, report AP (average precision), ROC-AUC, prevalence, Brier for
probabilistic estimators, OOF-selected threshold and score scale, F1,
precision, sensitivity/recall, specificity, accuracy, false-positive and
false-negative rates, and `[[TN, FP], [FN, TP]]`. Report performance against
positive prevalence as no-skill AP, always-positive and always-negative
classification, and majority-class accuracy on the historical training
cohort. Include threshold and calibration limitations. No probability score
for Linear SVM; no calibrator is fitted.

Summarize by family and repeat/fold: fold metrics, unweighted mean across the
three outer scoring folds, sample SD and range; include AP ranks and
first-place counts per repeat. Do not pool AP/ROC-AUC across outer folds:
score scales (especially Linear SVM margins) are fold-specific. State support
in rows and distinct groups for every scoring fold. Provide five-quantile
reliability summaries per repeat for probability outputs as descriptive
diagnostics only; bins do not select models or thresholds.

## H. Group uncertainty

For each model and each of the three repeats, bootstrap the 22 historical
training prefixes uniformly with replacement in the observed group count,
retaining all rows and that repeat's already cross-fitted predictions for a
sampled prefix. Within each draw, calculate each metric separately inside
each outer score fold with both classes, then macro-average the valid folds;
this avoids comparing scores from different fitted folds. A draw is valid
when at least two of the three folds have both labels. Use 2,000 draws and
NumPy seed 631 with parsed prefix IDs sorted lexicographically before draws;
report 2.5/97.5 linear percentile intervals for macro-fold AP,
ROC-AUC and fold-threshold F1 (plus Brier for probability outputs), and
valid/invalid draw counts. A no-fit support preflight of the registered split
structure retained 1,810-1,819 valid draws across the three repeat seeds;
require at least 1,800 valid draws per model/repeat. This quantifies
group-sampling uncertainty conditional on that repeat's cross-fit predictions
and fold membership; it does not quantify training, hyperparameter selection,
fold, prefix-to-person, historical exposure, or population uncertainty. Do not
treat the intervals as an external generalization guarantee.

## I. Historical comparison

Quote existing values only from saved `reports/public-disease-model-comparison.json`
and its Markdown report: historical validation tied Logistic Regression and
Linear SVM at AP 1.0000; Logistic selected threshold 0.2667; historical test AP
0.9426, ROC-AUC 0.8770, F1 0.7778, precision 0.6364, recall 1.0000, accuracy
0.6364, specificity 0.0000, confusion `[[0,12],[0,21]]`. Historical test has
33 recordings in five parsed groups. These are documented prior results, not
new experiment metrics. Different estimands/splits/models prevent a causal
claim about grouping.

## J. Run, reproducibility and artifacts

Use Windows x86-64 CPython 3.14.0 research environment and a fresh
`phase2c-parkinsons-v1` run below the existing session experiment root.
Inputs include source archive, prepared input, source-preparation manifest,
historical comparison report, this frozen protocol, requirements lock, and
every implementation file used. Record hashes, versions, exact CLI command,
schema, target, excluded IDs, splits/fold fingerprints, seeds, fold support,
group overlap, model settings, warnings, thresholds and status. Save nested
metrics, OOF predictions, group-bootstrap intervals, reliability summaries,
fold pipelines and figures in the run; hash every non-manifest output.
Reports live separately under `docs/reports/`. Do not reuse the run ID.

## K. Acceptance and invalidation

Pass only if source/prepared checks match; every eligible historical training
row is retained in each outer score cycle; all planned fit/score folds contain
both classes; all groups remain disjoint in outer and inner splits; identifiers
are excluded; all five families fit and report warnings; thresholds derive
only from inner OOF predictions; at least 1,800 group-bootstrap draws per
model/repeat are valid; manifests and hashes verify; no new model fit,
prediction, score, threshold, bootstrap, or descriptive metric uses
historical validation/test rows; and existing artifacts remain unchanged.

Abort and retain failed outputs for source drift, invalid group-label
consistency, insufficient class support, any group overlap, model/threshold
selection using outer or historical validation/test results, any new
validation/test metric or prediction, fitting/evaluation failure, insufficient
bootstrap support (fewer than 1,800 valid draws), or hash failure. Do not modify this protocol after fitting
to improve results.

## L. Limitations

Small single-source voice dataset; only 22 parsed groups in the resampling
population and five previously held-out prefixes in each historical
validation/test partition. Group IDs conflict with UCI's 31-person statement.
Voice measurement recording prefix may conservatively represent an acquisition
session rather than a verified individual. All estimates are exploratory,
same-source, and not clinical or external validation.
