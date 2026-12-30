# Phase 2B: Pre-registered ILPD evaluation protocol (v1)

Frozen 2026-12-30 before implementation, model fitting, or new performance
inspection. Only source checks, duplicate counts and previously published
results were inspected. Changes require a separately dated amendment and a
new run ID, retaining this protocol and any prior outputs.

## A. Research question

How does preventing exact predictor profiles from crossing partitions affect
estimated performance and model ranking stability on ILPD? Estimate a new
group-disjoint holdout result and a controlled training-only resampling
contrast. Neither estimates a causal effect of duplicates.

## B. Dataset and target

UCI ILPD archive 225 (DOI `10.24432/C5D02C`, CC BY 4.0 per UCI), SHA-256
`60e18fbfe7f84daf58c178ea280ba5fe8db7e2507aabce01b57425b3b822cf0b`.
Prepared CSV SHA-256
`18d70bde22b2a33c130c52630d6ead72e1da9dea5fb5608fe3f81d2e2318e190`.
Use `liver_disease`, UCI `Selector=1` to 1 and `Selector=2` to 0. Classify
recorded disease status, not future risk. Verify against the local provenance
manifest and reproduce prepared values and order in memory from the archive.

## C. Duplicate-profile definition

Identical values in the ten ordered prepared predictor columns before any
model preprocessing, with missing in the same columns treated as matching.
Use `group_predictor_profiles`. IDs are deterministic for the input row
order; equality does not establish patient identity. Audit full-row
duplicates, repeat-group sizes, conflicting labels and split overlap.

## D. Inclusion and exclusion

Retain all 583 rows and all ten predictors in the existing schema. Missing
features are allowed and imputed in each fitted pipeline. Missing or
nonbinary targets, conflicting groups or schema drift stop the experiment.
The label, source code and derived group IDs are not predictors. Perform
the existing direct target-proxy guard using the primary training set only;
abort on a hard failure, not by trying alternative features or splits.

## E. Split methodology

Use the existing group-holdout routine targeting 70/15/15 by rows. It draws
256 GroupShuffleSplit candidates at each stage: 70% of groups for train
(seed 42), then half the remaining groups for validation (seed 43).
Among candidates with both classes on each side, minimize absolute realized
row-fraction error plus the sum of absolute deviations from parent class
proportions across both sides. The first minimum wins. No scores enter
split selection, no seed retries. Record row indices and ordered SHA-256
fingerprints (repository int64 convention), class and group counts, positive
prevalence, repeated-profile rows and overlap. Verify complete, disjoint
assignment; for this cohort require each realized row fraction and positive
prevalence to differ by no more than 0.02 from its target and cohort value,
respectively.

## F. Group-aware cross-validation

Use shuffled five-fold StratifiedGroupKFold with seed 42 for each logistic C
search. Require both classes in each fit and scoring partition, mutually
exclusive group IDs, exact row assignment once per scoring cycle, and at
least five distinct groups per class in the search input. Apply prechecked
fold indices to a fresh full pipeline via GridSearchCV (`error_score=raise`).
Never preprocess before splitting, and never use outer validation or test
in an inner search. Record counts and fingerprints for inner and outer folds.

## G. Model families

In tie-break order: Logistic Regression, Random Forest, XGBoost, Linear SVM,
MLP. Reuse the repository builders. Numeric median imputation for all; scale
for Logistic Regression, Linear SVM and MLP only. `Gender` uses mode
imputation and one-hot with unknowns ignored. MLP internal row-wise early
stopping is disabled in both primary and sensitivity modes.

## H. Hyperparameter policy

Only Logistic Regression is tuned: `C=[0.01, 0.1, 1, 10, 100]`, training-fold
mean F1 at the estimator's default rule, first grid value on exact ties,
then refit within its fit partition. Reuse the fixed comparison settings
for the other four families, including XGBoost's training-only
negative-to-positive row ratio and MLP's grouped batch-size rule. Model
seed 42 where applicable, one worker for forest/XGBoost and one native
thread where supported. Record effective parameters and fit warnings;
report nonconvergence without post hoc tuning.

## I. Primary selection metric

Highest validation average precision (called PR-AUC in existing reports;
not trapezoidal integration), using unrounded scores and the order in G for
exact ties. Preserve class prevalence as the no-skill AP reference. Stability
results are descriptive and do not change selection.

## J. Secondary metrics

Report validation for all candidates, and held-out test only for the chosen
candidate: ROC-AUC, F1, precision, recall, accuracy, confusion matrix
(`[[TN, FP], [FN, TP]]`), prevalence and probability-only Brier score.
No calibration model is fit. Linear SVM uses raw decision scores for
ranking/thresholding; probability metrics are not applicable.

## K. Threshold and test firewall

Reuse the repository rule maximizing validation F1 over observed score
thresholds, with the highest threshold among `numpy.isclose` ties and
positive when `score >= threshold`. Freeze model identity, artifact digest,
score scale and threshold in a separate file before test prediction. Do not
refit on validation, choose another model, calibrate or adjust a threshold
after test. Score the test set once with the frozen winner.

## L. Stability and uncertainty

1. On the primary training partition **only**, compare 3 x 5 shuffled folds
   (seeds 101, 211, 307) of StratifiedGroupKFold to 3 x 5 StratifiedKFold
   using the same rows, estimators and settings. The row-wise arm
   intentionally permits outer profile overlap for diagnostic comparison,
   but uses the same grouped inner logistic search as the grouped arm.
   Record fold support, profile overlap, logistic choices and warnings,
   AP and ROC-AUC; summarize fold AP/ROC-AUC means, sample SDs and ranges,
   AP ranks and first-place counts, and per-seed mean AP differences
   (grouped minus row-wise). Do not treat matching seed/fold numbers as
   matched observations; folds overlap and no significance tests or
   confidence intervals are applied to this development contrast.
2. For conditional test uncertainty, resample the held-out profile groups
   with replacement, uniformly and in the observed group count, retaining
   all rows each time a group is drawn. Use 2,000 draws, NumPy RNG seed 631,
   and linear 2.5/97.5 percentiles for AP, ROC-AUC and frozen-threshold F1.
   Skip one-class draws and report counts; require at least 1,900 valid
   draws. No refitting, reselection or additional test prediction. These
   intervals condition on the fitted model, threshold and split and do not
   quantify training, split-selection, winner-selection, or external
   population uncertainty. Ranking frequencies are descriptive evidence of
   selection sensitivity, not estimated probabilities of winning elsewhere.

## M. Historical comparison

Verify historical JSON input hash, row-wise split fingerprints and class
counts using recorded settings. Compare the saved Random Forest winner and
all five historical validation APs descriptively against the new run; compare
historical winner test metrics with the frozen new winner's test metrics.
The same source was used previously, with different partitions, logistic CV
and MLP early stopping; no common independent test or causal leakage
estimate. A new test row may have been used in historical training.

## N. Acceptance criteria

Source and split checks pass; all rows retained; no exact-profile overlap in
primary or grouped development/inner folds; all folds valid and all five
families fitted and scored as specified; model and threshold files frozen
before test; at least 1,900 valid group bootstrap draws; manifest hashes
verify; historical artifacts remain unchanged. No metric must improve.

## O. Limitations

Small, single-source, class-imbalanced data; exact matching may miss
near-duplicates or repeat patients and can group unrelated people. Group
resampling retains record weighting, not patient weighting. Different split
assignments alter evaluated records and effective training data. No external
validation, clinical claim, fairness assessment or serving promotion.

## P. Reproducibility

Use the Phase 2A Windows x86-64 CPython 3.14.0 research environment and
`requirements-research.txt`. Reserve an unused run ID with `VersionedRun`.
Save input/code/protocol hashes, versioned manifests, split assignments,
candidate pipelines/configuration, validation selection, a JSON/Markdown
summary and a development figure inside the run. Record seed, versions,
command, and failure status. Never write to historical output paths.

## Q. Invalidation

Abort for provenance mismatch, incomplete coverage, invalid class support,
forbidden overlap, evidence of preprocessing leakage or test-driven decisions,
fit/evaluation failure, insufficient bootstrap support, or broken artifact
integrity. Preserve failed outputs. Document any methodological amendment
before a rerun and disclose any prior test exposure.
