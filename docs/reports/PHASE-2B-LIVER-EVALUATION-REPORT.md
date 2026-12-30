# Phase 2B: Duplicate-aware ILPD evaluation

Date: 2026-12-30. Experiment: `phase2b-ilpd-v1`.
**[VERIFIED]** means observed in this phase; **[DOCUMENTED]** means stated by
the source, protocol or a historical artifact; **[INFERRED]** means an
interpretation; **[UNRESOLVED]** means the evidence does not establish it.

## 1. Executive Summary

**[VERIFIED]** All 583 ILPD records were retained. Grouping exact predictor
profiles eliminated three cross-partition groups without changing partition
sizes or class counts. Logistic Regression won on validation average precision
(AP 0.8791); only this frozen model was evaluated on the new test partition
(AP 0.9040, ROC-AUC 0.7848, F1 0.8378). Its conditional 95% AP interval was
0.8275-0.9592. In the controlled training-only contrast, average fold AP was
slightly lower under grouping for every family; the changes and the rankings
varied across seeds and folds. No historical result or serving model was
replaced.

## 2. Research Question

**[DOCUMENTED]** How does keeping identical predictor profiles in one partition
affect estimated classifier performance and ranking stability on ILPD? The
primary evaluation is grouped. A secondary, deliberately non-grouped comparison
uses only the primary training records, not the final validation or test rows.

## 3. Dataset Description

**[VERIFIED]** The prepared input is 583 x 11: 416 positive (`liver_disease=1`)
and 167 negative (`0`), prevalence 0.7136. The ten ordered predictors are
`Age`, `Gender`, `Total_Bilirubin`, `Direct_Bilirubin`, `Alkaline_Phosphotase`,
`Alamine_Aminotransferase`, `Aspartate_Aminotransferase`, `Total_Proteins`,
`Albumin`, and `Albumin_and_Globulin_Ratio`. The ratio contains four missing
cells; no other field or target is missing. No records or predictors were
removed; the target and computed groups were not passed to the pipelines.

## 4. Provenance and Limitations

**[DOCUMENTED]** [UCI ILPD archive 225](https://doi.org/10.24432/C5D02C), CC BY
4.0 per UCI as recorded in the [preparation manifest](../../reports/public-disease-dataset-preparation.json).
The source member is `Indian Liver Patient Dataset (ILPD).csv`. The target
maps Selector 1 to 1 and Selector 2 to 0 and describes recorded disease
status, not future risk.

**[VERIFIED]** Source ZIP SHA-256
`60e18fbfe7f84daf58c178ea280ba5fe8db7e2507aabce01b57425b3b822cf0b`
matched the preparation manifest. Prepared CSV SHA-256
`18d70bde22b2a33c130c52630d6ead72e1da9dea5fb5608fe3f81d2e2318e190`
matched the historical comparison. Read-only source preparation reproduced
every value, missing cell and row position exactly after ignoring the
in-memory nullable integer versus CSV-inferred integer dtype.
**[UNRESOLVED]** No identifiers establish the provenance of individual repeats,
patient-level independence or external applicability.

## 5. Duplicate-Profile Analysis

**[VERIFIED]** The [grouping utility](../../src/training/experiment_safety.py)
found 570 distinct profiles: 557 singletons and 13 pairs (26 participating
rows). There are 13 exact full-row repeats beyond the first occurrence and no
conflicting labels. The historical split fingerprints and class counts were
recreated: one profile crossed each of train/validation, train/test and
validation/test (three distinct profiles). The new split has zero in all three
intersections. Identical features, including matched missing cells, are a
grouping rule, not proof of a common patient.

## 6. Pre-Registered Protocol

**[VERIFIED]** The [v1 protocol](../research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md)
was saved and hashed before evaluator implementation or any fitting/new
metrics. Its SHA-256 is
`e13ce285a7471cbb2447f50dd8c869b9e91b103b4013bc48ee4387fb205f59e1`.
The run enforced that digest. No amendment, seed retry or test-driven change
was made. All registered acceptance checks passed; improvement was not an
acceptance criterion.

## 7. Group-Disjoint Split Design

**[VERIFIED]** Reused the repository's two-stage GroupShuffleSplit search:
256 candidates per stage, seeds 42 and 43, choosing the earliest minimum of
row-fraction and class-balance errors with both classes on each side. Model
performance did not enter the search. Two-stage holdout targets the unequal
70/15/15 shares directly, while stratified group K-fold is used where
approximately equal scoring folds are wanted. Realized row shares were
70.0%, 14.9% and 15.1% (within 0.10 percentage points of target); positive
prevalence was within 0.24 percentage points of the cohort in every partition.
Class counts are identical to the historical split, but row assignments differ.

| Partition | Rows | Class 0 / 1 | Positive prevalence | Historical / new groups | Historical / new repeated-profile rows |
|---|---:|---:|---:|---:|---:|
| Train | 408 | 117 / 291 | 0.7132 | 401 / 399 | 16 / 18 |
| Validation | 87 | 25 / 62 | 0.7126 | 85 / 85 | 6 / 4 |
| Test | 88 | 25 / 63 | 0.7159 | 87 / 86 | 4 / 4 |

**[VERIFIED]** Every row was assigned exactly once. Historical group counts
are distinct within each partition, not additive across partitions. The
ordered train/validation/test SHA-256 digests for the new split are:

```text
4320e2381d4c7d1aa675f5519350812cbe10a335062829b787ed093e5b683aa3
2971584d04f8a6b3ab2829aabbba90680e0e50575cf3a5c3a33769b65a19acd7
7e0a637fb512fd55d3c27af4e375f187be6bb110fa140460d8446356e162be2b
```

## 8. Cross-Validation Methodology

**[VERIFIED]** Logistic C search used five shuffled stratified group folds
with seed 42, mean fold F1 at the estimator's default decision rule, full
pipeline fitting within each fold and refitting only on its fit partition.
All other families kept predeclared settings. The train-only direct proxy
guard raised no flags on four integer-like predictors and skipped six
predictors; it does not establish absence of all leakage.
Stability used 3 x 5 outer folds per arm (seeds 101, 211, 307); each logistic
fold refit its own five-fold grouped search. Grouped scoring folds contained
79-81 groups, row-wise scoring folds 80-82; each arm had 23-24 negatives
and 58-59 positives per scoring fold. No fold was invalid. The grouped
arm and every inner fold had zero profile overlap. Fourteen of 15 row-wise
outer folds contained 1-6 crossing profiles, as allowed for this diagnostic.

## 9. Model Configurations

**[VERIFIED]** Builders in [compare_models.py](../../src/training/compare_models.py)
were reused. All models use median numeric and mode categorical imputation
plus one-hot `Gender` handling. Logistic, SVM and MLP also scale numeric
columns. Fitted candidate parameters and warnings are in `development.json`.

| Model | Effective policy |
|---|---|
| Logistic Regression | Balanced weights, LBFGS, 2,000 iterations maximum; C grid 0.01/0.1/1/10/100, mean fold F1 0.6803/0.6933/0.6991/0.6879/0.6891. Primary C=1.0. |
| Random Forest | 100 trees, depth 16, leaf minimum 5, square-root feature sampling, balanced subsample weights. |
| XGBoost | 180 trees, depth 4, learning rate 0.05, row/feature fractions 0.8, L2 1.0, histogram trees, primary positive weight 117/291. |
| Linear SVM | LinearSVC, C=1, balanced weights, 5,000 iterations maximum; uncalibrated decision scores. |
| MLP | 32 ReLU units, Adam, L2 0.0001, learning rate 0.001, 35 iterations, one full fit batch (408 rows in primary fit), no row-wise early stopping. |

Model seed 42 where applicable, forest/XGBoost one worker, native thread
limit one. MLP hit the iteration cap in the primary fit and all 30
resampling fits; the other primary and development fits emitted no captured
fit warnings. No settings were changed after observing this.

## 10. Validation Results

**[VERIFIED]** Prevalence (the no-skill AP reference) was 0.7126. Threshold
metrics below use each candidate's validation-selected operating point;
they are optimized on that same validation partition.

| Model | AP | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.8791** | 0.7361 | 0.8493 | 0.7381 | 1.0000 | 0.7471 | 0.1971 |
| Random Forest | 0.8741 | 0.7484 | 0.8657 | 0.8056 | 0.9355 | 0.7931 | 0.1787 |
| XGBoost | 0.8576 | 0.7303 | 0.8462 | 0.8088 | 0.8871 | 0.7701 | 0.1879 |
| Linear SVM | 0.8769 | 0.7394 | 0.8511 | 0.7595 | 0.9677 | 0.7586 | N/A |
| MLP | 0.7840 | 0.5439 | 0.8322 | 0.7126 | 1.0000 | 0.7126 | 0.2093 |

Validation confusion matrices, in table order: `[[3,22],[0,62]]`,
`[[11,14],[4,58]]`, `[[12,13],[7,55]]`, `[[6,19],[2,60]]`,
`[[0,25],[0,62]]`. No calibration model was fit; SVM scores are not probabilities.

## 11. Selected Model and Threshold

**[VERIFIED]** Logistic Regression led Linear SVM by 0.0022 AP. It did not
lead on every secondary metric, which was not a reason to switch winners.
Its probability threshold `0.22441680734247754` maximized validation F1
with the highest threshold among `numpy.isclose` ties and `score >= threshold`
denoting positive. `selection.json` froze the score scale, threshold,
validation fingerprint and model SHA-256
`1082151846791579252ebbc752f4b6066e2ab7078aa74a16407903343f6ee94c`
before test prediction. This is a benchmark operating point, not a clinical
cutoff.

## 12. Held-Out Test Results

**[VERIFIED]** Only the winner was scored, with no refit or threshold changes.

| AP | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | Prevalence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9040 | 0.7848 | 0.8378 | 0.7294 | 0.9841 | 0.7273 | 0.1894 | 0.7159 |

Confusion matrix `[[2,23],[1,62]]` (specificity 0.0800). The frozen threshold
caught 62 of 63 positives but flagged 23 of 25 negatives. An all-positive
rule would give F1 0.8344 and accuracy 0.7159 on this test. The saved default
0.5 comparison (not a new selection) yielded F1 0.7407 and specificity 0.8000.

## 13. Statistical Uncertainty

**[VERIFIED]** Test group bootstrap: 86 profile groups, 2,000 draws, seed 631,
0 invalid draws, linear percentile 95% intervals. Each replicate samples
groups and retains all their rows; the original model and threshold stay fixed.

| Metric | Estimate | 95% interval |
|---|---:|---:|
| AP | 0.9040 | 0.8275-0.9592 |
| ROC-AUC | 0.7848 | 0.6770-0.8808 |
| F1 | 0.8378 | 0.7681-0.8974 |

**[INFERRED]** These intervals describe finite-test-sample uncertainty
conditional on this fitted model and split, not model-selection or training
uncertainty. Training-only resampling mixes fit-sample and scoring-fold
variation; it does not isolate optimizer randomness or quantify the
variability of the primary validation decision. The fold distributions and
first-place tallies describe ranking sensitivity; no inferential intervals
or significance tests were applied to those dependent folds.

## 14. Model-Ranking Stability

**[VERIFIED]** Each mean and sample SD uses 15 folds; min/max, per-fold
ROC-AUC/AP, inner fingerprints, chosen C and warnings are in `development.json`.

| Model | Grouped AP mean +/- SD (range) | Row-wise AP mean +/- SD (range) | Grouped / row-wise mean ROC-AUC | Grouped / row-wise mean AP rank | Grouped / row-wise first places |
|---|---|---|---|---|---|
| Logistic Regression | 0.8917 +/- 0.0172 (0.8622-0.9258) | 0.8986 +/- 0.0184 (0.8645-0.9301) | 0.7361 / 0.7494 | 2.27 / 2.20 | 4 / 6 |
| Random Forest | 0.8807 +/- 0.0179 (0.8570-0.9126) | 0.8890 +/- 0.0264 (0.8336-0.9250) | 0.7216 / 0.7395 | 3.13 / 3.07 | 3 / 1 |
| XGBoost | 0.8791 +/- 0.0180 (0.8491-0.9063) | 0.8923 +/- 0.0238 (0.8400-0.9271) | 0.7166 / 0.7432 | 3.07 / 2.60 | 1 / 5 |
| Linear SVM | 0.8947 +/- 0.0171 (0.8677-0.9256) | 0.8989 +/- 0.0185 (0.8594-0.9282) | 0.7427 / 0.7500 | 1.67 / 2.20 | 7 / 3 |
| MLP | 0.8218 +/- 0.0239 (0.7906-0.8765) | 0.8220 +/- 0.0360 (0.7473-0.8914) | 0.6048 / 0.6130 | 4.87 / 4.93 | 0 / 0 |

**[VERIFIED]** Differences in mean AP (grouped minus row-wise), summarized by
seed rather than by matched fold:

| Model | 101 | 211 | 307 |
|---|---:|---:|---:|
| Logistic Regression | -0.0101 | -0.0018 | -0.0089 |
| Random Forest | -0.0078 | -0.0081 | -0.0091 |
| XGBoost | -0.0150 | -0.0096 | -0.0151 |
| Linear SVM | -0.0077 | +0.0013 | -0.0063 |
| MLP | +0.0023 | +0.0046 | -0.0078 |

**[INFERRED]** Linear SVM most often led grouped folds, while Logistic
Regression most often led row-wise folds. The grouped AP SDs were no larger
than row-wise SDs in this sample, but this is not proof of improved stability.
Logistic C under grouped development ranged from 0.01 to 100; the primary
selection of C=1 is not a universally stable optimum.

## 15. Historical Comparison

**[VERIFIED]** The [historical report](public-disease-model-comparison.md) and
[saved JSON](../../reports/public-disease-model-comparison.json) select
Random Forest after stratified row-wise splitting at seed 42. Historical APs
for Logistic/Forest/XGBoost/SVM/MLP were 0.9015/0.9026/0.8876/0.8989/0.7943
on validation; all five new validation estimates are lower on the new rows.
The historical winner's threshold was 0.4421, not the new winner's threshold.

| Winner metric | Historical Random Forest | New Logistic Regression | New minus historical |
|---|---:|---:|---:|
| Validation AP | 0.9026 | 0.8791 | -0.0235 |
| Test AP | 0.8982 | 0.9040 | +0.0057 |
| Test ROC-AUC | 0.7429 | 0.7848 | +0.0419 |
| Test F1 | 0.7879 | 0.8378 | +0.0500 |
| Test accuracy | 0.6818 | 0.7273 | +0.0455 |
| Test Brier | 0.1797 | 0.1894 | +0.0097 |

**[VERIFIED]** Only 11 of the 88 new test rows were in the historical test
set; 66 were in historical training and 11 in historical validation. The
historical winner's confusion matrix was `[[8,17],[11,52]]`; its higher
precision (0.7536 versus 0.7294) came with lower recall (0.8254 versus 0.9841).
The historical Logistic Regression test AP was 0.9160, versus 0.9040 for
the new Logistic Regression. The historical run used row-wise logistic CV
and MLP early stopping; the new run changed both. Class distributions
matched, but the test sets and configurations are not exchangeable.

## 16. Interpretation

**[INFERRED]** Grouping establishes a stronger independence criterion for
exact profiles. The training-only contrast suggests modest sensitivity to
the split method, particularly for XGBoost. Neither the lower grouped
validation AP nor the higher cross-run winner test AP isolates the effect
of duplicate overlap. The models were trained on different records, the
test membership changed, and winner selection changed. Similar AP values
are compatible with meaningfully different threshold behavior.

## 17. Threats to Validity

**[UNRESOLVED]** Exact-profile grouping misses near-duplicates and does not
prove patient identity or clinical independence. A single small regional
benchmark with high prevalence does not establish transportability. Historical
reuse also rules out calling the new test data an independent external
cohort. Threshold tuning and close validation ranks introduce selection
uncertainty. Bootstrap intervals assume group-level resampling is a useful
approximation; they do not model site effects or unrelated patients with
identical profiles. Nonconverged MLP results apply to the registered budget.

## 18. Reproducibility Metadata

**[VERIFIED]** HEAD before/after: `5ce9535b0e81c39fd68c6b127ed66321367ec949`;
the baseline already contained Phase 1-2A edits and untracked work. Run:
Windows x86-64 CPython 3.14.0, pip 25.2, NumPy 2.4.6, pandas 3.0.3,
scikit-learn 1.9.0, XGBoost 3.2.0, SciPy 1.17.1, pyarrow 25.0.1,
matplotlib 3.10.9, seaborn 0.13.2, joblib 1.5.3, threadpoolctl 3.6.0,
pytest 8.3.3 and Ruff 0.17.8. The final manifest records all 118 installed
distributions, including pip. The existing test environment used CPython
3.14.3.

**[VERIFIED]** The session's `files/phase2b-ilpd-v1/` holds `splits.json`,
`development.json`, `selection.json`, `test.json`, `evaluation.md`,
`development.png`, five candidate pipelines and the two manifests. The final
manifest SHA-256 is
`5d25f6948341228e595c0543e26e679bf2aac9251b681b3970854a3f0529d419`.
It contains code/protocol hashes, runtime and command, split and model
metadata, and the hash of each of the 11 non-manifest outputs. Preserve the
original protocol file bytes (including LF line endings) when reproducing;
use a fresh ID, not `phase2b-ilpd-v1`.

## 19. Verification Results

**[VERIFIED]** Commands invoked from the repository; `$base` is the existing
session `files` directory used as the experiment root:

```powershell
$py = Join-Path $base 'phase2a-research-py314\Scripts\python.exe'
.\.venv\Scripts\python.exe -m pytest -q
& $py -m pytest -q tests\test_liver_evaluation.py tests\test_experiment_safety.py tests\test_model_comparison.py
& $py -m src.training.evaluate_liver --experiment-id phase2b-ilpd-v1 --experiment-root $base
& $py -m pytest -q
& $py -m unittest discover -s tests -p test_serving_compatibility.py -v
& $py -m pip check
& (Join-Path $base 'phase2a-research-py314\Scripts\ruff.exe') check src\training\evaluate_liver.py tests\test_liver_evaluation.py
git --no-pager diff --check
git status --short
```

Baseline: 70 passed, 1 skipped in 30.23s. Final: 74 passed, 1 skipped in
both environments (existing: 38.56s; research: 40.28s). Focused post-run:
25 passed, 1 skipped in 11.46s. The pre-existing Windows symlink test was
skipped. Six serving subtests matched saved predictions; `pip check` returned
`No broken requirements found.` Ruff passed, and Pylance reported no evaluator
diagnostics. Repeating the same CLI ID failed without changing the final manifest.

**[VERIFIED]** The read-only verification reconstructed 185 fold assignments
(30 stability folds, 150 nested logistic folds and five primary logistic
folds), rechecked group separation, matched 13 input and 11 output hashes,
recomputed AP and F1-based thresholds on validation only, and matched the
winner, test references and report values. The test was not rescored.

## 20. Protected Artifact Integrity

**[VERIFIED]** Of 163 baseline-accessible files in the inventoried data,
models, reports, docs and notebooks trees, 161 were byte-identical and
two workflow documents intentionally changed. No baseline file was removed
and all datasets, saved model artifacts, notebooks, historical reports,
figures and preparation manifests stayed unchanged. Historical liver
candidate SHA-256 values, in alphabetical candidate order:

| Candidate | SHA-256 |
|---|---|
| Linear SVM | `17c94f9ea0f8fb208fd25b787d9e91946be9b5394931527580fc7cbe9571c932` |
| Logistic Regression | `1e571cd8fcfe2c06265d321ec4efdb908ac3fc7842edb5c36762402dfeab2a7f` |
| MLP | `329bf90e125d4ebfa26bf2ca1daa3257d2713ae34747bec6b3c9b0daf1624a72` |
| Random Forest | `817588ba1893c34ef0173eb570dc94974eb4ab059867702e139c6d752cbc2129` |
| XGBoost | `d850900c37d2530e87226a257d42fadfe89389e58b7b0828c8918b958988e788` |

**[UNRESOLVED]** The three policy-restricted legacy raw CSVs were excluded
from hashing and were not accessed.

## 21. Files Modified

**[VERIFIED]** Added the [evaluator](../../src/training/evaluate_liver.py),
[synthetic tests](../../tests/test_liver_evaluation.py), the
[pre-registration](../research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md) and this
report. Updated [README](../../README.md), [SPEC](../../SPEC.md),
[HISTORY](../../HISTORY.md), the [public benchmark guide](../datasets/PUBLIC-DISEASE-BENCHMARKS.md)
and [experiment versioning](../project/EXPERIMENT-VERSIONING.md).
No legacy CLI, dependency pin or serving configuration was changed.

## 22. Unresolved Issues

**[UNRESOLVED]** No source-level patient mapping, independent test data,
causal leakage estimate, or estimate of full model-selection uncertainty.
This run does not establish calibrated clinical probabilities, fairness,
clinical benefit or expected performance elsewhere.

## 23. Recommended Next Experiments

**[INFERRED]** Seek authorized patient identifiers or a genuinely independent
test cohort. Before opening new test data, register a near-duplicate sensitivity
analysis and a controlled comparison using a common untouched evaluation
population. If comparing operating thresholds, predeclare a clinically
motivated cost or specificity constraint and evaluate calibration separately.
Do not use this same test set to tune models or promote a candidate.
