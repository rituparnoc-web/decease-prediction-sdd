# Phase 2F protocol: Parkinson training-fold explanation stability (v2)

Protocol date: 2026-12-30. Protocol v2 was frozen before any permutation.
A v1 preflight replayed only Phase 2C training-fold predictions and found
floating-point replay differences no larger than the tolerance registered
below; it did not calculate explanations or fit models. This read-only
analysis reuses Phase 2C's saved fold-fitted pipelines and does not access
the historical validation/test partitions.

## A. Question and scope

Which voice measures show consistent predictive reliance or coefficient
direction across the existing grouped outer folds of the historical Parkinson
training partition, for the Logistic Regression and Random Forest pipelines?
How do individual-feature and predeclared physiological-family joint
permutations compare across folds?

This is a non-causal, development-only explanation of two registered Phase 2C
families. Logistic Regression is included for its signed linear coefficients;
Random Forest is included as the family with the highest Phase 2C mean AP,
without claiming a consistent winner. Neither model is selected, changed, or
promoted by this analysis.

## B. Inputs and data firewall

- Use the exact Phase 2C completed run and protocol snapshot, including its
  prepared input, input audit, fold plan, outer OOF predictions, fold metrics,
  final manifest, and saved pipelines for Logistic Regression and Random
  Forest across seeds 42, 101, and 211 and outer folds 1-3.
- Verify the Phase 2C manifest hash, every selected pipeline output hash, the
  prepared-input hash, and the saved fold plan before analysis.
- Reconstruct the historical training partition and nested grouped fold
  positions from the Phase 2C implementation. Compare the public fold-plan
  hashes/support exactly to the saved fold plan before loading scoring rows.
- Only the 132 historical training rows and their 9 grouped outer scoring
  partitions may enter this analysis. Historical validation/test rows,
  predictions, scores, thresholds, or explanations are prohibited. The
  prepared table may be read to reconstruct the pre-existing partition as
  allowed by the Phase 2C protocol; only training rows enter coefficient or
  permutation calculations.
- Exclude recording name and parsed `subject_id` from all predictors.
  Prefixes are grouping metadata, not verified people.

## C. Predeclared models and explanation methods

- Models: Phase 2C saved `logistic_regression` and `random_forest` outer-fold
  pipelines only; all 9 model-fold pairs per family.
- Scoring set: the corresponding grouped outer score fold from the
  historical training partition. Each has already been used for Phase 2C
  development CV; explanations are descriptive and cannot alter those
  results.
- Score metric: average precision (AP) from positive-class probabilities.
  Verify exact row identities and targets; require reloaded probabilities to
  match saved CSV values with `rtol=0`, `atol=2e-16` (the measured maximum
  across all 18 training-only model-fold replays was `1.1102230246251565e-16`
  from floating-point prediction replay). Require recomputed AP to match the
  saved fold metric exactly before permutation.
- Individual permutation: shuffle one predictor column across rows of the
  outer score fold 20 times, preserving all other columns; importance is
  baseline AP minus permuted AP.
- Group permutation: jointly shuffle rows for each predeclared feature
  family, preserving within-family values and correlations; importance is
  baseline AP minus permuted AP. Families partition all 22 predictors:
  - frequency: `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)`;
  - jitter: `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`,
    `MDVP:PPQ`, `Jitter:DDP`;
  - shimmer: `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`,
    `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA`;
  - noise/harmonics: `NHR`, `HNR`;
  - nonlinear dynamics: `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE`.
- Use deterministic seeds derived from the outer seed, fold, model, and
  feature/group index. Do not rank or filter variables using this result
  before computing all registered repetitions.
- Logistic coefficients: extract each fold pipeline's standardized
  coefficient for each input feature and its selected `C`; do not fit a
  substitute or combine one-hot-expanded columns. Interpret a coefficient as
  a regularized conditional log-odds association per one standard-deviation
  feature change, not an effect.

## D. Stability summaries

- Preserve all 20 permutation drops for every feature/group and fold.
- Report fold-level mean and standard deviation; summarize model-feature and
  group ranks across the 9 folds; report the number of folds in which each
  feature has positive permutation importance and each logistic coefficient
  has its majority sign.
- Report per-fold coefficient values and ranges across folds. Do not pool
  coefficients as if folds were independent.
- Do not calculate confidence intervals, p-values, or significance tests.
  Grouped folds and repeated recordings are dependent; the small outer score
  folds make individual rankings especially unstable.
- Correlated voice measures can substitute for each other. Individual
  permutation can understate shared information; joint family permutation
  measures a different, broader reliance. Neither is causal importance.

## E. Run and invalidation

1. Freeze this protocol digest in `MASTER-RESEARCH-STATE.json` before any
   new scoring or permutation.
2. Verify Phase 2C and source/prepared hashes and exact fold-plan
   reconstruction. Stop on any mismatch; do not repair or refit models.
3. Use a fresh `VersionedRun` named
   `phase2f-parkinsons-explanation-stability-v2` outside project data/models/
   reports/docs. Hash all input pipelines and outputs.
4. Require row/target identity, probability tolerance, and exact AP replay, 9
   folds per family, 20 permutations per feature/group/fold, and no fit calls.
5. Invalidate affected results if pipeline/prediction/AP replay, feature
   alignment, fold support, model coefficient mapping, or hashes differ.

## F. Interpretation limits

The source has 195 recordings and an unresolved 31-person versus 32-parsed-
prefix discrepancy. Prefixes are not validated subject identities. The data
are small, from one UCI source, and historical test results for all candidate
families were already exposed. Explanations are limited to the training-only
outer folds and do not establish participant-level, clinical, causal,
fairness, or external-validity claims.
