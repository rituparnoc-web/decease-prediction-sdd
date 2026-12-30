# Problem Statement

## Confirmed Research Objective

Comparative Evaluation of Machine Learning Algorithms for Multi-Disease
Classification Using Heterogeneous Healthcare Datasets.

Healthcare research datasets differ in population, measurement, missingness,
labels, class balance, and sampling design. These differences complicate
reproducible, fair comparisons of machine learning algorithms and can make
unqualified claims about generalization misleading.

The project compares models **within separate dataset-specific tasks** using
documented preprocessing, validation-based selection, held-out evaluation,
and explicit limitations. The legacy, BRFSS, and public benchmark datasets
are not combined as a single patient cohort or treated as equivalent tasks.
The project is research software, not a clinically validated diagnostic or
decision-support system.

## Objectives

1. Document each dataset's provenance, target, features, eligibility, and limitations.
2. Compare candidate algorithms using reproducible splits and train-fitted preprocessing.
3. Study class imbalance, data quality, feature choices, calibration, and robustness
   using appropriate task-specific metrics and uncertainty.
4. Evaluate generalization using defensible held-out, grouped, or cross-year designs,
   without using test outcomes for model or threshold selection.
5. Develop interpretable, non-causal explanations and transparent experiment records.

## Interpretation and Boundaries

- BRFSS targets classify self-reported prior diagnoses, not future disease onset.
- NHANES anemia is a same-visit hemoglobin-threshold task with correlated CBC inputs.
- Small or specialized benchmarks do not establish broad clinical generalization.
- Existing CLI inference and static previews are secondary utilities; an
  application or deployment is not the primary research objective.
- Some source provenance, target semantics, and validation questions remain
  unresolved; see [legacy provenance](../datasets/LEGACY-DATASET-PROVENANCE.md)
  and the [Phase 1 report](../reports/PHASE-1-IMPLEMENTATION-REPORT.md).
