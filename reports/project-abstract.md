# AI-Based Multi-Disease Prediction System for Diabetes, Heart Disease, and Chronic Kidney Disease

**Student:** Rituparno Chatterjee (26255)

**Organisation:** Wipro Limited

**Date:** 10th August 2026

## 1. Problem Context and Research Gap

Diabetes, heart disease, and chronic kidney disease (CKD) contribute substantially to global morbidity and premature mortality [1]. Structured patient data provide opportunities for early risk prediction using machine learning. However, existing disease-prediction studies often differ in their preprocessing, modelling, and evaluation methods, limiting reproducibility and meaningful comparison across studies. Inadequate reporting of data-leakage controls and inconsistent treatment of invalid or implausible values further affect the reliability of reported results. This project addresses these limitations by developing an AI-based multi-disease prediction system that applies a reproducible pipeline designed to prevent information leakage between model development and evaluation data while retaining disease-specific preprocessing and modelling requirements.

## 2. Research Objective

This project aims to design, implement, and evaluate an AI-based multi-disease prediction system for diabetes, heart disease, and CKD using structured patient data. The proposed system will integrate data ingestion, schema validation, disease-specific preprocessing, model training and selection, evaluation, and single-record and batch inference within a modular machine-learning pipeline. It will use separately trained and evaluated models for each disease rather than a single universal model for all three conditions. Reproducibility and auditability will be supported through consistent preprocessing, version-controlled configurations, and traceable model artefacts.

## 3. Research Questions

1. Can a configurable machine-learning pipeline support diabetes, heart disease, and CKD prediction while preserving the disease-specific preprocessing and modelling requirements of each task?
2. How do tree-based candidate models compare with dummy-classifier and logistic-regression baselines under consistent, stratified evaluation protocols?
3. Does the unusually high preliminary CKD performance reflect genuine class structure, or is it influenced by data leakage, proxy features, duplicate records, or dataset-specific characteristics that may limit generalisability?
4. How stable, interpretable, and well calibrated are the selected disease-specific models, and how does binary, multiclass, or ordinal formulation affect heart disease prediction performance?

## 4. Proposed Methodology

Three publicly available, anonymised datasets will be used for diabetes binary classification [2], CKD binary classification [3], and heart disease severity prediction at levels 0 to 4 [4]. All data-dependent preprocessing, including imputation, encoding, scaling, feature processing, and resampling, will be restricted to training data. Invalid values will be identified using dataset documentation and defensible domain constraints, while clinically plausible extremes will be retained. Class imbalance will be addressed through class weighting or within-fold resampling where required. A stratified test set will be reserved for final evaluation, while repeated stratified cross-validation will support model selection and hyperparameter tuning. Dummy-classifier and logistic-regression baselines will be compared with decision trees, random forests, and gradient-boosted trees. Reproducibility will be supported through version-controlled configurations, fixed random seeds, serialised pipelines, and traceable model artefacts.

## 5. Evaluation Strategy

Model-level evaluation will assess discrimination, class-wise performance, calibration, and stability using task-appropriate metrics, including ROC-AUC, F1-score, balanced accuracy, per-class recall, confusion matrices, and log loss. Results will be summarised across repeated validation runs to quantify performance variability. Model interpretability will be examined using logistic-regression coefficients and permutation importance or SHAP-based analysis for selected tree-based models. System-level evaluation will verify schema validation, consistency between training and inference preprocessing, reproducibility of training outputs, handling of missing or invalid inputs, and traceability of model versions and configurations.

## 6. Preliminary Feasibility

An initial pipeline and inference workflow have been developed to assess technical feasibility. Unverified preliminary experiments using logistic regression produced an ROC-AUC of approximately 0.85 for diabetes and a macro-averaged ROC-AUC of approximately 0.79 for multiclass heart disease prediction. These results are preliminary feasibility indicators and have not yet been confirmed using the full evaluation protocol. The CKD model showed unusually strong class separation on the available dataset. This result will be investigated through data-leakage audits, duplicate-record checks, proxy-feature ablation, repeated validation, and calibration analysis before any substantive conclusions are drawn.

## 7. Expected Contribution and Deliverables

The primary contribution will be an AI-based multi-disease prediction system supported by a reproducible, leakage-audited, and systematically evaluated machine-learning framework. The expected deliverables are:

- A configurable prediction system with disease-specific preprocessing pipelines and versioned model artefacts for diabetes, heart disease, and CKD.
- Comparative evaluation results with reproducible experiment configurations for the selected candidate models.
- Single-record and batch inference, supported by a lightweight demonstration interface.
- A thesis documenting the methodology, findings, limitations, experimental configurations, and reproducibility artefacts.

## 8. Scope and Clinical-Use Limitation

This project will use only publicly available, anonymised datasets. The resulting models and system will be research prototypes intended solely for academic and methodological evaluation. The system is not a medical device, does not provide clinical diagnoses, and is not intended to replace assessment or decision-making by qualified healthcare professionals. The system and its models have not undergone external or prospective clinical validation or regulatory review.

---

## References

[1] World Health Organization, "Mortality and Global Health Estimates: Leading Causes of Death and Disability," Global Health Observatory, 2021 estimates. Available: https://www.who.int/data/gho/data/themes/mortality-and-global-health-estimates.

[2] J. W. Smith, J. E. Everhart, W. C. Dickson, W. C. Knowler, and R. S. Johannes, "Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus," *Proceedings of the Annual Symposium on Computer Application in Medical Care*, pp. 261--265, 1988. Dataset available at: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database.

[3] L. J. Rubini, P. Soundarapandian, and P. Eswaran, "Chronic Kidney Disease Data Set," UCI Machine Learning Repository, 2015. Available: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease. Also available: https://www.kaggle.com/datasets/mansoordaku/ckdisease.

[4] A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, "Heart Disease Data Set," UCI Machine Learning Repository, 1988. Available: https://archive.ics.uci.edu/dataset/45/heart+disease. Also available: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data.