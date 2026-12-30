# Inference Pipeline Summary

## Scope
This document summarizes the current inference implementation for:
- diabetes
- heart
- kidney

Primary module:
- `src/inference/predict.py`

Primary tests:
- `tests/test_inference_pipeline.py`

## Inputs
The inference CLI accepts one of the following input sources:
- `--input-json` (single object or list of objects)
- `--input-file` (JSON object or JSON list)
- `--input-csv` (batch records from CSV)

Supported dataset selector:
- `--dataset {diabetes,heart,kidney}`

## Artifact Usage
Per dataset, inference loads artifacts from `models/<dataset>/`:
- `logistic_pipeline.joblib` (required)
- `feature_schema.json` (required)
- `metrics.json` (optional)
- `train_config.json` (optional)

The saved pipeline artifact is used directly for prediction, so preprocessing and model logic are consistent with training.

## Validation and Normalization Flow
1. Validate dataset name against configured datasets.
2. Load artifacts and required feature columns from schema.
3. Validate each record:
- required columns must exist
- extra columns are ignored with warnings
- missing values are allowed and passed through as `NaN`
- numeric/categorical numeric-like values are coerced
4. For heart categorical features, warn when values are outside known encoded categories.
5. Apply dataset-aware suspicious-range warnings.

Validation raises clear `ValueError` messages for malformed inputs.

## Prediction Flow
1. Build dataframe and reindex to schema feature order.
2. Run `pipeline.predict`.
3. If available, run `pipeline.predict_proba` and return per-class probabilities.
4. Attach metric summary from `metrics.json` when present.
5. Build deterministic JSON response for single or batch records.

## Response Fields
Per prediction result:
- `predicted_class`
- `predicted_class_label` (human-readable label for all supported datasets)
- `class_probabilities` (if supported)
- `top_class_probability`
- `validation_warnings`
- `model_metric_summary`

Top-level response includes:
- `dataset`
- `record_count`
- `results`
- `artifact_paths`
- `pipeline_type`

## Heart Baseline Warning
Heart predictions include a built-in warning that the current model is a baseline logistic regression with modest macro F1 and should not be used for clinical decision-making.

## Supported Commands
Single JSON file inference:
```powershell
.\.venv\Scripts\python.exe -m src.inference.predict --dataset diabetes --input-file data/external/inference_samples/diabetes_sample.json
```

Heart single JSON file inference:
```powershell
.\.venv\Scripts\python.exe -m src.inference.predict --dataset heart --input-file data/external/inference_samples/heart_sample.json
```

Kidney single JSON file inference:
```powershell
.\.venv\Scripts\python.exe -m src.inference.predict --dataset kidney --input-file data/external/inference_samples/kidney_sample.json
```

Heart batch inference from JSON list:
```powershell
.\.venv\Scripts\python.exe -m src.inference.predict --dataset heart --input-file data/external/inference_samples/heart_batch.json --output reports/heart-inference-output.json
```

Inline JSON inference:
```powershell
.\.venv\Scripts\python.exe -m src.inference.predict --dataset diabetes --input-json '{"Pregnancies":6,"Glucose":148,"BloodPressure":72,"SkinThickness":35,"Insulin":0,"BMI":33.6,"DiabetesPedigreeFunction":0.627,"Age":50}'
```

## Local Research Playground API
`python -m app.api` (or `scripts/start-playground.ps1`) serves a localhost-only FastAPI layer in `app/api` over a service layer in `app/services`; the React/TypeScript interface in `app/web` is built to `app/web/dist` and served by the same process. The service calls `run_prediction` from `src/inference/predict.py` and does not reimplement preprocessing, class mapping, probabilities, or the BRFSS threshold rule. Endpoints:
- `GET /api/health`: service status and per-task artifact availability.
- `GET /api/tasks`: the six serving tasks grouped by family (`legacy`, `brfss`).
- `GET /api/tasks/{task_id}/schema`: feature order, types, categories, verified descriptions, and sample inputs, built from `feature_schema.json` and the dataset configuration.
- `GET /api/tasks/{task_id}/metadata`: dataset, target definition, model family, threshold policy, saved evaluation metrics with their split, and limitations.
- `POST /api/predict`: `{"task_id": ..., "features": {...}}`. Returns the predicted class and label, per-class probabilities, the BRFSS threshold and whether it was met, warnings, a research disclaimer, and model/schema identifiers (artifact file name and SHA-256, not filesystem paths).

Errors share one shape, `{"error": {"code", "message", "fields"}}`, with codes such as `unknown_task` (404), `validation_error` (422), `missing_artifact` and `schema_mismatch` (503), and `payload_too_large` (413). Submitted values are neither logged nor stored. Probabilities are estimated class probabilities from research models, not clinical risk. Tests: `tests/test_playground_*.py` and the frontend suite in `app/web`. Parity with the CLI is covered by tests that call both paths on identical inputs.

## Test Status
Current automated tests validate:
- single-record inference for all datasets
- batch list inference for heart
- missing-required-column validation failure path

Test file:
- `tests/test_inference_pipeline.py`

## Current Constraints
- This is baseline model inference, not clinical decision support.
- Class label text mapping is implemented for all supported datasets.
- CSV inference is supported by CLI, but repository sample inputs are currently JSON files.

## BRFSS 2024 Tasks
Inference is also available for `brfss_diabetes`, `brfss_heart`, and `brfss_kidney`. Each task loads its own saved pipeline and schema from `models/<dataset>/` and expects the prepared predictors documented in `SPEC.md` (15 for the current access-augmented serving models).

BRFSS serving loads the selected calibrated `selected_pipeline.joblib`, chosen using unweighted validation PR-AUC after comparing logistic, 12-feature HistGradientBoosting, and a 15-feature access-augmented tree. `PERSDOC3`, `MEDCOST1`, and `CHECKUP1` measure care access/use and can proxy prior diagnosis. Logistic and uncalibrated tree baseline artifacts remain available. The selected validation-F1 threshold is loaded from `train_config.json` and applied to predicted probabilities.

BRFSS responses describe self-reported prior diagnoses. Model probabilities and predicted labels must not be interpreted as clinical diagnoses. Unweighted models are selected for prediction; a survey-weighted fit is retained as a sensitivity comparison using `_LLCPWT`, without full complex-design variance estimation.
