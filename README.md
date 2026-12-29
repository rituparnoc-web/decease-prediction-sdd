# Disease Prediction SDD

Notebook-first data preparation, baseline training, and inference utilities for diabetes, heart disease, and kidney disease:
- diabetes
- heart disease
- kidney disease (CKD)

## Project Goals
- Build a reproducible preprocessing workflow across all datasets.
- Train baseline logistic regression models with saved artifacts.
- Run validated single-record and batch inference from CLI.

## Repository Structure
- `data/raw`: source CSV files.
- `data/processed`: cleaned, standardized, and encoded datasets.
- `notebooks/01_eda/dataset_preprocessing.ipynb`: primary preprocessing notebook.
- `src/training`: baseline training scripts.
- `src/inference`: model loading and prediction CLI.
- `models/<dataset>`: saved model pipeline, schema, metrics, and config.
- `reports`: generated metric summaries.
- `app/ui/preview.html`: lightweight HTML preview for training and inference outputs.
- `tests`: training and inference tests.

## Setup
Use Python 3.11+ and a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you need development dependencies:

```powershell
pip install -r requirements-dev.txt
```

## Data Preprocessing Workflow
Primary workflow documentation is in `SPEC.md` and implemented in:
- `notebooks/01_eda/dataset_preprocessing.ipynb`

Related workflow docs:
- `docs/modeling/TRAINING-PLAN.md`
- `docs/modeling/TRAINING-SUMMARY.md`
- `docs/inference/INFERENCE-PLAN.md`
- `docs/inference/INFERENCE-SUMMARY.md`

Expected high-level order:
1. Token standardization
2. Label encoding
3. Feature/target split
4. Missing-target cleanup
5. Feature scaling
6. Optional diagnostics

Generated dataset artifacts are written to `data/processed`.

### BRFSS 2024 Cohort

The project also includes a larger CDC BRFSS respondent cohort for three separate self-reported diagnosis tasks. It is intentionally kept separate from the legacy datasets because their populations and feature schemas are incompatible.

Download the pinned CDC-derived Parquet conversion:

```powershell
curl.exe -fL --output data/external/brfss_2024.parquet "https://huggingface.co/datasets/hesscl/quackrfss/resolve/4bfe403a04fea665db5b8495194d0f82471753dc/data/BRFSS_2024.parquet?download=true"
```

Prepare target-specific cohorts and generate EDA outputs:

```powershell
.\.venv\Scripts\python.exe -m src.features.brfss_2024
```

The command writes `brfss_diabetes.csv`, `brfss_heart.csv`, and `brfss_kidney.csv` under `data/processed`, plus `docs/datasets/brfss-2024-eda.md`, JSON, and figures. It excludes ambiguous target responses and leaves predictor missing values for the train-only imputers.

### Additional Public Disease Benchmarks

The repository also contains separate public UCI liver, Parkinson's, and breast-diagnostic benchmarks plus an NHANES 2021-2023 anemia cohort. Download instructions, labels, limitations, and citations are in [PUBLIC-DISEASE-BENCHMARKS.md](docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md). After placing the source files under `data/external/`, prepare the CSVs and provenance manifest:

```powershell
.\.venv\Scripts\python.exe -m src.features.public_disease_benchmarks
```

Train and compare these four tasks without touching existing serving artifacts:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models `
	--dataset public-benchmarks `
	--candidate-dir models/public_benchmark_candidates `
	--output reports/public-disease-model-comparison.json `
	--markdown-output docs/reports/public-disease-model-comparison.md `
	--chart-output reports/figures/public-disease-model-comparison.png
```

The Parkinson task uses group-disjoint splits and grouped logistic cross-validation. NHANES anemia is a threshold-derived current-status classification task; the measured hemoglobin used to define the label is excluded from model features.

## Train Baseline Logistic Models
Train for all configured datasets:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_logistic --dataset all
```

Train for a single dataset (`diabetes`, `heart`, or `kidney`):

```powershell
.\.venv\Scripts\python.exe -m src.training.train_logistic --dataset heart
```

Train the three BRFSS tasks with the same train/validation/test, CV, artifact, and inference pipeline:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_logistic --dataset brfss-all
```

The existing `--dataset all` continues to train only the original diabetes, heart, and kidney datasets. BRFSS outputs are stored separately under `models/brfss_diabetes`, `models/brfss_heart`, and `models/brfss_kidney`.

Compare logistic regression, 12-feature HistGradientBoosting, and a 15-feature healthcare-access/recency ablation, plus survey-weight and sigmoid-calibration analyses. The validation PR-AUC winner is promoted for inference:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_brfss_models
```

This command verifies the saved split fingerprints, writes the comparison to `reports/brfss-model-comparison.json` and `docs/reports/brfss-model-comparison.md`, keeps logistic and 12-feature tree baselines, and configures inference to use `selected_pipeline.joblib`. Added predictors are `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`; these measure access/use of care, not only biological risk. Run the frozen 2024 models on the 2023 release with `python -m src.training.validate_brfss_external` for a historical transportability check.

Compare the Step 7 model families across the three legacy and three BRFSS tasks:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models --dataset all
```

Use `--dataset legacy-all`, `--dataset brfss-all`, or a single configured task to limit a run. This command trains logistic regression, random forest, XGBoost, linear SVM, and an MLP; BRFSS tasks also include the existing HistGradientBoosting candidate. It writes candidate pipelines under `models/comparison_candidates/` without changing serving artifacts, plus `reports/model-comparison.json`, `reports/figures/model-comparison.png`, and `docs/reports/model-comparison.md`. Binary winners are selected independently by validation PR-AUC; legacy multiclass heart disease uses validation macro F1. Test metrics are reported after selection and are not used to choose models. The legacy dataset input hashes currently differ from saved baseline configurations, so the report flags the newly recreated deterministic legacy splits and cautions against direct comparison to older metrics.

Download the pinned 2023 BRFSS conversion before running that external-year check:

```powershell
curl.exe -fL --output data/external/brfss_2023.parquet "https://huggingface.co/datasets/hesscl/quackrfss/resolve/4bfe403a04fea665db5b8495194d0f82471753dc/data/BRFSS_2023.parquet?download=true"
.\.venv\Scripts\python.exe -m src.training.validate_brfss_external
```

The training command writes artifacts under:
- `models/diabetes`
- `models/heart`
- `models/kidney`

Each dataset folder includes:
- `logistic_pipeline.joblib`
- `feature_schema.json`
- `metrics.json`
- `train_config.json`

## Summarize Training Metrics
Generate JSON and Markdown summaries from saved model metrics:

```powershell
.\.venv\Scripts\python.exe -m src.training.summarize_metrics `
	--models-dir models `
	--output reports/training-metrics-summary.json `
	--markdown-output docs/reports/training-metrics-summary.md
```

## Run Inference
Use dataset-specific model artifacts with JSON or CSV input.

Single JSON record (from sample file):

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict `
	--dataset diabetes `
	--input-file data/external/inference_samples/diabetes_sample.json
```

From JSON file:

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict `
	--dataset heart `
	--input-file data/external/inference_samples/heart_sample.json
```

From JSON file (batch list):

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict `
	--dataset heart `
	--input-file data/external/inference_samples/heart_batch.json `
	--output reports/heart-predictions.json
```

From CSV file (batch):

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict `
	--dataset heart `
	--input-csv path/to/input.csv `
	--output reports/heart-predictions.json
```

BRFSS inference uses the selected serving model's 15-feature schema. Include the three access and checkup features (`PERSDOC3`, `MEDCOST1`, and `CHECKUP1`) along with the 12 baseline predictors:

```powershell
.\.venv\Scripts\python.exe -m src.inference.predict `
	--dataset brfss_diabetes `
	--input-json '{"_AGE80":50,"PHYSHLTH":0,"MENTHLTH":0,"_BMI5":26.0,"GENHLTH":2,"EXERANY2":1,"_SMOKER3":4,"SEXVAR":2,"EDUCA":6,"INCOME3":8,"EMPLOY1":1,"_RACE":1,"PERSDOC3":1,"MEDCOST1":2,"CHECKUP1":1}'
```

## Lightweight Preview UI
Open the static preview page to visualize saved training metrics and sample inference outputs:
- `app/ui/preview.html`

The preview renders:
- dataset-level training metrics
- human-readable predicted class labels for diabetes, heart, and kidney outputs
- encoded class IDs for traceability
- top class probability and per-class probability bars

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Notes
- This project currently provides baseline models and is not for clinical decision-making.
- BRFSS targets represent self-reported prior diagnoses; current BRFSS training is an unweighted baseline even though the EDA reports survey-weighted prevalence.
- Keep preprocessing behavior and documentation synchronized when changing notebook logic.
