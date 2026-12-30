# Disease Prediction SDD

Research code for comparing machine learning algorithms on separate heterogeneous
disease-classification datasets: legacy diabetes, heart and kidney datasets;
BRFSS self-reported diagnoses; and public liver, Parkinson's, breast-diagnostic
and anemia benchmarks. These datasets are not a single combined cohort.

## Project Goals
- Compare algorithms within each task using appropriate, reproducible evaluation.
- Investigate data quality, leakage, calibration, robustness, and interpretability.
- Preserve research artifacts and document limitations; inference is secondary.

## Repository Structure
- `data/raw`: source CSV files.
- `data/processed`: cleaned, standardized, and encoded datasets.
- `notebooks/01_eda/dataset_preprocessing.ipynb`: primary preprocessing notebook.
- `src/training`: baseline training scripts.
- `src/inference`: model loading and prediction CLI.
- `models/<dataset>`: saved model pipeline, schema, metrics, and config.
- `reports`: generated metric summaries.
- `app/ui/preview.html`: lightweight HTML preview for training and inference outputs.
- `app/services`, `app/api`, `app/web`: local research inference playground (service layer, FastAPI API, React/TypeScript interface). See [Research Inference Playground](#research-inference-playground).
- `scripts`: playground startup script and test-fixture exporter.
- `tests`: training, inference, and playground API tests.

## Setup
Use a virtual environment. The historical `requirements.txt` research pins
were not compatible with the six saved serving models in the tested Python
3.12.10 environment. Python 3.11 has not been tested.

```powershell
python -m venv .venv-new
.\.venv-new\Scripts\Activate.ps1
pip install -r requirements.txt
```

This is the historical dependency set, not the certified research or serving
environment.

If you need development dependencies:

```powershell
pip install -r requirements-dev.txt
```

For saved-model inference, a fresh Windows x86-64 environment using CPython
3.14.3 and `requirements-serving.txt` passed six-model compatibility checks:

```powershell
py -3.14 -m venv .venv-serving
.\.venv-serving\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-serving.txt
.\.venv-serving\Scripts\python.exe -m pip check
.\.venv-serving\Scripts\python.exe -m unittest discover -s tests -p test_serving_compatibility.py -v
```

Create `.venv-serving` only if it does not already exist. This specification
is for inference, not training or the full test suite; other platforms,
Python versions and future package availability are unverified. Load only
trusted joblib artifacts. See the [Phase 1.6 report](docs/reports/PHASE-1.6-IMPLEMENTATION-REPORT.md).

For the complete tested research environment, use Windows x86-64 and CPython
3.14.x. The exact dependency set is pinned in `requirements-research.txt`;
that file does not install Python. It was installed and tested with CPython
3.14.0, `pip check`, and the full test suite:

```powershell
py -3.14 -m venv .venv-research
.\.venv-research\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv-research\Scripts\python.exe -m pip check
.\.venv-research\Scripts\python.exe -m pytest -q
```

For versioned research output, provide a new experiment ID and an existing
output root outside input directories and protected project artifact folders.
The generic training/comparison runner, specialized BRFSS comparison,
external-year evaluator, metrics summarizer, and BRFSS/public benchmark
preparation CLIs support versioned output. Example:

```powershell
.\.venv-research\Scripts\python.exe -m src.training.run_experiment train `
	--dataset diabetes --experiment-id diabetes-v2 `
	--experiment-root C:\path\to\existing\experiments
```

See [experiment versioning](docs/project/EXPERIMENT-VERSIONING.md) for all
supported commands, manifest fields, path limits, and legacy behavior. Direct
legacy commands remain available for compatibility, but keep their historical
output paths and can overwrite artifacts.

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
.\.venv-research\Scripts\python.exe -m src.features.brfss_2024 `
	--experiment-id brfss-preparation-v2 `
	--experiment-root C:\path\to\existing\experiments
```

The versioned command writes all prepared CSVs, EDA reports, figures, and a
manifest under the reserved experiment directory. It excludes ambiguous target
responses and leaves predictor missing values for the train-only imputers.
Without the experiment flags, the historical command writes to `data/processed`
and the repository report paths.

### Additional Public Disease Benchmarks

The repository also contains separate public UCI liver, Parkinson's, and breast-diagnostic benchmarks plus an NHANES 2021-2023 anemia cohort. Download instructions, labels, limitations, and citations are in [PUBLIC-DISEASE-BENCHMARKS.md](docs/datasets/PUBLIC-DISEASE-BENCHMARKS.md). After placing the source files under `data/external/`, prepare the CSVs and provenance manifest:

```powershell
.\.venv-research\Scripts\python.exe -m src.features.public_disease_benchmarks `
	--experiment-id public-preparation-v2 `
	--experiment-root C:\path\to\existing\experiments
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

For ILPD, the separately versioned [Phase 2B evaluation](docs/reports/PHASE-2B-LIVER-EVALUATION-REPORT.md)
keeps identical predictor profiles together without removing any records.
The [frozen protocol](docs/research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md)
distinguishes the training-only stability analysis from the winner-only
held-out test. See [experiment versioning](docs/project/EXPERIMENT-VERSIONING.md)
for the run command. The historical public benchmark results are unchanged.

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
.\.venv-research\Scripts\python.exe -m src.training.compare_brfss_models `
	--experiment-id brfss-comparison-v2 `
	--experiment-root C:\path\to\existing\experiments
```

This versioned command reads the existing model configs, schemas, metrics and
pipelines without modifying them. It verifies saved split fingerprints and
places every candidate, config, schema, report and figure under the experiment
directory. It keeps logistic and 12-feature tree baselines, and preserves the
existing model-selection, calibration and threshold behavior. Added predictors
are `PERSDOC3`, `MEDCOST1`, and `CHECKUP1`; these measure access/use of care,
not only biological risk.

Compare the Step 7 model families across the three legacy and three BRFSS tasks:

```powershell
.\.venv\Scripts\python.exe -m src.training.compare_models --dataset all
```

Use `--dataset legacy-all`, `--dataset brfss-all`, or a single configured task to limit a run. This command trains logistic regression, random forest, XGBoost, linear SVM, and an MLP; BRFSS tasks also include the existing HistGradientBoosting candidate. It writes candidate pipelines under `models/comparison_candidates/` without changing serving artifacts, plus `reports/model-comparison.json`, `reports/figures/model-comparison.png`, and `docs/reports/model-comparison.md`. Binary winners are selected independently by validation PR-AUC; legacy multiclass heart disease uses validation macro F1. Test metrics are reported after selection and are not used to choose models. The existing legacy baseline configurations do not record input hashes or split fingerprints, so equivalence to their historical inputs and splits is unverified, not a demonstrated hash mismatch.

Download the pinned 2023 BRFSS conversion before running the frozen external-year check:

```powershell
curl.exe -fL --output data/external/brfss_2023.parquet "https://huggingface.co/datasets/hesscl/quackrfss/resolve/4bfe403a04fea665db5b8495194d0f82471753dc/data/BRFSS_2023.parquet?download=true"
.\.venv-research\Scripts\python.exe -m src.training.validate_brfss_external `
	--experiment-id brfss-external-v2 `
	--experiment-root C:\path\to\existing\experiments
```

The versioned evaluator records input hashes and thresholds before scoring and
checks report provenance and input hashes before completion. A nonmatching
source hash is reported with an unknown revision; historical evaluations are
not retroactively verified.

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
.\.venv-research\Scripts\python.exe -m src.training.summarize_metrics `
	--models-dir models `
	--experiment-id metrics-summary-v2 `
	--experiment-root C:\path\to\existing\experiments
```

Versioned summarization reads saved `metrics.json` files and writes both summary
formats into the experiment directory. Omit the experiment flags only when
intentionally using the historical report paths.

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

## Research Inference Playground
A local, research-only web interface over the six saved serving models (legacy diabetes, heart and kidney; BRFSS diabetes, heart/heart attack and kidney). It is a thin FastAPI layer over `src/inference/predict.py` plus a React/TypeScript interface; it does not retrain, promote or modify any model, dataset or schema. Forms are generated from each task's saved feature schema, BRFSS classes follow the validation-selected threshold, and nothing submitted is logged or stored. Public benchmark candidates are not served. Output is a research model classification, not a clinical diagnosis.

Install the API dependencies once (on top of the serving environment) and start it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\scripts\start-playground.ps1 -OpenBrowser
```

The script builds the web interface when `app\web\dist` is missing (Node.js 20.19 or newer is required for that one-time build; use `-Rebuild` to force it) and serves everything at `http://127.0.0.1:8000/`. Use `-Port` to change the port. Equivalent manual start, after `npm ci` and `npm run build` inside `app\web`:

```powershell
.\.venv\Scripts\python.exe -m app.api --port 8000
```

The header has a color theme switch (System, Light, Dark). System follows the operating system and is the default; an explicit Light or Dark choice is remembered in the browser's local storage under `playground.theme`. That preference is the only thing the interface keeps in the browser, and entered values are never stored.

The server binds to localhost and rejects other `Host` headers. For development, `npm run dev` inside `app\web` serves the interface on port 5173 and proxies `/api` to port 8000. Frontend checks run from `app\web` (`npm test`, `npm run typecheck`, `npm run build`). `scripts/export_playground_fixtures.py --check` confirms the frontend test fixtures still match the live API. Details, verification results and limitations: [implementation report](docs/reports/RESEARCH-INFERENCE-UI-IMPLEMENTATION-REPORT.md).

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
- Legacy source identity, licensing, and diabetes zero-value semantics remain unresolved; see [legacy provenance](docs/datasets/LEGACY-DATASET-PROVENANCE.md).
- BRFSS targets represent self-reported prior diagnoses; current BRFSS training is an unweighted baseline even though the EDA reports survey-weighted prevalence.
- Keep preprocessing behavior and documentation synchronized when changing notebook logic.
