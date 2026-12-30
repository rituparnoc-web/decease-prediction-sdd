import json
from pathlib import Path

import pytest

from src.inference.predict import run_prediction


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "data" / "external" / "inference_samples"


def _load_sample(name: str) -> dict:
    path = SAMPLES_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "dataset_name,sample_file",
    [
        ("diabetes", "diabetes_sample.json"),
        ("heart", "heart_sample.json"),
        ("kidney", "kidney_sample.json"),
    ],
)
def test_run_prediction_single_record(dataset_name: str, sample_file: str) -> None:
    payload = _load_sample(sample_file)

    result = run_prediction(dataset_name=dataset_name, input_data=payload, models_dir=MODELS_DIR)

    assert result["dataset"] == dataset_name
    assert result["record_count"] == 1

    prediction = result["results"][0]
    assert "predicted_class" in prediction
    assert "validation_warnings" in prediction
    assert "model_metric_summary" in prediction

    assert prediction["class_probabilities"] is not None
    assert isinstance(prediction["top_class_probability"], float)

    if dataset_name == "heart":
        assert "model_warning" in prediction
        assert "baseline logistic regression model" in prediction["model_warning"]
        assert len(prediction["class_probabilities"]) >= 3


def test_run_prediction_batch_json_records() -> None:
    payload = _load_sample("heart_batch.json")

    result = run_prediction(dataset_name="heart", input_data=payload, models_dir=MODELS_DIR)

    assert result["record_count"] == 2
    assert len(result["results"]) == 2


def test_missing_required_column_raises_validation_error() -> None:
    payload = {
        "Pregnancies": 6,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 0,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
    }

    with pytest.raises(ValueError, match="Missing required columns"):
        run_prediction(dataset_name="diabetes", input_data=payload, models_dir=MODELS_DIR)


@pytest.mark.parametrize("dataset_name", ["brfss_diabetes", "brfss_heart", "brfss_kidney"])
def test_brfss_serving_artifact_uses_saved_schema_and_threshold(dataset_name: str) -> None:
    payload = {
        "_AGE80": 50, "PHYSHLTH": 0, "MENTHLTH": 0, "_BMI5": 26.0,
        "GENHLTH": 2, "EXERANY2": 1, "_SMOKER3": 4, "SEXVAR": 2,
        "EDUCA": 6, "INCOME3": 8, "EMPLOY1": 1, "_RACE": 1,
        "PERSDOC3": 1, "MEDCOST1": 2, "CHECKUP1": 1,
    }
    model_dir = MODELS_DIR / dataset_name
    config = json.loads((model_dir / "train_config.json").read_text(encoding="utf-8"))
    schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))

    result = run_prediction(dataset_name=dataset_name, input_data=payload, models_dir=MODELS_DIR)

    prediction = result["results"][0]
    threshold = config["decision_thresholds"]["selected"]["threshold"]
    assert set(payload) == set(schema["feature_columns"])
    assert result["artifact_paths"]["model_path"] == str(model_dir / config["serving_pipeline_file"])
    assert prediction["decision_threshold"] == threshold
    assert prediction["predicted_class"] == int(prediction["class_probabilities"]["1"] >= threshold)
