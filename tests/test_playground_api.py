"""Backend tests for the local research inference playground API.

Tests use the real saved serving artifacts read-only. Missing-artifact scenarios
use temporary model directories. Nothing here trains, writes, or promotes a model.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.api import __main__ as runner  # noqa: E402
from app.api import schemas  # noqa: E402
from app.api.main import MAX_BODY_BYTES, create_app  # noqa: E402
from app.services.tasks import TASKS  # noqa: E402
from src.inference.predict import run_prediction  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLES = ROOT / "data" / "external" / "inference_samples"
TASK_IDS = list(TASKS)
BRFSS_TASK_IDS = [task_id for task_id in TASK_IDS if task_id.startswith("brfss-")]
BRFSS_THRESHOLDS = {
    "brfss-diabetes": 0.23353865235848908,
    "brfss-heart": 0.19664839566370437,
    "brfss-kidney": 0.11527058866416934,
}
# Recorded predictions of the trusted serving artifacts (see tests/test_serving_compatibility.py).
RECORDED = {
    "legacy-diabetes": (1, [0.19782261633386133, 0.8021773836661387]),
    "legacy-heart": (
        4,
        [0.14246132278197718, 0.07701523702832348, 0.20069870608850554, 0.23676906955370397, 0.3430556645474898],
    ),
    "legacy-kidney": (0, [0.809715555739413, 0.19028444426058702]),
    "brfss-diabetes": (0, [0.9656904596444326, 0.034309540355567415]),
    "brfss-heart": (0, [0.9908386499111306, 0.009161350088869473]),
    "brfss-kidney": (0, [0.9890368070619939, 0.010963192938006048]),
}
PATH_PATTERN = re.compile(r"[A-Za-z]:\\|/Users/|\\\\|Traceback|site-packages|\.py\b")


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    # An empty static dir keeps these tests independent of whether app/web/dist has been built.
    static_dir = tmp_path_factory.mktemp("no-web-build")
    return TestClient(create_app(static_dir=static_dir, warm_up=False), base_url="http://localhost")


def post_predict(client: TestClient, task_id: str, features: dict[str, Any]):
    return client.post("/api/predict", json={"task_id": task_id, "features": features})


def sample_features(client: TestClient, task_id: str, index: int = 0) -> dict[str, Any]:
    return client.get(f"/api/tasks/{task_id}/schema").json()["samples"][index]["features"]


def assert_error(response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert not PATH_PATTERN.search(response.text)
    return body["error"]


# ----------------------------------------------------------------- discovery
def test_health_reports_all_six_tasks_available(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = schemas.HealthResponse.model_validate(response.json())
    assert body.status == "ok"
    assert [task.id for task in body.tasks] == TASK_IDS
    assert all(task.available for task in body.tasks)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_task_discovery_groups_the_six_serving_tasks(client: TestClient) -> None:
    body = schemas.TaskListResponse.model_validate(client.get("/api/tasks").json())
    assert [task.id for task in body.tasks] == TASK_IDS
    families = {family.id: family.task_ids for family in body.families}
    assert families == {
        "legacy": ["legacy-diabetes", "legacy-heart", "legacy-kidney"],
        "brfss": ["brfss-diabetes", "brfss-heart", "brfss-kidney"],
    }
    assert "Not a clinical diagnosis" in body.disclaimer
    by_id = {task.id: task for task in body.tasks}
    assert by_id["legacy-heart"].feature_count == 14
    assert [entry.class_id for entry in by_id["legacy-heart"].classes] == [0, 1, 2, 3, 4]
    assert by_id["legacy-kidney"].feature_count == 27
    assert all(by_id[task_id].feature_count == 15 for task_id in BRFSS_TASK_IDS)
    assert all(by_id[task_id].uses_decision_threshold for task_id in BRFSS_TASK_IDS)
    assert not any(by_id[task_id].uses_decision_threshold for task_id in TASK_IDS if task_id.startswith("legacy-"))
    assert not any("liver" in task_id or "parkinson" in task_id or "anemia" in task_id for task_id in by_id)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_schema_follows_the_saved_feature_order(client: TestClient, task_id: str) -> None:
    saved = json.loads((MODELS / TASKS[task_id].dataset_name / "feature_schema.json").read_text(encoding="utf-8"))
    response = client.get(f"/api/tasks/{task_id}/schema")
    assert response.status_code == 200
    body = schemas.SchemaResponse.model_validate(response.json())
    assert [feature.name for feature in body.features] == saved["feature_columns"]
    assert [feature.position for feature in body.features] == list(range(1, len(saved["feature_columns"]) + 1))
    assert body.feature_count == len(saved["feature_columns"])
    grouped = [name for group in body.groups for name in group.feature_names]
    assert sorted(grouped) == sorted(saved["feature_columns"])
    assert {excluded.name for excluded in body.excluded_columns} == set(saved.get("dropped_columns", []))
    for feature in body.features:
        assert feature.label and feature.description
        assert (feature.kind == "choice") == bool(feature.options)
    assert body.samples and all(sample.origin in {"repository", "synthetic"} for sample in body.samples)


def test_schema_preserves_prepared_brfss_semantics(client: TestClient) -> None:
    features = {f["name"]: f for f in client.get("/api/tasks/brfss-diabetes/schema").json()["features"]}
    assert (features["_AGE80"]["minimum"], features["_AGE80"]["maximum"]) == (18, 80)
    assert features["_BMI5"]["maximum"] < 100 and features["_BMI5"]["integer"] is False
    assert features["PHYSHLTH"]["minimum"] == 0
    assert features["PERSDOC3"]["caution"]
    assert {option["value"] for option in features["CHECKUP1"]["options"]} == {1, 2, 3, 4, 8}


def test_legacy_kidney_schema_excludes_the_target_proxy(client: TestClient) -> None:
    body = client.get("/api/tasks/legacy-kidney/schema").json()
    assert "affected" not in [feature["name"] for feature in body["features"]]
    assert "affected" in [excluded["name"] for excluded in body["excluded_columns"]]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_metadata_describes_the_serving_artifact(client: TestClient, task_id: str) -> None:
    task = TASKS[task_id]
    response = client.get(f"/api/tasks/{task_id}/metadata")
    assert response.status_code == 200
    body = schemas.MetadataResponse.model_validate(response.json())
    serving_file = "selected_pipeline.joblib" if task_id.startswith("brfss-") else "logistic_pipeline.joblib"
    assert body.model.artifact_name == serving_file
    assert re.fullmatch(r"[0-9a-f]{64}", body.model.artifact_sha256)
    assert body.model.feature_count == len(task.features)
    assert body.evaluation is not None and [split.split for split in body.evaluation.splits] == ["validation", "test"]
    assert body.dataset.class_distribution
    assert body.limitations
    assert "candidate" in body.model.status_note.lower() or "serving" in body.model.status_note.lower()
    assert not PATH_PATTERN.search(response.text)


@pytest.mark.parametrize("task_id", BRFSS_TASK_IDS)
def test_brfss_metadata_reports_the_validation_selected_threshold(client: TestClient, task_id: str) -> None:
    body = schemas.MetadataResponse.model_validate(client.get(f"/api/tasks/{task_id}/metadata").json())
    config = json.loads((MODELS / TASKS[task_id].dataset_name / "train_config.json").read_text(encoding="utf-8"))
    saved_threshold = config["decision_thresholds"]["selected"]["threshold"]
    assert body.threshold_policy.kind == "validation_selected"
    assert body.threshold_policy.value == saved_threshold == BRFSS_THRESHOLDS[task_id]
    assert body.threshold_policy.positive_class == 1
    assert all(alternate.served is False for alternate in body.threshold_policy.alternates)
    assert body.evaluation is not None and body.evaluation.serving_rule.threshold == saved_threshold


@pytest.mark.parametrize("task_id", ["legacy-diabetes", "legacy-heart", "legacy-kidney"])
def test_legacy_metadata_uses_the_pipeline_default_rule(client: TestClient, task_id: str) -> None:
    body = schemas.MetadataResponse.model_validate(client.get(f"/api/tasks/{task_id}/metadata").json())
    assert body.threshold_policy.kind == "pipeline_default"
    assert body.threshold_policy.value is None


def test_kidney_and_heart_limitations_are_stated(client: TestClient) -> None:
    kidney = " ".join(client.get("/api/tasks/legacy-kidney/metadata").json()["limitations"]).lower()
    heart = " ".join(client.get("/api/tasks/legacy-heart/metadata").json()["limitations"]).lower()
    assert "perfect" in kidney and "clinical" in kidney
    assert "class 4" in heart and "minority" in heart


@pytest.mark.parametrize("path", ["schema", "metadata"])
def test_unknown_task_is_not_found(client: TestClient, path: str) -> None:
    assert_error(client.get(f"/api/tasks/not-a-task/{path}"), 404, "unknown_task")


def test_public_benchmark_tasks_are_not_served(client: TestClient) -> None:
    for task_id in ("liver", "parkinsons", "breast", "nhanes_anemia", "brfss_diabetes"):
        assert_error(client.get(f"/api/tasks/{task_id}/schema"), 404, "unknown_task")
        assert_error(post_predict(client, task_id, {}), 404, "unknown_task")


def test_unknown_routes_and_methods_return_structured_errors(client: TestClient, tmp_path: Path) -> None:
    assert_error(client.get("/api/does-not-exist"), 404, "not_found")
    assert_error(client.delete("/api/predict"), 405, "method_not_allowed")
    assert_error(client.get("/api/predict"), 405, "method_not_allowed")
    (tmp_path / "index.html").write_text("<!doctype html><title>built</title>", encoding="utf-8")
    served = TestClient(create_app(static_dir=tmp_path, warm_up=False), base_url="http://localhost")
    assert_error(served.get("/api/does-not-exist"), 404, "not_found")
    # The static mount must not shadow API routes: wrong methods stay 405 once the frontend is built.
    assert_error(served.get("/api/predict"), 405, "method_not_allowed")
    assert_error(served.delete("/api/predict"), 405, "method_not_allowed")
    assert served.get("/api/health").status_code == 200
    assert "built" in served.get("/").text
    assert "built" in served.get("/index.html").text


# ------------------------------------------------------------------ inference
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_sample_inputs_reproduce_recorded_predictions(client: TestClient, task_id: str) -> None:
    response = post_predict(client, task_id, sample_features(client, task_id))
    assert response.status_code == 200, response.text
    body = schemas.PredictResponse.model_validate(response.json())
    # The first sample of every task is the one recorded in tests/test_serving_compatibility.py.
    expected_class, expected_probabilities = RECORDED[task_id]
    assert body.prediction.class_id == expected_class
    assert [entry.class_id for entry in body.probabilities] == list(range(len(expected_probabilities)))
    for entry, expected in zip(body.probabilities, expected_probabilities):
        assert math.isclose(entry.probability, expected, rel_tol=1e-10, abs_tol=1e-12)
    assert math.isclose(sum(entry.probability for entry in body.probabilities), 1.0, rel_tol=1e-9)
    assert body.task.id == task_id
    assert "Not a clinical diagnosis" in body.disclaimer
    assert not PATH_PATTERN.search(response.text)
    assert "artifact_paths" not in response.text


@pytest.mark.parametrize(
    ("task_id", "file_name"),
    [
        ("legacy-diabetes", "diabetes_sample.json"),
        ("legacy-heart", "heart_sample.json"),
        ("legacy-kidney", "kidney_sample.json"),
    ],
)
def test_legacy_results_match_the_existing_inference_function(client: TestClient, task_id: str, file_name: str) -> None:
    record = json.loads((SAMPLES / file_name).read_text(encoding="utf-8"))
    direct = run_prediction(TASKS[task_id].dataset_name, record, models_dir=MODELS, data_dir=ROOT / "data" / "processed")
    expected = direct["results"][0]
    body = post_predict(client, task_id, record).json()
    assert body["prediction"]["class_id"] == expected["predicted_class"]
    assert body["prediction"]["label"] == expected["predicted_class_label"]
    assert body["threshold"] is None
    for entry in body["probabilities"]:
        assert entry["probability"] == expected["class_probabilities"][str(entry["class_id"])]
    assert body["model"]["pipeline_type"] == direct["pipeline_type"]


@pytest.mark.parametrize("task_id", BRFSS_TASK_IDS)
@pytest.mark.parametrize("sample_index", [0, 1])
def test_brfss_results_match_the_existing_inference_function(client: TestClient, task_id: str, sample_index: int) -> None:
    record = sample_features(client, task_id, sample_index)
    direct = run_prediction(
        TASKS[task_id].dataset_name, record, models_dir=MODELS, data_dir=ROOT / "data" / "processed"
    )["results"][0]
    body = post_predict(client, task_id, record).json()
    assert body["prediction"]["class_id"] == direct["predicted_class"]
    assert body["threshold"]["value"] == direct["decision_threshold"] == BRFSS_THRESHOLDS[task_id]
    for entry in body["probabilities"]:
        assert entry["probability"] == direct["class_probabilities"][str(entry["class_id"])]


@pytest.mark.parametrize("task_id", BRFSS_TASK_IDS)
def test_brfss_class_follows_the_selected_threshold_not_one_half(client: TestClient, task_id: str) -> None:
    base = sample_features(client, task_id, 0)
    for age, general_health in ((30, 1), (45, 2), (55, 4), (65, 4), (75, 5)):
        record = {**base, "_AGE80": age, "GENHLTH": general_health, "_BMI5": 31.0}
        body = post_predict(client, task_id, record).json()
        threshold = body["threshold"]
        assert threshold["value"] == BRFSS_THRESHOLDS[task_id]
        assert threshold["positive_class"] == 1
        assert threshold["meets_threshold"] == (threshold["positive_probability"] >= threshold["value"])
        assert body["prediction"]["class_id"] == int(threshold["meets_threshold"])


def test_brfss_class_one_can_be_predicted_below_probability_one_half(client: TestClient) -> None:
    record = {**sample_features(client, "brfss-diabetes", 0), "_AGE80": 55, "GENHLTH": 4, "_BMI5": 31.0}
    body = post_predict(client, "brfss-diabetes", record).json()
    probability = body["threshold"]["positive_probability"]
    assert BRFSS_THRESHOLDS["brfss-diabetes"] <= probability < 0.5
    assert body["prediction"]["class_id"] == 1
    assert body["prediction"]["label"] == "self-reported diabetes"


def test_result_wording_avoids_definitive_clinical_claims(client: TestClient) -> None:
    for task_id in TASK_IDS:
        text = post_predict(client, task_id, sample_features(client, task_id)).text.lower()
        assert "healthy" not in text and "diseased" not in text
        assert "clinical risk" not in text.replace("not clinical risk", "").replace("not a clinical risk", "")


def test_heart_baseline_warning_is_reported_once(client: TestClient) -> None:
    warnings = post_predict(client, "legacy-heart", sample_features(client, "legacy-heart")).json()["warnings"]
    model_warnings = [warning for warning in warnings if warning["scope"] == "model"]
    assert len(model_warnings) == 1 and model_warnings[0]["code"] == "model_limitation"
    assert len({warning["message"] for warning in warnings}) == len(warnings)


def test_missing_values_are_allowed_and_reported(client: TestClient) -> None:
    record = {**sample_features(client, "brfss-heart"), "GENHLTH": None, "_BMI5": None}
    response = post_predict(client, "brfss-heart", record)
    assert response.status_code == 200
    warnings = response.json()["warnings"]
    assert {warning["field"] for warning in warnings if warning["code"] == "missing_value"} == {"GENHLTH", "_BMI5"}
    assert all(warning["scope"] == "input" and warning["severity"] == "info" for warning in warnings)


def test_legacy_out_of_range_values_warn_but_are_accepted(client: TestClient) -> None:
    record = {**sample_features(client, "legacy-diabetes"), "Glucose": 5000}
    response = post_predict(client, "legacy-diabetes", record)
    assert response.status_code == 200
    assert any(warning["field"] == "Glucose" and warning["severity"] == "warning" for warning in response.json()["warnings"])


# ----------------------------------------------------------- invalid inputs
def test_unknown_feature_is_rejected(client: TestClient) -> None:
    error = assert_error(post_predict(client, "brfss-diabetes", {**sample_features(client, "brfss-diabetes"), "bogus": 1}), 422, "validation_error")
    assert [(field["field"], field["code"]) for field in error["fields"]] == [("bogus", "unknown_feature")]


def test_missing_features_are_reported_by_name(client: TestClient) -> None:
    record = sample_features(client, "brfss-diabetes")
    del record["_AGE80"]
    del record["INCOME3"]
    error = assert_error(post_predict(client, "brfss-diabetes", record), 422, "validation_error")
    assert {(field["field"], field["code"]) for field in error["fields"]} == {
        ("_AGE80", "missing_feature"),
        ("INCOME3", "missing_feature"),
    }


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("_AGE80", 17, "out_of_range"),
        ("_AGE80", 81, "out_of_range"),
        ("_AGE80", 50.5, "non_integer"),
        ("PHYSHLTH", 31, "out_of_range"),
        ("PHYSHLTH", 88, "out_of_range"),
        ("_BMI5", 2600, "out_of_range"),
        ("GENHLTH", 9, "invalid_choice"),
        ("GENHLTH", 2.5, "invalid_choice"),
        ("CHECKUP1", 5, "invalid_choice"),
    ],
)
def test_brfss_values_outside_prepared_ranges_are_rejected(client: TestClient, field: str, value: Any, code: str) -> None:
    record = {**sample_features(client, "brfss-kidney"), field: value}
    error = assert_error(post_predict(client, "brfss-kidney", record), 422, "validation_error")
    assert [(item["field"], item["code"]) for item in error["fields"]] == [(field, code)]


@pytest.mark.parametrize("value", ["50", True, [1], {"a": 1}])
def test_non_numeric_values_are_rejected_before_inference(client: TestClient, value: Any) -> None:
    record = {**sample_features(client, "brfss-diabetes"), "_AGE80": value}
    error = assert_error(post_predict(client, "brfss-diabetes", record), 422, "validation_error")
    assert error["fields"][0]["field"] == "_AGE80"


def test_non_finite_values_are_rejected(client: TestClient) -> None:
    body = json.dumps({"task_id": "legacy-diabetes", "features": {"Glucose": 1}}).replace("1}", "NaN}")
    response = client.post("/api/predict", content=body, headers={"content-type": "application/json"})
    error = assert_error(response, 422, "validation_error")
    assert error["fields"][0]["field"] == "Glucose"


def test_legacy_encoded_choices_are_validated(client: TestClient) -> None:
    record = {**sample_features(client, "legacy-kidney"), "sg": 99}
    error = assert_error(post_predict(client, "legacy-kidney", record), 422, "validation_error")
    assert [(item["field"], item["code"]) for item in error["fields"]] == [("sg", "invalid_choice")]


def test_malformed_requests_are_rejected_without_echoing_input(client: TestClient) -> None:
    secret = "marker-7654321"
    cases = [
        {"features": {"Glucose": 1}},
        {"task_id": "legacy-diabetes", "features": [1, 2]},
        {"task_id": "legacy-diabetes", "features": {}, "extra": secret},
        {"task_id": "legacy-diabetes", "features": {"Glucose": secret}},
    ]
    for payload in cases:
        response = client.post("/api/predict", json=payload)
        assert_error(response, 422, "validation_error")
        assert secret not in response.text
    response = client.post("/api/predict", content=b"{not json " + secret.encode(), headers={"content-type": "application/json"})
    assert_error(response, 422, "validation_error")
    assert secret not in response.text


def test_oversized_and_unsized_bodies_are_refused(client: TestClient) -> None:
    padding = "a" * (MAX_BODY_BYTES + 10)
    response = client.post("/api/predict", content=json.dumps({"task_id": "x", "features": {}, "pad": padding}))
    assert_error(response, 413, "payload_too_large")
    response = client.post("/api/predict", content=iter([b'{"task_id": "x", "features": {}}']))
    assert_error(response, 411, "length_required")


# ----------------------------------------------------------- artifact failures
def test_missing_artifacts_are_reported_without_paths(tmp_path: Path) -> None:
    broken = TestClient(create_app(models_dir=tmp_path, warm_up=False), base_url="http://localhost")
    health = broken.get("/api/health").json()
    assert health["status"] == "degraded"
    assert {task["reason"] for task in health["tasks"]} == {"missing_artifact"}
    tasks = broken.get("/api/tasks").json()["tasks"]
    assert all(not task["available"] and task["unavailable_reason"] == "missing_artifact" for task in tasks)
    for response in (
        broken.get("/api/tasks/legacy-diabetes/schema"),
        broken.get("/api/tasks/legacy-diabetes/metadata"),
        post_predict(broken, "legacy-diabetes", json.loads((SAMPLES / "diabetes_sample.json").read_text(encoding="utf-8"))),
    ):
        assert_error(response, 503, "missing_artifact")
        assert str(tmp_path) not in response.text


def test_a_schema_that_disagrees_with_the_form_definition_blocks_inference(tmp_path: Path) -> None:
    shutil.copytree(MODELS / "diabetes", tmp_path / "diabetes")
    schema_path = tmp_path / "diabetes" / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["feature_columns"] = list(reversed(schema["feature_columns"]))
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    broken = TestClient(create_app(models_dir=tmp_path, warm_up=False), base_url="http://localhost")
    assert {task["id"]: task["reason"] for task in broken.get("/api/health").json()["tasks"]}["legacy-diabetes"] == "schema_mismatch"
    record = json.loads((SAMPLES / "diabetes_sample.json").read_text(encoding="utf-8"))
    assert_error(post_predict(broken, "legacy-diabetes", record), 503, "schema_mismatch")


def test_artifact_removed_after_startup_is_reported_as_missing(tmp_path: Path) -> None:
    shutil.copytree(MODELS / "diabetes", tmp_path / "diabetes")
    app = create_app(models_dir=tmp_path, warm_up=False)
    scoped = TestClient(app, base_url="http://localhost")
    record = json.loads((SAMPLES / "diabetes_sample.json").read_text(encoding="utf-8"))
    assert post_predict(scoped, "legacy-diabetes", record).status_code == 200
    (tmp_path / "diabetes" / "logistic_pipeline.joblib").unlink()
    assert_error(post_predict(scoped, "legacy-diabetes", record), 503, "missing_artifact")


# --------------------------------------------------------- error handling
def test_unexpected_errors_are_sanitized_and_inputs_are_not_logged(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_value = 4242.4242

    def explode(*_: Any, **__: Any) -> None:
        raise RuntimeError(f"C:\\secret\\place\\model.py failed for {secret_value}")

    monkeypatch.setattr(client.app.state.service, "predict", explode)
    monkeypatch.setattr(client.app.state.service, "list_tasks", explode)
    safe_client = TestClient(client.app, base_url="http://localhost", raise_server_exceptions=False)
    with caplog.at_level(logging.DEBUG):
        predicted = safe_client.post(
            "/api/predict", json={"task_id": "legacy-diabetes", "features": {"Glucose": secret_value}}
        )
        listed = safe_client.get("/api/tasks")
    assert_error(predicted, 500, "internal_error")
    assert_error(listed, 500, "internal_error")
    for response in (predicted, listed):
        assert "secret" not in response.text and str(secret_value) not in response.text
    assert str(secret_value) not in caplog.text and "secret" not in caplog.text


def test_failed_validation_and_success_do_not_log_submitted_values(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    record = {**sample_features(client, "legacy-diabetes"), "Glucose": 731.5}
    with caplog.at_level(logging.DEBUG):
        post_predict(client, "legacy-diabetes", record)
        post_predict(client, "legacy-diabetes", {**record, "unknown": 731.5})
    assert "731.5" not in caplog.text


# ------------------------------------------------------------------ security
def test_unlisted_host_headers_are_refused(client: TestClient) -> None:
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/health", headers={"host": "127.0.0.1:8000"}).status_code == 200


def test_cross_origin_access_is_not_enabled(client: TestClient) -> None:
    response = client.get("/api/health", headers={"origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers
    preflight = client.options(
        "/api/predict",
        headers={"origin": "http://evil.example", "access-control-request-method": "POST"},
    )
    assert "access-control-allow-origin" not in preflight.headers
    assert preflight.status_code in {400, 405}


def test_runner_binds_to_localhost_and_disables_access_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(runner.uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    runner.main(["--no-warmup"])
    assert captured["host"] == "127.0.0.1" and captured["port"] == 8000 and captured["access_log"] is False


def test_openapi_describes_exactly_the_documented_endpoints(client: TestClient) -> None:
    paths = client.get("/api/openapi.json").json()["paths"]
    assert set(paths) == {
        "/api/health",
        "/api/tasks",
        "/api/tasks/{task_id}/schema",
        "/api/tasks/{task_id}/metadata",
        "/api/predict",
    }
    assert set(paths["/api/predict"]) == {"post"}


# ------------------------------------------------------------ static assets
def test_missing_frontend_build_shows_a_helpful_page(tmp_path: Path) -> None:
    app = create_app(static_dir=tmp_path / "missing", warm_up=False)
    response = TestClient(app, base_url="http://localhost").get("/")
    assert response.status_code == 200
    assert "has not been built" in response.text and "/api/health" in response.text
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_built_frontend_is_served_with_a_strict_content_security_policy(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>built</title>", encoding="utf-8")
    response = TestClient(create_app(static_dir=tmp_path, warm_up=False), base_url="http://localhost").get("/")
    assert response.status_code == 200 and "built" in response.text
    policy = response.headers["content-security-policy"]
    assert "script-src 'self'" in policy and "frame-ancestors 'none'" in policy and "connect-src 'self'" in policy
    assert "unsafe-eval" not in policy


# --------------------------------------------------- command-line parity
@pytest.mark.parametrize("task_id", ["legacy-heart", "brfss-diabetes"])
def test_api_matches_the_command_line_interface(client: TestClient, tmp_path: Path, task_id: str) -> None:
    record = sample_features(client, task_id)
    input_file = tmp_path / "record.json"
    input_file.write_text(json.dumps(record), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "src.inference.predict", "--dataset", TASKS[task_id].dataset_name, "--input-file", str(input_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=240,
    )
    expected = json.loads(completed.stdout)["results"][0]
    body = post_predict(client, task_id, record).json()
    assert body["prediction"]["class_id"] == expected["predicted_class"]
    assert body["prediction"]["label"] == expected["predicted_class_label"]
    assert {str(entry["class_id"]): entry["probability"] for entry in body["probabilities"]} == expected["class_probabilities"]
    assert (body["threshold"] or {}).get("value") == expected.get("decision_threshold")
