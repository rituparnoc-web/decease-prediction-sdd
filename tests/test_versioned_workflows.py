import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import src.features.brfss_2024 as brfss_prep
import src.features.public_disease_benchmarks as public_prep
import src.training.compare_brfss_models as brfss_compare
import src.training.summarize_metrics as summarize
import src.training.validate_brfss_external as external
from src.features.brfss_2024 import BRFSS_INPUT_COLUMNS, BRFSS_TASKS
from src.training.config import BRFSS_DATASET_NAMES
from src.training.experiment_safety import reserve_experiment_directory
from src.training.summarize_metrics import build_summary


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "experiments"
    root.mkdir()
    return root


def _brfss_reference(tmp_path: Path) -> tuple[Path, Path, bytes]:
    models = tmp_path / "reference-models"
    data = tmp_path / "prepared"
    models.mkdir()
    data.mkdir()
    snapshots = {}
    for name in BRFSS_DATASET_NAMES:
        folder = models / name
        folder.mkdir()
        config = {
            "serving_pipeline_file": "selected_pipeline.joblib",
            "selected_model": "fixture",
            "decision_thresholds": {"selected": {"threshold": 0.31, "selection_rule": "saved"}},
        }
        schema = {"feature_columns": ["feature-a", "feature-b"]}
        for filename, payload in (
            ("train_config.json", config),
            ("feature_schema.json", schema),
            ("metrics.json", {"task_type": "binary"}),
        ):
            path = folder / filename
            path.write_text(json.dumps(payload), encoding="utf-8")
            snapshots[str(path)] = path.read_bytes()
        (folder / "selected_pipeline.joblib").write_bytes(b"frozen model " + name.encode())
        path = folder / "selected_pipeline.joblib"
        snapshots[str(path)] = path.read_bytes()
        (data / f"{name}.csv").write_text("feature-a,feature-b,target\n1,0,0\n", encoding="utf-8")
    source_dir = tmp_path / "source-data"
    source_dir.mkdir()
    source = source_dir / "brfss-source.parquet"
    source.write_bytes(b"source fixture")
    snapshots[str(source)] = source.read_bytes()
    return models, data, snapshots


def test_brfss_comparison_versions_all_outputs_and_preserves_reference(tmp_path, monkeypatch):
    models, data, snapshots = _brfss_reference(tmp_path)
    root = _root(tmp_path)
    args = argparse.Namespace(
        data_dir=str(data), models_dir=str(models),
        source_file=str(tmp_path / "source-data" / "brfss-source.parquet"),
        output="reports/brfss-model-comparison.json",
        markdown_output="docs/reports/brfss-model-comparison.md",
        experiment_id="brfss-safe-v1", experiment_root=root,
    )
    monkeypatch.setattr(brfss_compare, "parse_args", lambda: args)
    monkeypatch.setattr(brfss_compare, "_load_comparison_inputs", lambda _path: brfss_compare.BRFSSComparisonInputs(pd.DataFrame(), {}))
    monkeypatch.setattr(brfss_compare, "build_markdown_report", lambda _results: "safe report")

    def fake_compare(dataset, _data_dir, reference_dir, _source, _inputs, output_dir):
        assert reference_dir == models
        assert output_dir == root / args.experiment_id / "models"
        output = output_dir / dataset
        output.mkdir(parents=True)
        for filename in (
            "hist_gradient_boosting_candidate.joblib",
            "hist_gradient_boosting_access_candidate.joblib",
            "hist_gradient_boosting_survey_weighted_candidate.joblib",
            "calibrated_pipeline_candidate.joblib", "selected_pipeline.joblib",
            "metrics.json", "train_config.json", "feature_schema.json",
        ):
            (output / filename).write_text(dataset + filename, encoding="utf-8")
        return {
            "dataset": dataset, "selected_pipeline_path": str(output / "selected_pipeline.joblib"),
            "candidate_model_path": str(output / "hist_gradient_boosting_candidate.joblib"),
            "access_candidate_model_path": str(output / "hist_gradient_boosting_access_candidate.joblib"),
            "survey_weighted_candidate_model_path": str(output / "hist_gradient_boosting_survey_weighted_candidate.joblib"),
            "calibrated_candidate_model_path": str(output / "calibrated_pipeline_candidate.joblib"),
            "models": {},
        }

    monkeypatch.setattr(brfss_compare, "compare_dataset", fake_compare)
    brfss_compare.main()
    run_dir = root / args.experiment_id
    manifest = json.loads((run_dir / "manifest.final.json").read_text())
    assert manifest["workflow_type"] == "brfss_model_comparison"
    assert manifest["execution_status"] == "completed"
    assert manifest["calibration_configuration"]["method"] == "sigmoid"
    assert manifest["input_artifact_hashes"]["brfss_diabetes_train_config"]
    assert manifest["output_artifact_hashes"]["models/brfss_diabetes/calibrated_pipeline_candidate.joblib"]
    assert manifest["output_artifact_hashes"]["reports/brfss-model-comparison.json"]
    assert {path: Path(path).read_bytes() for path in snapshots} == snapshots
    with pytest.raises(FileExistsError):
        brfss_compare.main()


class _ProbabilityFixture:
    def predict_proba(self, frame):
        positive = np.linspace(0.1, 0.9, len(frame))
        return np.column_stack((1.0 - positive, positive))


def test_external_evaluation_uses_frozen_artifacts_and_versioned_reports(tmp_path, monkeypatch):
    source_dir = tmp_path / "external-data"
    source_dir.mkdir()
    source = source_dir / "external.parquet"
    rows = 20
    raw = pd.DataFrame({
        "_AGE80": np.arange(20, 40),
        "PHYSHLTH": np.arange(rows) % 31, "MENTHLTH": np.arange(rows) % 31,
        "_BMI5": np.full(rows, 2500), "GENHLTH": np.arange(rows) % 5 + 1,
        "EXERANY2": np.arange(rows) % 2 + 1, "_SMOKER3": np.arange(rows) % 4 + 1,
        "SEXVAR": np.arange(rows) % 2 + 1, "EDUCA": np.arange(rows) % 6 + 1,
        "INCOME3": np.arange(rows) % 11 + 1, "EMPLOY1": np.arange(rows) % 8 + 1,
        "_RACE": np.arange(rows) % 8 + 1, "PERSDOC3": np.arange(rows) % 3 + 1,
        "MEDCOST1": np.arange(rows) % 2 + 1, "CHECKUP1": np.arange(rows) % 4 + 1,
        "DIABETE4": np.where(np.arange(rows) % 2, 1, 3),
        "_MICHD": np.where(np.arange(rows) % 2, 1, 2),
        "CHCKDNY2": np.where(np.arange(rows) % 2, 1, 2),
        "_LLCPWT": np.arange(rows) + 1,
    }).loc[:, BRFSS_INPUT_COLUMNS]
    raw.to_parquet(source, index=False)
    models = tmp_path / "frozen"
    models.mkdir()
    snapshots = {}
    for name in BRFSS_DATASET_NAMES:
        folder = models / name
        folder.mkdir()
        config = {"serving_pipeline_file": "selected_pipeline.joblib",
                  "selected_model": "fixture",
                  "decision_thresholds": {"selected": {"threshold": 0.31, "selection_rule": "frozen"}}}
        schema = {"feature_columns": [
            "_AGE80", "PHYSHLTH", "MENTHLTH", "_BMI5", "GENHLTH", "EXERANY2",
            "_SMOKER3", "SEXVAR", "EDUCA", "INCOME3", "EMPLOY1", "_RACE",
            "PERSDOC3", "MEDCOST1", "CHECKUP1",
        ]}
        (folder / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
        (folder / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
        joblib.dump(_ProbabilityFixture(), folder / "selected_pipeline.joblib")
        for path in folder.iterdir():
            snapshots[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    root = _root(tmp_path)
    args = argparse.Namespace(
        source=str(source), models_dir=str(models),
        output="reports/brfss-2023-external-validation.json",
        markdown_output="docs/reports/brfss-2023-external-validation.md",
        experiment_id="external-safe-v1", experiment_root=root,
    )
    monkeypatch.setattr(external, "parse_args", lambda: args)
    external.main()
    run_dir = root / args.experiment_id
    report = json.loads((run_dir / "reports" / "brfss-2023-external-validation.json").read_text())
    planned = json.loads((run_dir / "manifest.planned.json").read_text())
    manifest = json.loads((run_dir / "manifest.final.json").read_text())
    assert manifest["execution_status"] == "completed"
    assert manifest["source_checksum"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["classification_threshold"] == {name: 0.31 for name in BRFSS_DATASET_NAMES}
    assert report["thresholds_or_models_retuned_on_external_year"] is False
    assert all(result["frozen_2024_threshold"] == 0.31 for result in report["results"].values())
    assert planned["classification_threshold"] == manifest["classification_threshold"]
    assert planned["evaluation_configuration"] == report["evaluation_configuration"]
    assert report["source_revision"] is None
    assert planned["source_revision"] is None
    assert planned["field_status"]["source_dataset_version"] == "unavailable"
    assert planned["unknown_reasons"]["source_dataset_version"]
    for name, result in report["results"].items():
        for field, role in (
            ("model_sha256", f"{name}_model"),
            ("train_config_sha256", f"{name}_config"),
            ("feature_schema_sha256", f"{name}_schema"),
        ):
            assert result[field] == planned["input_artifact_hashes"][role]
            assert result[field] == manifest["input_artifact_hashes"][role]
        assert result["feature_columns"] == planned["feature_schema"][name]
    assert report["source_sha256"] == planned["input_artifact_hashes"]["external_source"]
    assert set(manifest["output_artifact_hashes"]) == {
        "reports/brfss-2023-external-validation.json",
        "reports/brfss-2023-external-validation.md",
    }
    for relative_path, digest in manifest["output_artifact_hashes"].items():
        assert digest == hashlib.sha256((run_dir / relative_path).read_bytes()).hexdigest()
    assert {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in snapshots} == snapshots


def _external_fake_report(source: Path, models: Path) -> dict:
    results = {}
    for name in BRFSS_DATASET_NAMES:
        folder = models / name
        config = json.loads((folder / "train_config.json").read_text(encoding="utf-8"))
        schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        results[name] = {
            "model_file": config["serving_pipeline_file"],
            "model_family": config.get("selected_model"),
            "feature_columns": schema["feature_columns"],
            "frozen_2024_threshold": config["decision_thresholds"]["selected"]["threshold"],
            "model_sha256": digest(folder / config["serving_pipeline_file"]),
            "train_config_sha256": digest(folder / "train_config.json"),
            "feature_schema_sha256": digest(folder / "feature_schema.json"),
        }
    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_revision": None,
        "evaluation_configuration": {
            "training_year": 2024,
            "external_year": 2023,
            "thresholds_or_models_retuned_on_external_year": False,
            "metrics": ["ROC-AUC", "PR-AUC", "Brier", "F1", "precision", "recall", "calibration bins"],
            "weighting": ["unweighted", "survey-weighted using positive finite _LLCPWT"],
        },
        "results": results,
    }


@pytest.mark.parametrize("field", [
    "model_sha256", "train_config_sha256", "feature_schema_sha256",
    "source_sha256", "source_revision", "evaluation_configuration",
    "model_file", "model_family", "frozen_2024_threshold", "feature_columns",
])
@pytest.mark.parametrize("missing", [False, True])
def test_external_provenance_mismatch_or_missing_fails(tmp_path, monkeypatch, field, missing):
    models, _data, _snapshots = _brfss_reference(tmp_path)
    source = tmp_path / "source-data" / "brfss-source.parquet"
    root = _root(tmp_path)
    args = argparse.Namespace(
        source=str(source), models_dir=str(models),
        output="reports/brfss-2023-external-validation.json",
        markdown_output="docs/reports/brfss-2023-external-validation.md",
        experiment_id="invalid-provenance", experiment_root=root,
    )
    monkeypatch.setattr(external, "parse_args", lambda: args)

    def fake_evaluation(source_path, models_dir):
        report = _external_fake_report(source_path, models_dir)
        obj = report if field in {"source_sha256", "source_revision", "evaluation_configuration"} else report["results"]["brfss_diabetes"]
        if missing:
            del obj[field]
        else:
            obj[field] = "not-the-planned-value"
        return report

    monkeypatch.setattr(external, "validate_external_year", fake_evaluation)
    with pytest.raises(RuntimeError):
        external.main()
    run = root / args.experiment_id
    manifest = json.loads((run / "manifest.final.json").read_text())
    assert manifest["execution_status"] == "failed"
    assert manifest["failure_details"]["message"]
    assert not (run / "reports" / "brfss-2023-external-validation.json").exists()


@pytest.mark.parametrize("artifact", ["source", "model", "config", "schema"])
def test_external_input_change_is_recorded_as_failure(tmp_path, monkeypatch, artifact):
    models, _data, _snapshots = _brfss_reference(tmp_path)
    source = tmp_path / "source-data" / "brfss-source.parquet"
    root = _root(tmp_path)
    args = argparse.Namespace(
        source=str(source), models_dir=str(models),
        output="reports/brfss-2023-external-validation.json",
        markdown_output="docs/reports/brfss-2023-external-validation.md",
        experiment_id="changed-input", experiment_root=root,
    )
    monkeypatch.setattr(external, "parse_args", lambda: args)
    files = {
        "source": source,
        "model": models / "brfss_diabetes" / "selected_pipeline.joblib",
        "config": models / "brfss_diabetes" / "train_config.json",
        "schema": models / "brfss_diabetes" / "feature_schema.json",
    }

    def fake_evaluation(source_path, models_dir):
        report = _external_fake_report(source_path, models_dir)
        files[artifact].write_bytes(b"changed")
        return report

    monkeypatch.setattr(external, "validate_external_year", fake_evaluation)
    with pytest.raises(RuntimeError, match="Input artifact changed"):
        external.main()
    run = root / args.experiment_id
    manifest = json.loads((run / "manifest.final.json").read_text())
    assert manifest["execution_status"] == "failed"
    assert "Input artifact changed" in manifest["failure_details"]["message"]
    assert not (run / "reports" / "brfss-2023-external-validation.json").exists()


def test_external_revision_is_assigned_only_to_pinned_source_hash():
    assert external._source_revision(external.BRFSS_2023_SOURCE_SHA256) == external.BRFSS_2023_SOURCE_REVISION
    assert external._source_revision("0" * 64) is None


@pytest.mark.parametrize("missing", ["threshold", "model_family", "schema"])
def test_versioned_external_rejects_missing_frozen_metadata(tmp_path, monkeypatch, missing):
    models, _data, _snapshots = _brfss_reference(tmp_path)
    source = tmp_path / "source-data" / "brfss-source.parquet"
    root = _root(tmp_path)
    folder = models / "brfss_diabetes"
    config_path = folder / "train_config.json"
    schema_path = folder / "feature_schema.json"
    config = json.loads(config_path.read_text())
    if missing == "threshold":
        del config["decision_thresholds"]["selected"]["threshold"]
        config_path.write_text(json.dumps(config))
    elif missing == "model_family":
        del config["selected_model"]
        config_path.write_text(json.dumps(config))
    else:
        schema_path.write_text("{}")
    args = argparse.Namespace(
        source=str(source), models_dir=str(models),
        output="reports/brfss-2023-external-validation.json",
        markdown_output="docs/reports/brfss-2023-external-validation.md",
        experiment_id="missing-metadata", experiment_root=root,
    )
    monkeypatch.setattr(external, "parse_args", lambda: args)
    with pytest.raises(ValueError, match="missing"):
        external.main()
    assert not (root / args.experiment_id).exists()


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan")])
def test_versioned_external_rejects_invalid_frozen_threshold(tmp_path, monkeypatch, threshold):
    models, _data, _snapshots = _brfss_reference(tmp_path)
    source = tmp_path / "source-data" / "brfss-source.parquet"
    root = _root(tmp_path)
    config_path = models / "brfss_diabetes" / "train_config.json"
    config = json.loads(config_path.read_text())
    config["decision_thresholds"]["selected"]["threshold"] = threshold
    config_path.write_text(json.dumps(config))
    args = argparse.Namespace(
        source=str(source), models_dir=str(models),
        output="reports/brfss-2023-external-validation.json",
        markdown_output="docs/reports/brfss-2023-external-validation.md",
        experiment_id="invalid-threshold", experiment_root=root,
    )
    monkeypatch.setattr(external, "parse_args", lambda: args)
    with pytest.raises(ValueError, match="threshold is invalid"):
        external.main()
    assert not (root / args.experiment_id).exists()


def test_metrics_summary_uses_versioned_outputs_and_keeps_inputs_read_only(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "diabetes").mkdir(parents=True)
    metrics_path = models / "diabetes" / "metrics.json"
    metrics_path.write_text(json.dumps({
        "task_type": "binary", "rows_used": 20,
        "validation": {"f1": 0.7, "pr_auc": 0.8},
        "test": {"f1": 0.6, "pr_auc": 0.7},
    }), encoding="utf-8")
    original = metrics_path.read_bytes()
    root = _root(tmp_path)
    args = argparse.Namespace(
        models_dir=str(models), output="reports/training-metrics-summary.json",
        markdown_output="docs/reports/training-metrics-summary.md",
        experiment_id="metrics-safe-v1", experiment_root=root,
    )
    monkeypatch.setattr(summarize, "parse_args", lambda: args)
    summarize.main()
    run_dir = root / args.experiment_id
    manifest = json.loads((run_dir / "manifest.final.json").read_text())
    summary = json.loads((run_dir / "reports" / "training-metrics-summary.json").read_text())
    assert manifest["workflow_type"] == "training_metrics_summary"
    assert manifest["input_artifact_hashes"]["dataset_diabetes_metrics"]
    assert manifest["output_artifact_hashes"]["reports/training-metrics-summary.json"]
    assert summary["datasets"][0]["dataset"] == "diabetes"
    assert metrics_path.read_bytes() == original
    with pytest.raises(FileExistsError):
        summarize.main()


def test_metrics_summary_fails_actionably_without_metrics(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No dataset metrics.json"):
        build_summary(empty)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        build_summary(tmp_path / "missing")


def test_brfss_preparation_cli_routes_all_outputs_to_version(tmp_path, monkeypatch):
    source_dir = tmp_path / "source-data"
    source_dir.mkdir()
    source = source_dir / "source.parquet"
    frame = pd.DataFrame({
        "_AGE80": np.arange(18, 38), "PHYSHLTH": np.arange(20) % 31,
        "MENTHLTH": np.arange(20) % 31, "_BMI5": np.full(20, 2500),
        "GENHLTH": np.arange(20) % 5 + 1, "EXERANY2": np.arange(20) % 2 + 1,
        "_SMOKER3": np.arange(20) % 4 + 1, "SEXVAR": np.arange(20) % 2 + 1,
        "EDUCA": np.arange(20) % 6 + 1, "INCOME3": np.arange(20) % 11 + 1,
        "EMPLOY1": np.arange(20) % 8 + 1, "_RACE": np.arange(20) % 8 + 1,
        "PERSDOC3": np.arange(20) % 3 + 1, "MEDCOST1": np.arange(20) % 2 + 1,
        "CHECKUP1": np.arange(20) % 4 + 1,
        "DIABETE4": np.where(np.arange(20) % 2, 1, 3),
        "_MICHD": np.where(np.arange(20) % 2, 1, 2),
        "CHCKDNY2": np.where(np.arange(20) % 2, 1, 2), "_LLCPWT": np.arange(20) + 1,
    }).loc[:, BRFSS_INPUT_COLUMNS]
    frame.to_parquet(source, index=False)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(brfss_prep, "BRFSS_SOURCE_SHA256", source_hash)
    root = _root(tmp_path)
    args = argparse.Namespace(
        input=str(source), processed_dir="data/processed",
        report="docs/datasets/brfss-2024-eda.md", json_report="reports/brfss-2024-eda.json",
        figures_dir="reports/figures", experiment_id="prepare-brfss-v1", experiment_root=root,
    )
    monkeypatch.setattr(brfss_prep, "parse_args", lambda: args)
    brfss_prep.main()
    run_dir = root / args.experiment_id
    manifest = json.loads((run_dir / "manifest.final.json").read_text())
    assert manifest["execution_status"] == "completed"
    assert manifest["source_checksum"] == source_hash
    assert manifest["field_status"]["prepared_input_checksum"] == "not_applicable"
    assert len(list((run_dir / "processed").glob("*.csv"))) == 3
    assert (run_dir / "reports" / "figures" / "brfss_2024_target_counts.png").is_file()
    assert manifest["output_artifact_hashes"]["reports/brfss-2024-eda.json"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_public_preparation_cli_routes_outputs_and_records_source_hashes(tmp_path, monkeypatch):
    data_dir = tmp_path / "sources"
    data_dir.mkdir()
    source_names = {
        **{name: details["filename"] for name, details in public_prep.UCI_SOURCES.items()},
        **{name: details["filename"] for name, details in public_prep.NHANES_SOURCES.items()},
    }
    source_hashes = {}
    for key, filename in source_names.items():
        path = data_dir / filename
        path.write_bytes(f"synthetic {key}".encode())
        source_hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(public_prep, "prepare_uci_liver", lambda _p: pd.DataFrame({"value": [1], "liver_disease": [1]}))
    monkeypatch.setattr(public_prep, "prepare_uci_parkinsons", lambda _p: pd.DataFrame({"value": [1], "subject_id": ["s1"], "status": [1]}))
    monkeypatch.setattr(public_prep, "prepare_uci_breast", lambda _p: pd.DataFrame({"value": [1], "malignant": [1]}))
    monkeypatch.setattr(public_prep, "prepare_nhanes_anemia", lambda *_p: pd.DataFrame({"value": [1], "anemia": [1]}))
    root = _root(tmp_path)
    args = argparse.Namespace(
        data_dir=data_dir, output_dir=Path("data/processed"),
        manifest=Path("reports/public-disease-dataset-preparation.json"),
        experiment_id="prepare-public-v1", experiment_root=root,
    )
    monkeypatch.setattr(public_prep.argparse.ArgumentParser, "parse_args", lambda _self: args)
    public_prep.main()
    run_dir = root / args.experiment_id
    manifest = json.loads((run_dir / "manifest.final.json").read_text())
    provenance = json.loads((run_dir / "reports" / "public-disease-dataset-preparation.json").read_text())
    assert manifest["execution_status"] == "completed"
    assert manifest["source_checksum"] == source_hashes
    assert len(list((run_dir / "processed").glob("*.csv"))) == 4
    assert all(details["output_sha256"] for details in provenance["datasets"].values())
    assert manifest["output_artifact_hashes"]["processed/uci_liver.csv"]
    assert all(
        hashlib.sha256((data_dir / filename).read_bytes()).hexdigest() == source_hashes[key]
        for key, filename in source_names.items()
    )
