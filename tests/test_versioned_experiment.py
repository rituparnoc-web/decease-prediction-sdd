import argparse
import json
from pathlib import Path

import pytest

from src.file_utils import sha256_file
from src.training import run_experiment


def _args(tmp_path: Path, workflow: str = "train") -> argparse.Namespace:
    data = tmp_path / "input"
    data.mkdir()
    (data / "diabetes_encoded.csv").write_text("feature,Outcome\n1,0\n", encoding="utf-8")
    root = tmp_path / "experiments"
    root.mkdir()
    return argparse.Namespace(
        workflow=workflow, experiment_id="run-1", experiment_root=root,
        dataset="diabetes", data_dir=data, models_dir=tmp_path / "reference",
        random_state=42, max_iter=2000,
    )


def _fake_train(dataset_names, data_dir, models_dir, settings):
    output = models_dir / dataset_names[0]
    output.mkdir(parents=True)
    (output / "pipeline.joblib").write_bytes(b"synthetic model")
    (output / "train_config.json").write_text(json.dumps({
        "input_sha256": sha256_file(data_dir / "diabetes_encoded.csv"),
        "split_strategy": "stratified-row-wise", "split_index_sha256": {"train": "fingerprint"},
        "settings": {"random_state": settings.random_state}, "model_selection": {"metric": "f1"},
        "decision_thresholds": None,
    }), encoding="utf-8")
    (output / "feature_schema.json").write_text(json.dumps({
        "feature_columns": ["feature"], "dropped_columns": [],
    }), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps({"best_params": {"C": 1}}), encoding="utf-8")
    return {"results": []}


def test_training_reserves_outputs_and_records_manifests(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(run_experiment, "train_datasets", _fake_train)
    directory = run_experiment.run(args)
    planned = json.loads((directory / "manifest.planned.json").read_text())
    final = json.loads((directory / "manifest.final.json").read_text())
    assert planned["execution_status"] == "planned"
    assert final["execution_status"] == "completed"
    assert final["source_checksum"] is None and final["unknown_reasons"]["source_checksum"]
    assert final["prepared_input_checksum"] == sha256_file(args.data_dir / "diabetes_encoded.csv")
    assert final["feature_schema"] == ["feature"] and final["target_definition"]["column"] == "Outcome"
    assert final["dependency_versions"]["numpy"]
    assert final["python_version"] and final["execution_command"]
    assert final["output_artifact_hashes"]["models/diabetes/pipeline.joblib"] == sha256_file(directory / "models" / "diabetes" / "pipeline.joblib")
    assert "manifest.final.json" not in final["output_artifact_hashes"]
    assert "manifest.planned.json" not in final["output_artifact_hashes"]
    with pytest.raises(FileExistsError):
        run_experiment.run(args)
    assert (directory / "manifest.final.json").read_text() == json.dumps(final, indent=2, sort_keys=True) + "\n"


@pytest.mark.parametrize("experiment_id", ["../escape", "Upper", "", "nul", "com1", "a" * 65])
def test_invalid_ids_leave_no_directory(tmp_path, experiment_id):
    args = _args(tmp_path)
    args.experiment_id = experiment_id
    with pytest.raises(ValueError, match="Experiment ID"):
        run_experiment.run(args)
    assert list(args.experiment_root.iterdir()) == []


def test_output_containment_and_protected_root(tmp_path):
    args = _args(tmp_path)
    with pytest.raises(ValueError, match="inside"):
        run_experiment.contained_path(args.experiment_root, "../escape")
    with pytest.raises(ValueError, match="inside"):
        run_experiment.contained_path(args.experiment_root, str(tmp_path / "outside.txt"))
    args.experiment_root = args.data_dir
    with pytest.raises(ValueError, match="outside protected"):
        run_experiment.run(args)
    assert not (args.data_dir / "run-1").exists()


def test_missing_input_and_reference_fail_before_reservation(tmp_path):
    args = _args(tmp_path, "compare")
    with pytest.raises(FileNotFoundError, match="Reference training config"):
        run_experiment.run(args)
    assert list(args.experiment_root.iterdir()) == []
    (args.data_dir / "diabetes_encoded.csv").unlink()
    with pytest.raises(FileNotFoundError, match="Prepared input"):
        run_experiment.run(args)
    assert list(args.experiment_root.iterdir()) == []


def test_failure_records_error_and_partial_artifacts(tmp_path, monkeypatch):
    args = _args(tmp_path)
    def fail(_datasets, _data, output, _settings):
        output.mkdir()
        (output / "partial.txt").write_text("partial")
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(run_experiment, "train_datasets", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        run_experiment.run(args)
    directory = args.experiment_root / args.experiment_id
    manifest = json.loads((directory / "manifest.final.json").read_text())
    assert manifest["execution_status"] == "failed"
    assert manifest["failure_details"] == {"type": "RuntimeError", "message": "synthetic failure"}
    assert manifest["output_artifact_hashes"]["models/partial.txt"] == sha256_file(directory / "models" / "partial.txt")


@pytest.mark.parametrize("candidate_success", [True, False])
def test_comparison_routes_outputs_and_reports_status(tmp_path, monkeypatch, candidate_success):
    import src.training.compare_models as comparison

    args = _args(tmp_path, "compare")
    config_dir = args.models_dir / args.dataset
    config_dir.mkdir(parents=True)
    (config_dir / "train_config.json").write_text("{}")
    def compare(_names, data_dir, models_dir, candidate_dir, output_path, markdown_path, chart_path):
        assert models_dir == args.models_dir
        candidate_dir.mkdir()
        output_path.write_text("{}")
        markdown_path.write_text("report")
        chart_path.write_bytes(b"chart")
        return {"results": [{
            "metadata": {"input_sha256": sha256_file(data_dir / "diabetes_encoded.csv"),
                         "feature_columns": ["feature"], "dropped_columns": [],
                         "split_strategy": "stratified-row-wise", "split_index_sha256": {},
                         "settings": {"random_state": 42}},
            "models": {"logistic": (
                {"status": "completed", "test_status": "completed",
                 "parameters": {"C": 1}, "metrics": {"selected_threshold": 0.4}}
                if candidate_success else {"status": "failed", "error": "failed"}
            )},
            "selection_metric": "validation PR-AUC",
            "selected_model": "logistic" if candidate_success else None,
        }]}
    monkeypatch.setattr(comparison, "run_comparison", compare)
    if candidate_success:
        run_experiment.run(args)
    else:
        with pytest.raises(RuntimeError, match="candidates"):
            run_experiment.run(args)
    final = json.loads((args.experiment_root / args.experiment_id / "manifest.final.json").read_text())
    assert final["execution_status"] == ("completed" if candidate_success else "failed")
    if candidate_success:
        assert final["classification_threshold"] == {"logistic": 0.4}
    assert set(final["output_artifact_hashes"]) >= {"comparison.json", "comparison.md", "comparison.png"}
    assert (config_dir / "train_config.json").read_text() == "{}"


def test_legacy_cli_defaults_and_unsafe_new_override(monkeypatch, capsys):
    import sys
    from src.training import compare_models, train_logistic

    monkeypatch.setattr(sys, "argv", ["train_logistic"])
    assert train_logistic.parse_args().models_dir == "models"
    monkeypatch.setattr(sys, "argv", ["compare_models"])
    legacy = compare_models.parse_args()
    assert legacy.candidate_dir == "models/comparison_candidates"
    assert legacy.output == "reports/model-comparison.json"
    monkeypatch.setattr(sys, "argv", [
        "run_experiment", "train", "--dataset", "diabetes",
        "--experiment-id", "test", "--experiment-root", "experiments",
        "--models-dir", "models",
    ])
    with pytest.raises(SystemExit) as error:
        run_experiment.main()
    assert error.value.code == 2
    assert "--models-dir is only a comparison input" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [
        "run_experiment", "compare", "--dataset", "diabetes",
        "--experiment-id", "test", "--experiment-root", "experiments",
        "--random-state", "42",
    ])
    with pytest.raises(SystemExit) as error:
        run_experiment.main()
    assert error.value.code == 2
    assert "Comparison settings come from reference configs" in capsys.readouterr().err
