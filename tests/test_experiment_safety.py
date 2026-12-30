import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src.training.experiment_safety import (
    VersionedRun,
    contained_path,
    group_predictor_profiles,
    reserve_experiment_directory,
)
from src.training.logistic_baseline import (
    TrainingSettings,
    _split_train_validation_test,
)


def test_profile_groups_are_deterministic_and_split_disjoint() -> None:
    features = pd.DataFrame(
        {"number": [i for i in range(24) for _ in range(2)],
         "other": [None if i % 3 == 0 else i for i in range(24) for _ in range(2)]}
    )
    target = pd.Series([i % 2 for i in range(24) for _ in range(2)])
    groups = group_predictor_profiles(features, target)

    assert groups.equals(group_predictor_profiles(features.copy(), target.copy()))
    assert all(groups.iloc[i] == groups.iloc[i + 1] for i in range(0, len(groups), 2))
    splits = _split_train_validation_test(features, target, TrainingSettings(), groups=groups)
    partitions = [set(groups.loc[part.index]) for part in splits[:3]]
    assert all(partitions[i].isdisjoint(partitions[j]) for i in range(3) for j in range(i + 1, 3))
    for train, validation in StratifiedGroupKFold(n_splits=3).split(features, target, groups):
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[validation])


def test_profile_grouping_rejects_conflicting_or_missing_labels() -> None:
    features = pd.DataFrame({"value": [1, 1]})
    with pytest.raises(ValueError, match="conflicting"):
        group_predictor_profiles(features, pd.Series([0, 1]))
    with pytest.raises(ValueError, match="non-missing"):
        group_predictor_profiles(features, pd.Series([0, None]))
    with pytest.raises(ValueError, match="same ordered index"):
        group_predictor_profiles(features, pd.Series([0, 0], index=[1, 0]))


def test_experiment_reservation_refuses_reuse_and_unsafe_ids(tmp_path: Path) -> None:
    path = reserve_experiment_directory(tmp_path, "liver-v2_42")
    (path / "result.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        reserve_experiment_directory(tmp_path, "liver-v2_42")
    assert (path / "result.txt").read_text(encoding="utf-8") == "preserve"
    for experiment_id in ("../escape", "", "Uppercase", "a" * 65):
        with pytest.raises(ValueError, match="Experiment ID"):
            reserve_experiment_directory(tmp_path, experiment_id)


def test_versioned_run_records_inputs_outputs_and_failure(tmp_path: Path) -> None:
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source = source_dir / "source.csv"
    source.write_text("a\n1\n", encoding="utf-8")
    root = tmp_path / "experiments"
    root.mkdir()
    run = VersionedRun(
        root, "baseline-v1", "synthetic_test", "synthetic",
        {"source": source}, {"artifact": "result.txt"},
    )
    assert json.loads(run.planned_manifest.read_text())["execution_status"] == "planned"
    artifact = run.output_path("result.txt")
    artifact.write_text("result", encoding="utf-8")
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Input artifact changed"):
        run.verify_inputs_unchanged()
    failure = RuntimeError("input changed")
    run.finalize("failed", failure)
    final = json.loads(run.final_manifest.read_text())
    assert final["workflow_type"] == "synthetic_test"
    assert final["input_artifact_hashes"]["source"]
    assert final["output_artifact_hashes"]["result.txt"]
    assert final["failure_details"] == {"type": "RuntimeError", "message": "input changed"}
    assert final["field_status"]["split_strategy"] == "unknown"
    assert final["unknown_reasons"]["split_strategy"]
    with pytest.raises(FileExistsError):
        run.finalize("completed")


def test_versioned_run_rejects_output_under_protected_repository_paths(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1] / "models"
    source = tmp_path / "source"
    source.write_text("input", encoding="utf-8")
    with pytest.raises(ValueError, match="protected project artifacts"):
        VersionedRun(root, "safe-id", "test", None, {"source": source}, {})


def test_versioned_run_rejects_output_under_input_directories(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = source_dir / "prepared.csv"
    source.write_text("input", encoding="utf-8")
    with pytest.raises(ValueError, match="outside input artifact directories"):
        VersionedRun(
            source_dir, "safe-id", "test", None, {"source": source}, {},
        )
    assert not (source_dir / "safe-id").exists()


def test_versioned_run_rejects_output_inside_protected_model_root(tmp_path: Path) -> None:
    models_dir = tmp_path / "custom-models"
    dataset_dir = models_dir / "diabetes"
    dataset_dir.mkdir(parents=True)
    metrics = dataset_dir / "metrics.json"
    metrics.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="protected input directories"):
        VersionedRun(
            models_dir, "summary-v1", "metrics_summary", "diabetes",
            {"metrics": metrics}, {},
            protected_input_directories=[models_dir],
        )
    assert not (models_dir / "summary-v1").exists()


def test_contained_path_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    external = tmp_path / "outside"
    external.mkdir()
    link = root / "linked"
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable in this environment.")
    with pytest.raises(ValueError, match="inside"):
        contained_path(root, "linked/artifact.json")
