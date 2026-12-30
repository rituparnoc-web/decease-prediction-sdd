import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.training.compare_models import (
    MODEL_NAMES,
    TaskSplits,
    _build_candidate,
    _feature_types,
    _load_task_splits,
    _select_winner,
    _top_validation_models,
    build_markdown_report,
    build_comparison_chart,
    compare_one_dataset,
)
from src.training.logistic_baseline import TrainingSettings
from src.file_utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"


@pytest.mark.parametrize(
    ("saved_hash", "expected_match"),
    [("stale-input-hash", False), (None, None)],
)
def test_legacy_input_hash_state_and_repeatable_split(
    tmp_path: Path, saved_hash: str | None, expected_match: bool | None
) -> None:
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    model_config_dir = models_dir / "diabetes"
    model_config_dir.mkdir(parents=True)

    rng = np.random.default_rng(17)
    frame = pd.DataFrame(
        {
            "feature_a": rng.normal(size=120),
            "feature_b": rng.normal(size=120),
            "Outcome": np.tile([0, 1], 60),
        }
    )
    frame.to_csv(data_dir / "diabetes_encoded.csv", index=False)
    settings = TrainingSettings(c_grid=(0.1, 1.0), cv_max_folds=3)
    config = {
        "settings": {**settings.__dict__, "c_grid": list(settings.c_grid)},
        "input_sha256": saved_hash,
        "split_index_sha256": {"train": "old", "validation": "old", "test": "old"},
    }
    (model_config_dir / "train_config.json").write_text(json.dumps(config), encoding="utf-8")

    first = _load_task_splits("diabetes", data_dir, models_dir)
    second = _load_task_splits("diabetes", data_dir, models_dir)

    assert first.metadata["input_matches_saved_training_config"] is expected_match
    assert first.metadata["split_index_sha256"] == second.metadata["split_index_sha256"]
    assert len(first.X_train) + len(first.X_validation) + len(first.X_test) == len(frame)


def test_candidate_pipelines_fit_mixed_numeric_and_categorical_data() -> None:
    features = pd.DataFrame(
        {
            "age": np.tile(np.arange(10, dtype=float), 6),
            "sex": np.tile([0, 1], 30),
            "cp": np.tile(["typical", "atypical", "non-anginal"], 20),
        }
    )
    target = pd.Series(np.tile([0, 1], 30))

    assert set(MODEL_NAMES) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "linear_svm",
        "mlp",
    }
    for model_name in MODEL_NAMES:
        model, _ = _build_candidate("heart", model_name, features.columns.tolist(), target, 23)
        model.fit(features, target)
        assert model.predict(features.iloc[:4]).shape == (4,)


def test_model_winner_uses_validation_not_test_metrics() -> None:
    candidates = {
        "validation_winner": {
            "status": "completed",
            "metrics": {"validation": {"pr_auc": 0.71}, "test": {"pr_auc": 0.20}},
        },
        "test_only_winner": {
            "status": "completed",
            "metrics": {"validation": {"pr_auc": 0.70}, "test": {"pr_auc": 0.99}},
        },
        "failed": {"status": "failed", "metrics": {}},
    }

    assert _select_winner(candidates, "binary") == "validation_winner"
    assert _top_validation_models(candidates, "binary") == ["validation_winner"]


def test_candidate_test_evaluation_occurs_after_validation_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.training.compare_models as comparison

    frame = pd.DataFrame({"feature": [0, 1]})
    target = pd.Series([0, 1])
    splits = TaskSplits(
        dataset_name="diabetes",
        task_type="binary",
        X_train=frame,
        y_train=target,
        X_validation=frame,
        y_validation=target,
        X_test=frame,
        y_test=target,
        groups_train=None,
        groups_validation=None,
        groups_test=None,
        metadata={},
    )
    events: list[str] = []

    class Candidate:
        def __init__(self, name: str) -> None:
            self.name = name

    def fit_candidate(_dataset: str, model_name: str, _splits: TaskSplits):
        events.append(f"fit:{model_name}")
        return Candidate(model_name), {}, 0.01, []

    def evaluate_validation(model: Candidate, _splits: TaskSplits):
        events.append(f"validation:{model.name}")
        return {
            "validation": {"pr_auc": 0.8 if model.name == "second" else 0.7},
            "selected_threshold": 0.5,
        }

    def evaluate_test(model: Candidate, _splits: TaskSplits, _metrics: dict):
        events.append(f"test:{model.name}")
        return {"pr_auc": 0.1}

    select_winner = comparison._select_winner

    def select_and_record(models: dict, task_type: str):
        events.append("select")
        return select_winner(models, task_type)

    monkeypatch.setattr(comparison, "_load_task_splits", lambda *_args: splits)
    monkeypatch.setattr(comparison, "_candidate_names", lambda _name: ("first", "second"))
    monkeypatch.setattr(comparison, "_fit_candidate", fit_candidate)
    monkeypatch.setattr(comparison, "_evaluate_candidate_validation", evaluate_validation)
    monkeypatch.setattr(comparison, "_evaluate_candidate_test", evaluate_test)
    monkeypatch.setattr(comparison, "_select_winner", select_and_record)
    monkeypatch.setattr(comparison.joblib, "dump", lambda _model, path: path.write_bytes(b"candidate"))

    result = compare_one_dataset("diabetes", tmp_path, tmp_path, tmp_path / "candidates")

    selection_index = events.index("select")
    assert result["selected_model"] == "second"
    assert result["models"]["second"]["artifact_sha256"] == sha256_file(
        tmp_path / "candidates" / "diabetes" / "second.joblib"
    )
    assert all(event.startswith(("fit:", "validation:")) for event in events[:selection_index])
    assert all(event.startswith("test:") for event in events[selection_index + 1 : selection_index + 3])
    assert result["test_evaluation"].startswith("after validation-based model selection")


def test_tied_validation_leaders_are_reported() -> None:
    candidates = {
        name: {
            "status": "completed",
            "metrics": {"validation": {"pr_auc": 1.0}, "test": {"pr_auc": 1.0}},
        }
        for name in ("logistic_regression", "random_forest")
    }

    assert _top_validation_models(candidates, "binary") == ["logistic_regression", "random_forest"]


def test_markdown_report_formats_binary_accuracy_and_chart_link() -> None:
    task = {
        "dataset": "brfss_diabetes",
        "task_type": "binary",
        "selection_metric": "validation PR-AUC",
        "selected_model": "logistic_regression",
        "validation_tied_models": ["logistic_regression"],
        "primary_metric": "pr_auc",
        "metadata": {"input_matches_saved_training_config": True},
        "models": {
            "logistic_regression": {
                "status": "completed",
                "training_seconds": 1.0,
                "metrics": {
                    "validation": {"pr_auc": 0.4},
                    "test": {
                        "pr_auc": 0.39,
                        "at_selected_threshold": {"accuracy": 0.8},
                    },
                },
            }
        },
    }

    report = build_markdown_report([task], "../../reports/figures/public-disease-model-comparison.png")

    assert "| Logistic regression | completed | 0.4000 | 0.3900 | 0.8000 | 1.000 |" in report
    assert "../../reports/figures/public-disease-model-comparison.png" in report
    assert "| nan |" not in report


def test_missing_historical_input_hash_is_reported_as_unknown() -> None:
    task = {
        "dataset": "diabetes",
        "task_type": "binary",
        "selection_metric": "validation PR-AUC",
        "selected_model": None,
        "primary_metric": "pr_auc",
        "metadata": {
            "reference_train_config_present": True,
            "input_matches_saved_training_config": None,
        },
        "models": {},
    }

    report = build_markdown_report([task])

    assert "saved training config has no input hash" in report
    assert "equivalence" in report and "unverified" in report
    assert "current input differs" not in report


def test_comparison_report_records_runtime_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.compare_models as comparison

    monkeypatch.setattr(comparison, "compare_one_dataset", lambda *_args: {"task_type": "binary"})
    monkeypatch.setattr(comparison, "build_comparison_chart", lambda *_args: None)
    monkeypatch.setattr(comparison, "build_markdown_report", lambda *_args: "report")

    report = comparison.run_comparison(
        ["diabetes"],
        data_dir=tmp_path,
        models_dir=tmp_path,
        candidate_dir=tmp_path / "candidates",
        output_path=tmp_path / "comparison.json",
        markdown_path=tmp_path / "comparison.md",
        chart_path=tmp_path / "comparison.png",
    )

    versions = report["software_versions"]
    assert versions["python"]
    assert versions["numpy"] == np.__version__
    assert versions["pandas"] == pd.__version__
    assert versions["scikit_learn"] == comparison.sklearn.__version__
    assert versions["xgboost"] == comparison.xgboost.__version__
    assert versions["joblib"] == comparison.joblib.__version__


def test_xgboost_uses_negative_to_positive_weight_ratio() -> None:
    features = ["feature"]
    target = pd.Series([0] * 8 + [1] * 2)

    _model, parameters = _build_candidate("diabetes", "xgboost", features, target, 23)

    assert parameters["scale_pos_weight"] == 4.0


def test_comparison_chart_uses_binary_pr_auc_and_writes_file(tmp_path: Path) -> None:
    task = {
        "dataset": "brfss_diabetes",
        "task_type": "binary",
        "selected_model": "logistic_regression",
        "models": {
            "logistic_regression": {
                "status": "completed",
                "metrics": {
                    "validation": {"pr_auc": 0.3, "prevalence": 0.2},
                    "test": {"pr_auc": 0.28},
                },
            },
            "random_forest": {
                "status": "completed",
                "metrics": {
                    "validation": {"pr_auc": 0.4, "prevalence": 0.2},
                    "test": {"pr_auc": 0.35},
                },
            },
        },
    }
    output_path = tmp_path / "chart.png"

    build_comparison_chart([task], output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_prepared_public_disease_cohorts_have_expected_targets() -> None:
    liver = pd.read_csv(PROCESSED_DIR / "uci_liver.csv")
    parkinsons = pd.read_csv(PROCESSED_DIR / "uci_parkinsons.csv")
    breast = pd.read_csv(PROCESSED_DIR / "uci_breast.csv")
    anemia = pd.read_csv(PROCESSED_DIR / "nhanes_anemia.csv")

    assert len(liver) == 583
    assert liver["liver_disease"].value_counts().to_dict() == {1: 416, 0: 167}
    assert len(parkinsons) == 195
    assert parkinsons["status"].value_counts().to_dict() == {1: 147, 0: 48}
    assert parkinsons["subject_id"].nunique() == 32
    assert len(breast) == 569
    assert breast["malignant"].value_counts().to_dict() == {0: 357, 1: 212}
    assert len(anemia) == 5710
    assert anemia["anemia"].value_counts().to_dict() == {0: 5098, 1: 612}
    assert "LBXHGB" not in anemia.columns


def test_parkinsons_split_keeps_each_subject_in_one_partition(tmp_path: Path) -> None:
    splits = _load_task_splits("uci_parkinsons", PROCESSED_DIR, tmp_path)

    train_groups = set(splits.groups_train)
    validation_groups = set(splits.groups_validation)
    test_groups = set(splits.groups_test)

    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)
    assert "subject_id" not in splits.X_train.columns
    assert splits.metadata["split_strategy"] == "group-disjoint"
    assert splits.metadata["split_group_counts"]["train"] + splits.metadata["split_group_counts"]["validation"] + splits.metadata["split_group_counts"]["test"] == 32
    assert splits.metadata["reference_train_config_present"] is False


def test_anemia_schema_excludes_target_measurement_and_weight() -> None:
    splits = _load_task_splits("nhanes_anemia", PROCESSED_DIR, Path("models"))
    numeric_columns, categorical_columns = _feature_types(
        "nhanes_anemia",
        splits.X_train.columns.tolist(),
    )

    assert "LBXHGB" not in splits.X_train.columns
    assert "_SURVEY_WEIGHT" not in splits.X_train.columns
    assert set(categorical_columns) == {"RIAGENDR", "RIDRETH3"}
    assert "RIDAGEYR" in numeric_columns
    assert splits.task_type == "binary"