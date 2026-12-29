import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

import src.training.compare_brfss_models as brfss_comparison
from src.features.brfss_2024 import BRFSS_EXTENDED_FEATURES, prepare_brfss_cohorts
from src.inference.predict import _infer_feature_types, _resolve_model_path
from src.training.config import BRFSS_CATEGORICAL_FEATURES, BRFSS_DATASET_NAMES, DATASET_CONFIGS, LEGACY_DATASET_NAMES
from src.training.logistic_baseline import (
    TrainingSettings,
    _build_features_and_target,
    _build_pipeline,
    _select_brfss_thresholds,
)
from src.training.compare_brfss_models import (
    _bootstrap_test_intervals,
    _evaluate_survey_weighted_test,
    _evaluate_survey_weighted_validation,
    _test_subgroup_metrics,
)
from src.training.validate_brfss_external import evaluate_frozen_predictions


def test_brfss_targets_and_feature_recodes() -> None:
    raw_frame = pd.DataFrame(
        {
            "_AGE80": [44, 55, 66, 77, 33, 22],
            "PHYSHLTH": [88, 5, 77, 99, 0, 30],
            "MENTHLTH": [0, 88, 99, 12, 77, 1],
            "_BMI5": [2530, 3100, 2700, 99999, 1800, 2200],
            "GENHLTH": [2, 7, 3, 5, 9, 1],
            "EXERANY2": [1, 2, 7, 9, 1, 2],
            "_SMOKER3": [1, 2, 3, 4, 9, 1],
            "SEXVAR": [1, 2, 1, 2, 1, 2],
            "EDUCA": [6, 5, 9, 4, 3, 2],
            "INCOME3": [11, 10, 77, 99, 1, 2],
            "EMPLOY1": [1, 7, 9, 3, 4, 8],
            "_RACE": [1, 8, 9, 2, 3, 4],
            "PERSDOC3": [1, 2, 3, 7, 9, 1],
            "MEDCOST1": [1, 2, 7, 9, 1, 2],
            "CHECKUP1": [1, 2, 3, 4, 8, 9],
            "DIABETE4": [1, 3, 2, 4, 7, 9],
            "_MICHD": [1, 2, 1, np.nan, 2, 2],
            "CHCKDNY2": [1, 2, 7, 9, np.nan, 2],
            "_LLCPWT": [1, 2, 3, 4, 5, 6],
        }
    )

    features, cohorts = prepare_brfss_cohorts(raw_frame)

    assert len(cohorts["brfss_diabetes"]) == 2
    assert cohorts["brfss_diabetes"]["target"].tolist() == [1, 0]
    assert len(cohorts["brfss_heart"]) == 5
    assert cohorts["brfss_heart"]["target"].tolist() == [1, 0, 1, 0, 0]
    assert len(cohorts["brfss_kidney"]) == 3
    assert cohorts["brfss_kidney"]["target"].tolist() == [1, 0, 0]

    assert features.loc[0, "PHYSHLTH"] == 0
    assert features.loc[0, "_BMI5"] == 25.3
    assert pd.isna(features.loc[2, "MENTHLTH"])
    assert pd.isna(features.loc[1, "GENHLTH"])
    assert pd.isna(features.loc[4, "_SMOKER3"])
    assert pd.isna(features.loc[2, "_RACE"])
    assert "PERSDOC3" not in features.columns
    extended_features, extended_cohorts = prepare_brfss_cohorts(
        raw_frame,
        feature_columns=BRFSS_EXTENDED_FEATURES,
    )
    assert "PERSDOC3" in extended_features.columns
    assert pd.isna(extended_features.loc[3, "PERSDOC3"])
    assert pd.isna(extended_features.loc[3, "MEDCOST1"])
    assert extended_features.loc[4, "CHECKUP1"] == 8
    assert extended_cohorts["brfss_diabetes"]["target"].tolist() == [1, 0]
    assert "DIABETE4" not in cohorts["brfss_diabetes"].columns
    assert "_LLCPWT" in cohorts["brfss_diabetes"].columns


def test_brfss_training_and_inference_use_matching_feature_types() -> None:
    features = ["_AGE80", "PHYSHLTH", "GENHLTH", "SEXVAR"]
    pipeline = _build_pipeline("brfss_diabetes", features, max_iter=100)

    numeric_columns, categorical_columns = _infer_feature_types(
        pipeline,
        "brfss_diabetes",
        features,
    )

    assert numeric_columns == {"_AGE80", "PHYSHLTH"}
    assert categorical_columns == {"GENHLTH", "SEXVAR"}
    assert "brfss_diabetes" in DATASET_CONFIGS
    assert BRFSS_DATASET_NAMES == ("brfss_diabetes", "brfss_heart", "brfss_kidney")
    assert LEGACY_DATASET_NAMES == ("diabetes", "heart", "kidney")
    assert set(BRFSS_CATEGORICAL_FEATURES).issuperset(categorical_columns)


def test_brfss_training_schema_excludes_survey_weight() -> None:
    frame = pd.DataFrame(
        {
            "_AGE80": [30, 40, 50, 60],
            "GENHLTH": [1, 2, 3, 4],
            "_LLCPWT": [1.0, 2.0, 3.0, 4.0],
            "target": [0, 1, 0, 1],
        }
    )

    features, target, dropped, reasons = _build_features_and_target(
        frame,
        target_column="target",
        dataset_name="brfss_diabetes",
    )

    assert "_LLCPWT" not in features.columns
    assert target.tolist() == [0, 1, 0, 1]
    assert "_LLCPWT" in dropped
    assert "survey weight" in reasons["_LLCPWT"]


def test_brfss_thresholds_are_selected_from_validation_probabilities() -> None:
    y_validation = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    validation_probabilities = np.array([0.05, 0.2, 0.35, 0.45, 0.4, 0.55, 0.7, 0.9])

    thresholds = _select_brfss_thresholds(y_validation, validation_probabilities)

    assert 0.0 <= thresholds["selected"]["threshold"] <= 1.0
    assert 0.0 <= thresholds["precision_oriented_candidate"]["threshold"] <= 1.0
    assert thresholds["precision_oriented_candidate"]["validation_recall_floor"] == 0.5
    assert "validation" not in thresholds
    assert "test" not in thresholds


def test_inference_resolves_promoted_pipeline_and_legacy_fallback(tmp_path) -> None:
    model_dir = tmp_path / "brfss_diabetes"
    default_path = model_dir / "logistic_pipeline.joblib"

    selected = _resolve_model_path(
        model_dir,
        default_path,
        {"serving_pipeline_file": "selected_pipeline.joblib"},
    )
    fallback = _resolve_model_path(model_dir, default_path, {"dataset": "diabetes"})

    assert selected == model_dir / "selected_pipeline.joblib"
    assert fallback == default_path


def test_weighted_validation_selection_precedes_test_evaluation() -> None:
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({"feature": [-4, -3, 3, 4, -2, -1, 2, 5]})
    y = pd.Series([0, 0, 1, 1, 0, 0, 1, 1])
    model = LogisticRegression().fit(X, y)
    weights = pd.Series([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0])

    validation = _evaluate_survey_weighted_validation(
        model,
        X.iloc[:4],
        y.iloc[:4],
        weights.iloc[:4],
    )

    assert "test_weighted" not in validation
    assert "weighted_threshold_test" not in validation
    test, _probabilities = _evaluate_survey_weighted_test(
        model,
        X.iloc[4:],
        y.iloc[4:],
        weights.iloc[4:],
        validation,
    )
    assert "pr_auc" in test["test_weighted"]
    assert len(test["test_calibration_survey_weighted"]) > 0
    assert "weighted_threshold_test" in test


def test_external_year_evaluation_applies_frozen_threshold_without_selection() -> None:
    target = pd.Series([0, 1, 0, 1, 0, 1])
    probabilities = np.array([0.1, 0.7, 0.4, 0.6, 0.3, 0.8])
    weights = pd.Series([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

    result = evaluate_frozen_predictions(target, probabilities, weights, threshold=0.65)

    assert result["unweighted"]["frozen_2024_threshold"]["threshold"] == 0.65
    assert result["survey_weighted"]["frozen_2024_threshold"]["threshold"] == 0.65
    assert result["positive_prevalence_unweighted"] == 0.5
    assert result["positive_prevalence_survey_weighted"] == 2 / 3
    assert result["unweighted"]["calibration_bins"]


def test_bootstrap_intervals_and_subgroup_metrics() -> None:
    frame = pd.DataFrame(
        {
            "SEXVAR": [1, 2, 1, 2, 1, 2, 1, 2],
            "_AGE80": [22, 31, 48, 57, 68, 72, 39, 64],
        }
    )
    target = pd.Series([0, 0, 1, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.2, 0.7, 0.3, 0.8, 0.9, 0.4, 0.6])

    intervals = _bootstrap_test_intervals(target, probabilities, 0.5, random_state=7, replicates=20)
    subgroups = _test_subgroup_metrics(frame, target, probabilities, threshold=0.5)

    assert intervals["confidence_level"] == 0.95
    assert intervals["method"] == "stratified respondent bootstrap; not survey-design based"
    assert intervals["metrics"]["pr_auc"]["lower"] <= intervals["metrics"]["pr_auc"]["upper"]
    assert np.isclose(intervals["metrics"]["pr_auc"]["lower"], 1.0)
    assert np.isclose(intervals["metrics"]["roc_auc"]["upper"], 1.0)
    assert set(subgroups) == {"sex", "age_band"}
    assert subgroups["sex"]["male"]["rows"] == 4
    assert subgroups["age_band"]["65+"]["rows"] == 2


def test_brfss_comparison_loads_shared_source_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    args = Namespace(
        data_dir=str(tmp_path / "data"),
        models_dir=str(tmp_path / "models"),
        source_file=str(tmp_path / "source.parquet"),
        output=str(tmp_path / "reports" / "comparison.json"),
        markdown_output=str(tmp_path / "docs" / "comparison.md"),
    )
    inputs = brfss_comparison.BRFSSComparisonInputs(
        expanded_features=pd.DataFrame(),
        expanded_cohorts={},
    )
    loaded_paths = []
    received_inputs = []

    def load_inputs(path: Path):
        loaded_paths.append(path)
        return inputs

    def compare_dataset(
        _dataset_name: str,
        _data_dir: Path,
        _models_dir: Path,
        _source_path: Path,
        comparison_inputs: brfss_comparison.BRFSSComparisonInputs,
    ):
        received_inputs.append(comparison_inputs)
        return {"dataset": "test"}

    monkeypatch.setattr(brfss_comparison, "parse_args", lambda: args)
    monkeypatch.setattr(brfss_comparison, "BRFSS_DATASET_NAMES", ("one", "two", "three"))
    monkeypatch.setattr(brfss_comparison, "_load_comparison_inputs", load_inputs)
    monkeypatch.setattr(brfss_comparison, "compare_dataset", compare_dataset)
    monkeypatch.setattr(brfss_comparison, "build_markdown_report", lambda _results: "report")

    brfss_comparison.main()

    assert loaded_paths == [Path(args.source_file)]
    assert received_inputs == [inputs, inputs, inputs]


def test_brfss_split_loader_reuses_preloaded_csv_frame(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    model_dir = models_dir / "brfss_diabetes"
    data_dir.mkdir()
    model_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "feature_a": np.arange(120, dtype=float),
            "_LLCPWT": np.ones(120),
            "target": np.tile([0, 1], 60),
        }
    )
    frame.to_csv(data_dir / "brfss_diabetes.csv", index=False)
    settings = TrainingSettings(c_grid=(0.1, 1.0), cv_max_folds=3)
    config = {
        "settings": {**settings.__dict__, "c_grid": list(settings.c_grid)},
        "input_sha256": brfss_comparison.sha256_file(data_dir / "brfss_diabetes.csv"),
        "split_index_sha256": {
            "train": "known",
            "validation": "known",
            "test": "known",
        },
    }
    (model_dir / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(brfss_comparison, "_index_sha256", lambda _index: "known")

    def unexpected_csv_read(*_args, **_kwargs):
        raise AssertionError("The provided DataFrame should be reused instead of rereading the CSV.")

    monkeypatch.setattr(brfss_comparison.pd, "read_csv", unexpected_csv_read)

    splits = brfss_comparison._load_splits(
        "brfss_diabetes",
        data_dir,
        models_dir,
        frame=frame,
    )

    assert len(splits[0]) + len(splits[2]) + len(splits[4]) == len(frame)