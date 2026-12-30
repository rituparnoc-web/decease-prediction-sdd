import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.features.brfss_2024 import BRFSS_TASKS, prepare_brfss_cohorts
from src.training.evaluate_brfss_robustness import (
    _preflight_nested_support,
    _read_training_partition,
    _score_outer_fold,
)
from src.training.logistic_baseline import _index_sha256


def _write_small_brfss_task(tmp_path):
    row_count = 90
    row = np.arange(row_count)
    raw = pd.DataFrame(
        {
            "_AGE80": 20 + row % 60,
            "PHYSHLTH": row % 31,
            "MENTHLTH": (row + 1) % 31,
            "_BMI5": 1800 + row % 600,
            "GENHLTH": 1 + row % 5,
            "EXERANY2": 1 + row % 2,
            "_SMOKER3": 1 + row % 4,
            "SEXVAR": 1 + row % 2,
            "EDUCA": 1 + row % 6,
            "INCOME3": 1 + row % 11,
            "EMPLOY1": 1 + row % 8,
            "_RACE": 1 + row % 8,
            "PERSDOC3": 1 + row % 3,
            "MEDCOST1": 1 + row % 2,
            "CHECKUP1": 1 + row % 4,
            "DIABETE4": np.where(row % 2 == 0, 1, 3),
            "_MICHD": np.where(row % 2 == 0, 1, 2),
            "CHCKDNY2": np.where(row % 2 == 0, 1, 2),
            "_LLCPWT": 1.0,
        }
    )
    _, cohorts = prepare_brfss_cohorts(raw)
    cohort = cohorts["brfss_diabetes"]
    prepared_path = tmp_path / "brfss_diabetes.csv"
    source_path = tmp_path / "brfss_2024.parquet"
    cohort.to_csv(prepared_path, index=False)
    raw.to_parquet(source_path, index=False)
    labels = cohort["target"].reset_index(drop=True)
    indices = np.arange(len(labels), dtype=np.int64)
    train, temporary = train_test_split(
        indices,
        train_size=0.7,
        stratify=labels.to_numpy(),
        random_state=42,
    )
    validation, test = train_test_split(
        temporary,
        train_size=0.5,
        stratify=labels.iloc[temporary].to_numpy(),
        random_state=42,
    )
    counts = {}
    for split_name, split_indices in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        split_counts = labels.iloc[split_indices].value_counts().to_dict()
        counts[split_name] = {str(label): int(value) for label, value in split_counts.items()}
    config = {
        "dataset": "brfss_diabetes",
        "settings": {
            "random_state": 42,
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
        },
        "split_index_sha256": {
            "train": _index_sha256(pd.Index(train)),
            "validation": _index_sha256(pd.Index(validation)),
            "test": _index_sha256(pd.Index(test)),
        },
        "split_class_counts": counts,
    }
    return prepared_path, source_path, config, labels, train


def test_nested_support_preflight_checks_every_repeat_and_fold() -> None:
    labels = pd.Series([0, 1] * 60, dtype="int8")
    assert _preflight_nested_support(labels) == {
        "outer_splits_checked": 9,
        "inner_splits_checked": 18,
    }


def test_training_partition_loader_reconstructs_splits_and_source_features(tmp_path) -> None:
    prepared, source, config, expected_labels, train = _write_small_brfss_task(tmp_path)
    features, labels, hashes, class_counts = _read_training_partition(
        prepared,
        source,
        "brfss_diabetes",
        config,
    )
    assert features.shape == (len(train), 15)
    assert labels.equals(expected_labels.iloc[train].reset_index(drop=True))
    assert set(labels.unique()) == {0, 1}
    assert hashes == config["split_index_sha256"]
    assert class_counts == config["split_class_counts"]["train"]


def test_training_partition_loader_rejects_source_target_order_mismatch(tmp_path) -> None:
    prepared, source, config, _, _ = _write_small_brfss_task(tmp_path)
    raw = pd.read_parquet(source)
    raw.loc[0, "DIABETE4"] = 3
    raw.to_parquet(source, index=False)
    with pytest.raises(ValueError, match="target ordering differs"):
        _read_training_partition(prepared, source, "brfss_diabetes", config)


def test_outer_fold_scoring_reports_specificity_and_selected_cutoff() -> None:
    labels = pd.Series([0, 0, 0, 1, 1, 1], dtype="int8")
    probabilities = np.array([0.1, 0.4, 0.8, 0.3, 0.7, 0.9])
    result = _score_outer_fold(labels, probabilities, threshold=0.5)
    assert result["confusion_matrix_at_0_5"] == [[2, 1], [1, 2]]
    assert result["specificity_at_0_5"] == pytest.approx(2 / 3)
    assert result["specificity_at_inner_selected_threshold"] == pytest.approx(2 / 3)
    assert result["inner_selected_threshold"] == 0.5


def test_outer_fold_scoring_rejects_nonfinite_probabilities() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _score_outer_fold(
            pd.Series([0, 1], dtype="int8"),
            np.array([0.2, np.nan]),
            threshold=0.5,
        )
