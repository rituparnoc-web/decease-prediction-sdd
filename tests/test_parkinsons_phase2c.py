import numpy as np
import pandas as pd
import pytest

from src.training.evaluate_parkinsons import (
    _group_bootstrap_intervals,
    _reliability_bins,
    _validate_fit_score_partition,
)


def test_nested_group_partition_rejects_class_loss_and_group_overlap() -> None:
    y_fit = pd.Series([0, 0, 1, 1], index=[0, 1, 2, 3])
    groups_fit = pd.Series(["a", "a", "b", "b"], index=y_fit.index)
    y_score = pd.Series([0, 1], index=[4, 5])
    groups_score = pd.Series(["c", "d"], index=y_score.index)
    _validate_fit_score_partition(y_fit, groups_fit, y_score, groups_score, "valid")

    with pytest.raises(ValueError, match="both classes"):
        _validate_fit_score_partition(
            y_fit,
            groups_fit,
            pd.Series([1, 1], index=y_score.index),
            groups_score,
            "single-class",
        )
    with pytest.raises(ValueError, match="group overlap"):
        _validate_fit_score_partition(
            y_fit,
            groups_fit,
            y_score,
            pd.Series(["a", "d"], index=y_score.index),
            "overlap",
        )


def test_group_bootstrap_is_deterministic_and_reports_conditional_intervals() -> None:
    groups = np.repeat([f"g{index}" for index in range(10)], 2)
    target = np.repeat([0, 0, 1, 1, 0, 1, 1, 0, 1, 1], 2)
    folds = np.repeat([1, 1, 1, 1, 2, 2, 2, 3, 3, 3], 2)
    scores = np.linspace(0.05, 0.95, len(target))
    thresholds = np.full(len(target), 0.5)
    first = _group_bootstrap_intervals(
        target,
        scores,
        scores,
        thresholds,
        groups,
        folds,
        draws=200,
        seed=17,
        minimum_valid_draws=140,
    )
    second = _group_bootstrap_intervals(
        target,
        scores,
        scores,
        thresholds,
        groups,
        folds,
        draws=200,
        seed=17,
        minimum_valid_draws=140,
    )
    assert first == second
    assert first["groups_in_population"] == 10
    assert first["valid_draws"] + first["invalid_draws"] == 200
    assert set(first["intervals"]) == {"average_precision", "roc_auc", "f1", "brier_score"}
    assert "conditional on" in first["scope"]


def test_reliability_summary_handles_tied_probabilities() -> None:
    result = _reliability_bins(
        target=np.array([0, 0, 1, 1]),
        probabilities=np.full(4, 0.5),
        groups=np.array(["a", "a", "b", "b"]),
        bins=5,
    )
    assert result == [
        {
            "bin": 1,
            "rows": 4,
            "groups": 2,
            "mean_probability": 0.5,
            "observed_positive_rate": 0.5,
        }
    ]
