import pytest

from src.training.audit_brfss_feature_ablation import (
    _confusion_specificity,
    _metric_deltas,
    _metric_snapshot,
)


def _model_result(pr_auc: float, matrix: list[list[int]]) -> dict:
    selected_matrix = [[1, 1], [1, 2]]
    return {
        "validation": {
            "pr_auc": pr_auc,
            "roc_auc": 0.7,
            "brier_score": 0.2,
            "f1_at_0_5": 0.6,
            "precision_at_0_5": 0.7,
            "recall_at_0_5": 0.5,
            "confusion_matrix_at_0_5": matrix,
        },
        "validation_selected_threshold": {
            "threshold": 0.37,
            "selection_rule": "maximize validation F1; highest threshold among ties",
        },
        "selected_threshold_validation_metrics": {
            "f1": 0.65,
            "precision": 0.75,
            "recall": 0.58,
            "confusion_matrix": selected_matrix,
        },
    }


def test_archived_metric_snapshot_derives_specificity_and_deltas() -> None:
    baseline = _metric_snapshot(
        _model_result(0.61, [[8, 2], [3, 7]]),
        "validation",
    )
    extended = _metric_snapshot(
        _model_result(0.66, [[9, 1], [2, 8]]),
        "validation",
    )
    deltas = _metric_deltas(baseline, extended)
    assert baseline["specificity_at_0_5"] == 0.8
    assert extended["specificity_at_0_5"] == 0.9
    assert deltas["pr_auc"] == pytest.approx(0.05)
    assert deltas["specificity_at_0_5"] == pytest.approx(0.1)


def test_specificity_rejects_malformed_or_negative_free_matrix() -> None:
    with pytest.raises(ValueError, match="2-by-2"):
        _confusion_specificity([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="without negatives"):
        _confusion_specificity([[0, 0], [1, 2]])
