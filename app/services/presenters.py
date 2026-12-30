"""Builders for the schema and metadata documents returned by the API.

Everything here is derived from the saved artifacts (feature schema, metrics, and
training configuration). Values that an artifact does not record are omitted
rather than guessed.
"""

from __future__ import annotations

from typing import Any

from app.services.artifacts import ArtifactStore
from app.services.tasks import (
    DISCLAIMER,
    FAMILIES,
    MODEL_FAMILY_LABELS,
    SampleSpec,
    TaskDefinition,
    load_sample_features,
)
from src.inference.predict import CLASS_LABEL_MAPS
from src.training.config import BRFSS_DATASET_NAMES

BINARY_METRIC_LABELS = {
    "f1": "F1 (class 1)",
    "precision": "Precision (class 1)",
    "recall": "Recall (class 1)",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "brier_score": "Brier score",
}
MULTICLASS_METRIC_LABELS = {
    "f1": "Macro F1",
    "precision": "Macro precision",
    "recall": "Macro recall",
    "roc_auc": "ROC-AUC (one-vs-rest, macro)",
    "pr_auc": "PR-AUC",
    "brier_score": "Brier score",
}
METRIC_ORDER = ("f1", "precision", "recall", "roc_auc", "pr_auc", "brier_score")
SUBGROUP_LABELS = {"sex": "Sex", "age_band": "Age band"}


def model_family_id(metrics: dict[str, Any] | None) -> str | None:
    if metrics is None:
        return None
    return str(metrics.get("model_family", "logistic_regression"))


def model_family_label(family_id: str | None) -> str | None:
    if family_id is None:
        return None
    return MODEL_FAMILY_LABELS.get(family_id, family_id.replace("_", " "))


def class_entries(task: TaskDefinition) -> list[dict[str, Any]]:
    labels = CLASS_LABEL_MAPS[task.dataset_name]
    return [
        {"class_id": class_id, "label": labels[class_id], "display_label": task.class_display[class_id]}
        for class_id in sorted(labels)
    ]


def serving_threshold(task: TaskDefinition, train_config: dict[str, Any] | None) -> float | None:
    """Mirror of the inference rule: only BRFSS models apply a saved decision threshold."""

    if task.dataset_name not in BRFSS_DATASET_NAMES or not train_config:
        return None
    value = train_config.get("decision_thresholds", {}).get("selected", {}).get("threshold")
    return float(value) if value is not None else None


def task_full_name(task: TaskDefinition) -> str:
    return f"{task.name} ({FAMILIES[task.family].label})"


# ----------------------------------------------------------------- schema
def build_schema(task: TaskDefinition, store: ArtifactStore) -> dict[str, Any]:
    saved = store.schema(task)
    paths = store.paths(task)
    observed = store.observed_stats(task)

    features = []
    for position, (name, spec) in enumerate(task.features.items(), start=1):
        features.append(
            {
                "position": position,
                "name": name,
                "label": spec.label,
                "description": spec.description,
                "group": spec.group,
                "kind": spec.kind,
                "source": spec.source,
                "unit": spec.unit,
                "unit_source": spec.unit_source,
                "options": [{"value": option.value, "label": option.label} for option in spec.options],
                "minimum": spec.minimum,
                "maximum": spec.maximum,
                "step": spec.step,
                "integer": spec.integer,
                "enforce_bounds": spec.enforce_bounds,
                "value_note": spec.value_note,
                "caution": spec.caution,
                "observed": observed.get(name),
            }
        )

    groups = []
    for group in task.groups:
        members = [name for name, spec in task.features.items() if spec.group == group.id]
        if members:
            groups.append(
                {"id": group.id, "label": group.label, "description": group.description, "feature_names": members}
            )

    dropped_reasons = saved.get("dropped_column_reasons", {})
    return {
        "task_id": task.id,
        "feature_count": len(features),
        "input_semantics": task.input_semantics,
        "blank_policy": (
            "Blank values are accepted. The saved pipeline imputes missing inputs and reports a notice."
        ),
        "schema_sha256": store.sha256(paths.schema),
        "target_column": saved.get("target_column"),
        "excluded_columns": [
            {"name": name, "reason": dropped_reasons.get(name)} for name in saved.get("dropped_columns", [])
        ],
        "groups": groups,
        "features": features,
        "samples": [_sample_entry(task, sample) for sample in task.samples],
    }


def _sample_entry(task: TaskDefinition, sample: SampleSpec) -> dict[str, Any]:
    source = None
    if sample.file:
        source = f"data/external/inference_samples/{sample.file}"
    return {
        "id": sample.id,
        "label": sample.label,
        "origin": sample.origin,
        "description": sample.description,
        "source_file": source,
        "features": load_sample_features(task, sample),
    }


# --------------------------------------------------------------- metadata
def _metric_entries(task_type: str, values: dict[str, Any]) -> list[dict[str, Any]]:
    labels = BINARY_METRIC_LABELS if task_type == "binary" else MULTICLASS_METRIC_LABELS
    entries = []
    for key in METRIC_ORDER:
        value = values.get(key)
        if value is not None:
            entries.append({"key": key, "label": labels[key], "value": float(value)})
    return entries


def _support(task: TaskDefinition, matrix: list[list[int]]) -> list[dict[str, Any]]:
    labels = CLASS_LABEL_MAPS[task.dataset_name]
    return [
        {"class_id": class_id, "label": labels[class_id], "count": int(sum(row))}
        for class_id, row in zip(sorted(labels), matrix)
    ]


def _split_block(
    task: TaskDefinition,
    split: str,
    task_type: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    matrix = values.get("confusion_matrix")
    return {
        "split": split,
        "rows": int(sum(sum(row) for row in matrix)) if matrix else None,
        "metrics": _metric_entries(task_type, values),
        "confusion_matrix": matrix,
        "support": _support(task, matrix) if matrix else [],
    }


def _normalise_multiclass(values: dict[str, Any]) -> dict[str, Any]:
    normalised = dict(values)
    if "roc_auc_ovr_macro" in normalised:
        normalised["roc_auc"] = normalised.pop("roc_auc_ovr_macro")
    return normalised


def _evaluation(task: TaskDefinition, metrics: dict[str, Any], threshold: float | None) -> dict[str, Any]:
    task_type = str(metrics.get("task_type", "binary"))
    top = {split: metrics.get(split, {}) for split in ("validation", "test")}
    if task_type != "binary":
        top = {split: _normalise_multiclass(values) for split, values in top.items()}

    analysis = metrics.get("threshold_analysis") or {}
    selected = analysis.get("selected") or {}
    alternates: list[dict[str, Any]] = []

    if threshold is not None and selected:
        splits = []
        for split in ("validation", "test"):
            merged = {**top[split], **{k: v for k, v in selected.get(split, {}).items() if k != "threshold"}}
            splits.append(_split_block(task, split, task_type, merged))
        rule = {
            "id": "validation_selected_threshold",
            "label": "Serving rule: validation-selected threshold",
            "threshold": threshold,
            "description": selected.get("selection_rule"),
        }
        alternates.append(
            {
                "id": "default_threshold",
                "label": "Default 0.5 threshold (not the serving rule)",
                "threshold": analysis.get("default_threshold"),
                "description": "Shown for context. F1, precision, and recall change materially with the threshold.",
                "splits": [_split_block(task, split, task_type, top[split]) for split in ("validation", "test")],
            }
        )
        candidate = analysis.get("precision_oriented_candidate") or {}
        if candidate.get("threshold") is not None:
            alternates.append(
                {
                    "id": "precision_oriented_candidate",
                    "label": "Precision-oriented candidate (not served)",
                    "threshold": candidate.get("threshold"),
                    "description": candidate.get("selection_rule"),
                    "splits": [
                        _split_block(task, split, task_type, {**top[split], **candidate.get(split, {})})
                        for split in ("validation", "test")
                    ],
                }
            )
    else:
        splits = [_split_block(task, split, task_type, top[split]) for split in ("validation", "test")]
        rule = {
            "id": "pipeline_default",
            "label": "Serving rule: saved pipeline default prediction",
            "threshold": None,
            "description": "The saved scikit-learn pipeline's predict() rule; no separate threshold is recorded.",
        }

    labels = CLASS_LABEL_MAPS[task.dataset_name]
    averaging = (
        f"Binary metrics treat encoded class 1 ('{labels[1]}') as the positive class."
        if task_type == "binary"
        else f"Multiclass F1, precision, and recall are macro-averaged across the {len(labels)} classes."
    )
    return {
        "task_type": task_type,
        "serving_rule": rule,
        "metric_notes": [
            averaging,
            "Test metrics are reported for context only. They were not used to select the model or threshold.",
        ],
        "splits": splits,
        "alternates": alternates,
    }


def _calibration(metrics: dict[str, Any]) -> dict[str, Any] | None:
    calibration = metrics.get("calibration")
    if not calibration:
        return None
    return {
        "method": calibration.get("method"),
        "cross_validation_folds": calibration.get("cross_validation_folds"),
        "fit_partition": calibration.get("fit_partition"),
        "promoted": calibration.get("promoted"),
        "brier": [
            {
                "split": split,
                "uncalibrated": calibration.get(f"uncalibrated_{split}_brier"),
                "calibrated": calibration.get(f"calibrated_{split}_brier"),
            }
            for split in ("validation", "test")
        ],
    }


def _confidence_intervals(task: TaskDefinition, metrics: dict[str, Any]) -> dict[str, Any] | None:
    intervals = metrics.get("test_confidence_intervals")
    if not intervals:
        return None
    labels = BINARY_METRIC_LABELS
    return {
        "method": intervals.get("method"),
        "replicates": intervals.get("replicates"),
        "confidence_level": intervals.get("confidence_level"),
        "metrics": [
            {"key": key, "label": labels.get(key, key), "lower": value.get("lower"), "upper": value.get("upper")}
            for key, value in intervals.get("metrics", {}).items()
        ],
    }


def _subgroups(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for grouping, groups in (metrics.get("test_subgroup_metrics") or {}).items():
        output.append(
            {
                "grouping": grouping,
                "label": SUBGROUP_LABELS.get(grouping, grouping),
                "groups": [
                    {
                        "id": group_id,
                        "label": group_id.capitalize() if grouping == "sex" else group_id,
                        **{
                            key: values.get(key)
                            for key in (
                                "rows",
                                "positive_prevalence",
                                "f1",
                                "precision",
                                "recall",
                                "roc_auc",
                                "pr_auc",
                            )
                        },
                    }
                    for group_id, values in groups.items()
                ],
            }
        )
    return output


def _training(metrics: dict[str, Any], config: dict[str, Any] | None) -> dict[str, Any]:
    config = config or {}
    settings = config.get("settings", {})
    guard = config.get("target_leakage_guard")
    return {
        "rows_total": metrics.get("dataset_rows"),
        "rows_used": metrics.get("rows_used"),
        "random_state": settings.get("random_state"),
        "split_ratios": {
            "train": settings.get("train_ratio"),
            "validation": settings.get("val_ratio"),
            "test": settings.get("test_ratio"),
        },
        "selection_metric": config.get("model_selection_metric"),
        "selected_model": config.get("selected_model"),
        "selected_feature_group": config.get("selected_feature_group"),
        "best_params": [
            {"name": str(name), "value": value} for name, value in (metrics.get("best_params") or {}).items()
        ],
        "input_sha256": config.get("input_sha256"),
        "split_class_counts": config.get("split_class_counts"),
        "leakage_guard": (
            {
                "enabled": guard.get("enabled"),
                "checked_feature_count": guard.get("checked_feature_count"),
                "warning_flagged_features": guard.get("warning_flagged_features", []),
                "hard_failures": guard.get("hard_failures", []),
            }
            if guard
            else None
        ),
    }


def build_evaluation_context(task: TaskDefinition, store: ArtifactStore) -> dict[str, Any] | None:
    """Compact held-out test summary shown beside a prediction (context only)."""

    metrics = store.metrics(task)
    if not metrics:
        return None
    evaluation = _evaluation(task, metrics, serving_threshold(task, store.train_config(task)))
    test_split = next((split for split in evaluation["splits"] if split["split"] == "test"), None)
    if test_split is None:
        return None
    return {
        "split": "test",
        "rows": test_split["rows"],
        "decision_rule": evaluation["serving_rule"]["label"],
        "metrics": test_split["metrics"],
        "note": evaluation["metric_notes"][-1],
    }


def build_metadata(task: TaskDefinition, store: ArtifactStore) -> dict[str, Any]:
    raw_metrics = store.metrics(task)
    metrics = raw_metrics or {}
    config = store.train_config(task)
    paths = store.paths(task)
    family_id = model_family_id(raw_metrics)
    labels = CLASS_LABEL_MAPS[task.dataset_name]
    distribution = (config or {}).get("class_distribution") or {}
    total = sum(int(count) for count in distribution.values()) or None
    threshold = serving_threshold(task, config)
    selected_rule = ((config or {}).get("decision_thresholds") or {}).get("selected", {}).get("selection_rule")

    candidate = ((config or {}).get("decision_thresholds") or {}).get("precision_oriented_candidate") or {}
    threshold_policy: dict[str, Any] = {
        "kind": "validation_selected" if threshold is not None else "pipeline_default",
        "positive_class": task.positive_class if threshold is not None else None,
        "value": threshold,
        "rule": selected_rule if threshold is not None else "Saved pipeline default predict() rule.",
        "default_threshold": 0.5 if threshold is not None else None,
        "summary": (
            "Class 1 is predicted when its estimated probability is at least the validation-selected threshold."
            if threshold is not None
            else "No decision threshold is saved. The predicted class is the saved pipeline's default prediction."
        ),
        "alternates": (
            [
                {
                    "label": "Precision-oriented candidate",
                    "threshold": candidate.get("threshold"),
                    "rule": candidate.get("selection_rule"),
                    "served": False,
                }
            ]
            if threshold is not None and candidate.get("threshold") is not None
            else []
        ),
    }

    return {
        "task_id": task.id,
        "task_name": task_full_name(task),
        "dataset": {
            "id": task.dataset_name,
            "family": task.family,
            "family_label": FAMILIES[task.family].label,
            "target_definition": task.target_definition,
            "population_note": task.population_note,
            "rows_total": metrics.get("dataset_rows"),
            "rows_used": metrics.get("rows_used"),
            "class_distribution": [
                {
                    "class_id": int(class_id),
                    "label": labels[int(class_id)],
                    "display_label": task.class_display[int(class_id)],
                    "count": int(count),
                    "share": (int(count) / total) if total else None,
                }
                for class_id, count in sorted(distribution.items(), key=lambda item: int(item[0]))
            ],
        },
        "model": {
            "status": "serving",
            "status_note": "Configured serving artifact. Experimental candidates are not exposed by this application.",
            "artifact_name": paths.model.name,
            "artifact_sha256": store.sha256(paths.model),
            "model_family": family_id,
            "model_family_label": model_family_label(family_id),
            "feature_count": len(task.features),
            "schema_sha256": store.sha256(paths.schema),
        },
        "threshold_policy": threshold_policy,
        "evaluation": _evaluation(task, metrics, threshold) if metrics else None,
        "calibration": _calibration(metrics),
        "calibration_note": (
            None if metrics.get("calibration") else "No probability-calibration analysis is recorded for this model."
        ),
        "confidence_intervals": _confidence_intervals(task, metrics),
        "subgroups": _subgroups(metrics),
        "training": _training(metrics, config),
        "limitations": list(task.limitations),
        "disclaimer": DISCLAIMER,
    }
