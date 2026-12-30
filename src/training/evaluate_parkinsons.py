"""Versioned training-only grouped evaluation for the UCI Parkinson's data."""

from __future__ import annotations

import argparse
import json
import warnings
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features.public_disease_benchmarks import prepare_uci_parkinsons
from src.file_utils import sha256_file
from src.training.compare_models import (
    MODEL_NAMES,
    _best_f1_threshold,
    _build_candidate,
    _continuous_scores,
    _load_task_splits,
)
from src.training.experiment_safety import VersionedRun
from src.training.logistic_baseline import _index_sha256


EXPERIMENT_ID = "phase2c-parkinsons-v1"
OUTER_SEEDS = (42, 101, 211)
OUTER_FOLDS = 3
INNER_FOLDS = 2
LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
BOOTSTRAP_DRAWS = 2_000
BOOTSTRAP_SEED = 631
MIN_VALID_BOOTSTRAP_DRAWS = 1_800
EXPECTED_ROWS = 195
EXPECTED_FEATURES = 22
EXPECTED_GROUPS = 32
EXPECTED_SPLIT_HASHES = {
    "train": "00bde5b9a76f312f971044bbecbcc416da2a22f81025e19efd427905edd50547",
    "validation": "f6093489f1c9eac27ac73d38dbdf01ac12c2c8f585542a8e3bb7492c5bb395b5",
    "test": "7bdb6a63a8e2b89b1694fd9cb7efcb77a01bd75b6630117e3d2bec8a67ffc020",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _class_counts(target: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in target.value_counts().sort_index().items()}


def _partition_support(target: pd.Series, groups: pd.Series) -> dict[str, Any]:
    class_groups = (
        pd.DataFrame({"target": target.to_numpy(), "group": groups.to_numpy()})
        .groupby("target", sort=True)["group"]
        .nunique()
    )
    return {
        "rows": int(len(target)),
        "class_counts": _class_counts(target),
        "groups": int(groups.nunique()),
        "class_group_counts": {str(label): int(count) for label, count in class_groups.items()},
    }


def _validate_fit_score_partition(
    y_fit: pd.Series,
    groups_fit: pd.Series,
    y_score: pd.Series,
    groups_score: pd.Series,
    description: str,
) -> None:
    if not y_fit.index.equals(groups_fit.index) or not y_score.index.equals(groups_score.index):
        raise ValueError(f"{description}: target and group indexes must match.")
    if y_fit.isna().any() or y_score.isna().any() or groups_fit.isna().any() or groups_score.isna().any():
        raise ValueError(f"{description}: target and group identifiers must not be missing.")
    if set(y_fit.unique()) != {0, 1} or set(y_score.unique()) != {0, 1}:
        raise ValueError(f"{description}: fit and score partitions must each contain both classes.")
    overlap = set(groups_fit.unique()).intersection(groups_score.unique())
    if overlap:
        raise ValueError(f"{description}: group overlap found: {sorted(overlap)}.")


def _build_fold_plan(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> list[dict[str, Any]]:
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Training features, target and groups must have the same ordered index.")
    if y.isna().any() or groups.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Training target must be complete and binary; groups must be complete.")

    plan: list[dict[str, Any]] = []
    for seed in OUTER_SEEDS:
        outer_splitter = StratifiedGroupKFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=seed,
        )
        outer_pairs = list(outer_splitter.split(X, y, groups))
        scored_positions: list[int] = []
        for outer_number, (fit_positions, score_positions) in enumerate(outer_pairs, start=1):
            fit_positions = np.asarray(fit_positions, dtype=int)
            score_positions = np.asarray(score_positions, dtype=int)
            y_fit = y.iloc[fit_positions]
            groups_fit = groups.iloc[fit_positions]
            y_score = y.iloc[score_positions]
            groups_score = groups.iloc[score_positions]
            _validate_fit_score_partition(
                y_fit,
                groups_fit,
                y_score,
                groups_score,
                f"outer seed={seed}, fold={outer_number}",
            )
            scored_positions.extend(score_positions.tolist())

            inner_seed = seed * 10 + outer_number
            inner_splitter = StratifiedGroupKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=inner_seed,
            )
            inner_pairs = list(
                inner_splitter.split(
                    X.iloc[fit_positions],
                    y_fit,
                    groups_fit,
                )
            )
            inner_scored_positions: list[int] = []
            inner_records: list[dict[str, Any]] = []
            for inner_number, (inner_fit_local, inner_score_local) in enumerate(inner_pairs, start=1):
                inner_fit_local = np.asarray(inner_fit_local, dtype=int)
                inner_score_local = np.asarray(inner_score_local, dtype=int)
                inner_y_fit = y_fit.iloc[inner_fit_local]
                inner_groups_fit = groups_fit.iloc[inner_fit_local]
                inner_y_score = y_fit.iloc[inner_score_local]
                inner_groups_score = groups_fit.iloc[inner_score_local]
                _validate_fit_score_partition(
                    inner_y_fit,
                    inner_groups_fit,
                    inner_y_score,
                    inner_groups_score,
                    f"inner seed={seed}, outer_fold={outer_number}, fold={inner_number}",
                )
                inner_scored_positions.extend(inner_score_local.tolist())
                inner_records.append(
                    {
                        "fold": inner_number,
                        "fit_positions": inner_fit_local,
                        "score_positions": inner_score_local,
                        "fit_support": _partition_support(inner_y_fit, inner_groups_fit),
                        "score_support": _partition_support(inner_y_score, inner_groups_score),
                        "fit_index_sha256": _index_sha256(inner_y_fit.index),
                        "score_index_sha256": _index_sha256(inner_y_score.index),
                        "group_overlap": 0,
                    }
                )
            if sorted(inner_scored_positions) != list(range(len(fit_positions))):
                raise ValueError(
                    f"Inner folds do not score each outer-fit row exactly once: seed={seed}, "
                    f"outer fold={outer_number}."
                )
            plan.append(
                {
                    "seed": seed,
                    "outer_fold": outer_number,
                    "fit_positions": fit_positions,
                    "score_positions": score_positions,
                    "fit_support": _partition_support(y_fit, groups_fit),
                    "score_support": _partition_support(y_score, groups_score),
                    "fit_index_sha256": _index_sha256(y_fit.index),
                    "score_index_sha256": _index_sha256(y_score.index),
                    "group_overlap": 0,
                    "inner_seed": inner_seed,
                    "inner_folds": inner_records,
                }
            )
        if sorted(scored_positions) != list(range(len(X))):
            raise ValueError(f"Outer folds do not score each training row exactly once for seed {seed}.")
    return plan


def _public_fold_plan(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            key: value
            for key, value in outer.items()
            if key not in {"fit_positions", "score_positions"}
        }
        | {
            "inner_folds": [
                {key: value for key, value in inner.items() if key not in {"fit_positions", "score_positions"}}
                for inner in outer["inner_folds"]
            ]
        }
        for outer in plan
    ]


def _binary_metrics(
    target: np.ndarray,
    scores: np.ndarray,
    probabilities: np.ndarray | None,
    threshold: float | np.ndarray,
) -> dict[str, Any]:
    labels = np.asarray(target, dtype=int)
    score_values = np.asarray(scores, dtype=float)
    threshold_values = np.asarray(threshold, dtype=float)
    prediction = np.asarray(score_values >= threshold_values, dtype=int)
    matrix = confusion_matrix(labels, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    negative_support = tn + fp
    positive_support = tp + fn
    return {
        "rows": int(labels.size),
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, score_values)),
        "roc_auc": float(roc_auc_score(labels, score_values)) if np.unique(labels).size == 2 else None,
        "threshold": float(threshold_values) if threshold_values.ndim == 0 else None,
        "mean_applied_threshold": float(threshold_values.mean()),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "sensitivity": float(recall_score(labels, prediction, zero_division=0)),
        "specificity": float(tn / negative_support) if negative_support else None,
        "accuracy": float(accuracy_score(labels, prediction)),
        "false_positive_rate": float(fp / negative_support) if negative_support else None,
        "false_negative_rate": float(fn / positive_support) if positive_support else None,
        "confusion_matrix": matrix.tolist(),
        "brier_score": (
            float(brier_score_loss(labels, probabilities))
            if probabilities is not None
            else None
        ),
    }


def _no_skill_baselines(target: pd.Series) -> dict[str, Any]:
    labels = target.to_numpy(dtype=int)
    prevalence = float(labels.mean())
    baselines: dict[str, Any] = {
        "training_prevalence": prevalence,
        "no_skill_average_precision": prevalence,
        "majority_class_accuracy": float(max(prevalence, 1.0 - prevalence)),
    }
    for name, prediction_value in (("always_positive", 1), ("always_negative", 0)):
        prediction = np.full(labels.size, prediction_value, dtype=int)
        matrix = confusion_matrix(labels, prediction, labels=[0, 1])
        tn, fp, _, _ = (int(value) for value in matrix.ravel())
        baselines[name] = {
            "accuracy": float(accuracy_score(labels, prediction)),
            "f1": float(f1_score(labels, prediction, zero_division=0)),
            "sensitivity": float(recall_score(labels, prediction, zero_division=0)),
            "specificity": float(tn / (tn + fp)),
            "confusion_matrix": matrix.tolist(),
        }
    return baselines


def _reliability_bins(
    target: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    bins: int = 5,
) -> list[dict[str, Any]]:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Reliability summaries require finite probabilities in [0, 1].")
    quantiles = pd.qcut(values, q=bins, labels=False, duplicates="drop")
    if pd.isna(quantiles).all():
        quantiles = pd.Series(np.zeros(values.size, dtype=int))
    else:
        quantiles = pd.Series(quantiles).fillna(0).astype(int)
    rows = []
    target_values = np.asarray(target, dtype=int)
    group_values = np.asarray(groups)
    for bin_number in sorted(quantiles.unique().tolist()):
        mask = quantiles.to_numpy() == bin_number
        rows.append(
            {
                "bin": int(bin_number) + 1,
                "rows": int(mask.sum()),
                "groups": int(pd.Series(group_values[mask]).nunique()),
                "mean_probability": float(values[mask].mean()),
                "observed_positive_rate": float(target_values[mask].mean()),
            }
        )
    return rows


def _group_bootstrap_intervals(
    target: np.ndarray,
    scores: np.ndarray,
    probabilities: np.ndarray | None,
    thresholds: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    minimum_valid_draws: int = MIN_VALID_BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    labels = np.asarray(target, dtype=int)
    score_values = np.asarray(scores, dtype=float)
    threshold_values = np.asarray(thresholds, dtype=float)
    group_values = np.asarray(groups)
    fold_values = np.asarray(folds)
    if not (
        labels.size
        == score_values.size
        == threshold_values.size
        == group_values.size
        == fold_values.size
    ):
        raise ValueError("Bootstrap inputs must have equal row counts.")
    if probabilities is not None and np.asarray(probabilities).size != labels.size:
        raise ValueError("Bootstrap probabilities must match the row count.")
    unique_groups = np.sort(pd.unique(group_values))
    if any(pd.Series(fold_values[group_values == group]).nunique() != 1 for group in unique_groups):
        raise ValueError("Each parsed group must have one outer scoring fold in a repeat.")
    positions_by_group = {
        group: np.flatnonzero(group_values == group)
        for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {
        "average_precision": [],
        "roc_auc": [],
        "f1": [],
        "brier_score": [],
    }
    invalid_draws = 0
    valid_draws = 0
    valid_fold_counts: Counter[int] = Counter()
    probability_values = np.asarray(probabilities, dtype=float) if probabilities is not None else None
    for _ in range(draws):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        positions = np.concatenate([positions_by_group[group] for group in sampled_groups])
        draw_metrics: dict[str, list[float]] = {
            metric: []
            for metric in samples
        }
        valid_folds = 0
        for fold in pd.unique(fold_values):
            fold_positions = positions[fold_values[positions] == fold]
            fold_target = labels[fold_positions]
            if np.unique(fold_target).size != 2:
                continue
            valid_folds += 1
            metrics = _binary_metrics(
                fold_target,
                score_values[fold_positions],
                probability_values[fold_positions] if probability_values is not None else None,
                threshold_values[fold_positions],
            )
            for metric in samples:
                value = metrics[metric]
                if value is not None:
                    draw_metrics[metric].append(float(value))
        if valid_folds < 2:
            invalid_draws += 1
            continue
        valid_draws += 1
        valid_fold_counts[valid_folds] += 1
        for metric, values in draw_metrics.items():
            if values:
                samples[metric].append(float(np.mean(values)))
    if valid_draws < minimum_valid_draws:
        raise ValueError(
            f"Only {valid_draws} group-bootstrap draws had at least two valid folds; "
            f"at least {minimum_valid_draws} are required."
        )
    intervals: dict[str, Any] = {}
    for metric, values in samples.items():
        if not values:
            continue
        lower, upper = np.quantile(np.asarray(values), [0.025, 0.975], method="linear")
        intervals[metric] = {
            "lower_95": float(lower),
            "upper_95": float(upper),
        }
    return {
        "groups_in_population": int(len(unique_groups)),
        "draws": int(draws),
        "valid_draws": int(valid_draws),
        "invalid_draws": int(invalid_draws),
        "minimum_valid_scoring_folds": 2,
        "valid_scoring_fold_count_distribution": {
            str(count): int(frequency)
            for count, frequency in sorted(valid_fold_counts.items())
        },
        "seed": int(seed),
        "intervals": intervals,
        "scope": (
            "Group-sampling uncertainty conditional on this repeat's cross-fitted "
            "scores, outer-fold membership and fold-specific thresholds. Metrics "
            "are macro-averaged over valid outer folds; excludes model fitting, "
            "selection, fold, prefix-to-person and population uncertainty."
        ),
    }


def _describe(values: list[float]) -> dict[str, float | None]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"mean": None, "sample_sd": None, "minimum": None, "maximum": None}
    return {
        "mean": float(finite.mean()),
        "sample_sd": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
    }


def _fit_capture_warnings(model: Any, X: pd.DataFrame, y: pd.Series) -> list[dict[str, str]]:
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        model.fit(X, y)
    return [
        {"category": record.category.__name__, "message": str(record.message)}
        for record in records
    ]


def _audit_source_and_data(
    source_path: Path,
    prepared_path: Path,
    preparation_report_path: Path,
) -> dict[str, Any]:
    source_hash = sha256_file(source_path)
    prepared_hash = sha256_file(prepared_path)
    preparation_report = json.loads(preparation_report_path.read_text(encoding="utf-8"))
    source_record = preparation_report["sources"]["uci_parkinsons"]
    dataset_record = preparation_report["datasets"]["uci_parkinsons"]
    if source_hash != source_record["sha256"]:
        raise ValueError("Parkinson source archive hash differs from the saved preparation report.")
    prepared = pd.read_csv(prepared_path)
    with zipfile.ZipFile(source_path) as archive:
        with archive.open(source_record["member"]) as stream:
            source_frame = pd.read_csv(stream)
    if "name" not in source_frame or "status" not in source_frame:
        raise ValueError("Parkinson source member is missing required name/status columns.")
    names = source_frame["name"].astype(str)
    if not names.str.fullmatch(r".+_[0-9]+").all():
        raise ValueError("Parkinson source recording names do not have a final numeric suffix.")
    parsed_groups = names.str.rsplit("_", n=1).str[0]
    if len(prepared) != EXPECTED_ROWS or len(source_frame) != EXPECTED_ROWS:
        raise ValueError("Parkinson source or prepared row count differs from the frozen protocol.")
    if parsed_groups.nunique() != EXPECTED_GROUPS:
        raise ValueError("Parkinson parsed-prefix count differs from the frozen protocol.")
    if not np.array_equal(
        parsed_groups.to_numpy(),
        prepared["subject_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Prepared subject_id values differ from current source prefix parsing.")
    recreated = prepare_uci_parkinsons(source_path)
    pd.testing.assert_frame_equal(prepared, recreated, check_dtype=False, check_exact=True)

    if prepared["status"].isna().any() or set(prepared["status"].astype(int).unique()) != {0, 1}:
        raise ValueError("Parkinson status must be complete and binary.")
    group_label_counts = prepared.groupby("subject_id")["status"].nunique(dropna=True)
    if (group_label_counts != 1).any():
        raise ValueError("A parsed Parkinson prefix has inconsistent target labels.")
    group_sizes = prepared.groupby("subject_id").size().value_counts().sort_index()
    positive_by_group = (
        prepared.groupby("subject_id")["status"].first().value_counts().sort_index()
    )
    if prepared.shape[1] - 2 != EXPECTED_FEATURES:
        raise ValueError("Parkinson predictor count differs from the frozen protocol.")
    if int(prepared.isna().sum().sum()) != int(dataset_record["missing_cells"]):
        raise ValueError("Parkinson prepared missing-cell count differs from its manifest.")
    if prepared.columns.tolist() != dataset_record["columns"]:
        raise ValueError("Parkinson prepared schema differs from the saved preparation report.")
    if _class_counts(prepared["status"]) != dataset_record["class_counts"]:
        raise ValueError("Parkinson target counts differ from the saved preparation report.")
    if prepared.drop(columns=["status", "subject_id"]).duplicated().sum() != 0:
        raise ValueError("Duplicate Parkinson predictor profiles were found.")

    return {
        "source_archive_sha256": source_hash,
        "prepared_input_sha256": prepared_hash,
        "source_member": source_record["member"],
        "source_rows": int(len(source_frame)),
        "prepared_rows": int(len(prepared)),
        "columns": prepared.columns.tolist(),
        "predictor_count": int(prepared.shape[1] - 2),
        "missing_cells": int(prepared.isna().sum().sum()),
        "target": "status (1=Parkinson's, 0=healthy)",
        "target_counts": _class_counts(prepared["status"]),
        "parsed_prefix_count": int(parsed_groups.nunique()),
        "parsed_prefix_counts_by_label": {
            str(label): int(count) for label, count in positive_by_group.items()
        },
        "recording_counts_by_prefix_size": {
            str(size): int(count) for size, count in group_sizes.items()
        },
        "prefix_label_conflicts": 0,
        "duplicate_predictor_profiles": 0,
        "source_preparation_exact_match": True,
        "uci_person_count_discrepancy": (
            "UCI describes 31 people; this frozen name parser yields 32 recording "
            "prefixes. Prefixes are not verified participant identifiers."
        ),
    }


def _load_training_partition(
    data_dir: Path,
    models_dir: Path,
    historical_report_path: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    saved_report = json.loads(historical_report_path.read_text(encoding="utf-8"))
    historical = next(
        (item for item in saved_report["results"] if item.get("dataset") == "uci_parkinsons"),
        None,
    )
    if historical is None:
        raise ValueError("Saved comparison report has no uci_parkinsons result.")
    if historical["metadata"]["input_sha256"] != sha256_file(data_dir / "uci_parkinsons.csv"):
        raise ValueError("Prepared Parkinson input hash differs from the historical comparison metadata.")
    expected_hashes = historical["metadata"]["split_index_sha256"]
    if expected_hashes != EXPECTED_SPLIT_HASHES:
        raise ValueError("Saved Parkinson split fingerprints differ from protocol v1.")

    splits = _load_task_splits("uci_parkinsons", data_dir, models_dir)
    if splits.metadata["split_index_sha256"] != EXPECTED_SPLIT_HASHES:
        raise ValueError("Reconstructed Parkinson split fingerprints differ from protocol v1.")
    if splits.metadata["feature_columns"] != historical["metadata"]["feature_columns"]:
        raise ValueError("Parkinson model feature schema differs from the saved comparison report.")
    if len(splits.X_train) != 132 or splits.groups_train is None:
        raise ValueError("The historical Parkinson training partition differs from protocol v1.")
    train_X = splits.X_train.copy()
    train_y = splits.y_train.copy().astype(int)
    train_groups = splits.groups_train.copy().astype(str)
    training_metadata = {
        "historical_split_index_sha256": dict(splits.metadata["split_index_sha256"]),
        "training_rows": int(len(train_X)),
        "training_group_count": int(train_groups.nunique()),
        "training_class_counts": _class_counts(train_y),
        "training_class_group_counts": _partition_support(train_y, train_groups)["class_group_counts"],
        "feature_columns": list(train_X.columns),
        "historical_validation_or_test_model_metrics_used": False,
    }
    del splits
    if "subject_id" in train_X.columns or train_X.columns.has_duplicates:
        raise ValueError("Group identifiers must not enter predictors; feature names must be unique.")
    if train_y.value_counts().to_dict() != {1: 102, 0: 30}:
        raise ValueError("Historical Parkinson training target counts differ from protocol v1.")
    return train_X, train_y, train_groups, training_metadata


def _aggregate_results(
    fold_results: list[dict[str, Any]],
    bootstrap_results: dict[str, Any],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        model_folds = [row for row in fold_results if row["model"] == model_name]
        repeat_summaries: dict[str, Any] = {}
        for seed in OUTER_SEEDS:
            repeat_fold_metrics = [
                row["metrics"]
                for row in model_folds
                if row["seed"] == seed
            ]
            fold_metric_names = (
                "average_precision",
                "roc_auc",
                "f1",
                "precision",
                "sensitivity",
                "specificity",
                "accuracy",
                "brier_score",
                "threshold",
            )
            macro_metrics = {
                key: (
                    float(np.mean([float(metrics[key]) for metrics in repeat_fold_metrics if metrics.get(key) is not None]))
                    if any(metrics.get(key) is not None for metrics in repeat_fold_metrics)
                    else None
                )
                for key in fold_metric_names
            }
            repeat_summaries[str(seed)] = {
                "fold_count": int(len(repeat_fold_metrics)),
                "metric_aggregation": "unweighted mean across the three outer score folds",
                "out_of_fold_metrics": macro_metrics,
                "fold_metric_distributions": {
                    key: _describe(
                        [float(metrics[key]) for metrics in repeat_fold_metrics if metrics.get(key) is not None]
                    )
                    for key in fold_metric_names
                },
                "thresholds": [
                    float(row["threshold"])
                    for row in model_folds
                    if row["seed"] == seed
                ],
                "group_bootstrap": bootstrap_results[model_name][str(seed)],
            }
        repeat_ap = [
            repeat_summaries[str(seed)]["out_of_fold_metrics"]["average_precision"]
            for seed in OUTER_SEEDS
        ]
        repeat_roc = [
            repeat_summaries[str(seed)]["out_of_fold_metrics"]["roc_auc"]
            for seed in OUTER_SEEDS
        ]
        summary[model_name] = {
            "repeat_results": repeat_summaries,
            "mean_repeat_average_precision": float(np.mean(repeat_ap)),
            "mean_repeat_roc_auc": float(np.mean(repeat_roc)),
            "mean_repeat_f1": float(
                np.mean(
                    [
                        repeat_summaries[str(seed)]["out_of_fold_metrics"]["f1"]
                        for seed in OUTER_SEEDS
                    ]
                )
            ),
        }
    ap_values = {
        model: values["mean_repeat_average_precision"]
        for model, values in summary.items()
    }
    ranks = pd.Series(ap_values).rank(method="average", ascending=False)
    for model_name in MODEL_NAMES:
        summary[model_name]["mean_repeat_average_precision_rank"] = float(ranks[model_name])
        first_place_count = 0
        for seed in OUTER_SEEDS:
            best_repeat_ap = max(
                summary[name]["repeat_results"][str(seed)]["out_of_fold_metrics"]["average_precision"]
                for name in MODEL_NAMES
            )
            model_repeat_ap = summary[model_name]["repeat_results"][str(seed)]["out_of_fold_metrics"][
                "average_precision"
            ]
            first_place_count += int(np.isclose(model_repeat_ap, best_repeat_ap))
        summary[model_name]["first_place_repeat_count"] = first_place_count
    return summary


def _save_figure(
    output_path: Path,
    summary: dict[str, Any],
) -> None:
    names = list(MODEL_NAMES)
    labels = [name.replace("_", " ") for name in names]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        ("average_precision", "roc_auc", "f1"),
        ("Average precision", "ROC-AUC", "F1 at inner-OOF threshold"),
    ):
        repeat_means = []
        for name in names:
            values = [
                summary[name]["repeat_results"][str(seed)]["out_of_fold_metrics"][metric]
                for seed in OUTER_SEEDS
            ]
            repeat_means.append(values)
        axis.boxplot(repeat_means, labels=labels, showmeans=True)
        axis.set_title(title)
        axis.set_ylim(0, 1.02)
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Parkinson's training-only repeated nested group CV (3 seeds)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_evaluation(root: Path, run_root: Path) -> Path:
    root = root.resolve()
    protocol_path = root / "docs" / "research" / "protocols" / "PHASE-2C-PARKINSONS-EVALUATION-PROTOCOL.md"
    state_path = root / "docs" / "research" / "MASTER-RESEARCH-STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    protocol_hash = sha256_file(protocol_path)
    if state["phases"]["2C"]["protocol_sha256"] != protocol_hash:
        raise ValueError("Phase 2C protocol digest is not frozen in master state.")

    source_path = root / "data" / "external" / "uci_parkinsons_174.zip"
    prepared_path = root / "data" / "processed" / "uci_parkinsons.csv"
    preparation_report_path = root / "reports" / "public-disease-dataset-preparation.json"
    historical_report_path = root / "reports" / "public-disease-model-comparison.json"
    data_dir = root / "data" / "processed"
    models_dir = root / "models"
    implementation_paths = {
        "evaluator": Path(__file__).resolve(),
        "compare_models": root / "src" / "training" / "compare_models.py",
        "logistic_baseline": root / "src" / "training" / "logistic_baseline.py",
        "config": root / "src" / "training" / "config.py",
        "experiment_safety": root / "src" / "training" / "experiment_safety.py",
        "public_benchmark_preparation": root / "src" / "features" / "public_disease_benchmarks.py",
        "file_utils": root / "src" / "file_utils.py",
    }
    input_artifacts = {
        "protocol": protocol_path,
        "source_archive": source_path,
        "prepared_input": prepared_path,
        "preparation_report": preparation_report_path,
        "historical_comparison_report": historical_report_path,
        **implementation_paths,
        "requirements": root / "requirements.txt",
        "requirements_dev": root / "requirements-dev.txt",
    }
    for role, path in input_artifacts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 2C {role} input is missing: {path}")

    source_audit = _audit_source_and_data(
        source_path,
        prepared_path,
        preparation_report_path,
    )
    X_train, y_train, groups_train, training_metadata = _load_training_partition(
        data_dir,
        models_dir,
        historical_report_path,
    )
    if len(X_train.columns) != EXPECTED_FEATURES:
        raise ValueError("Historical training feature count differs from protocol v1.")
    fold_plan = _build_fold_plan(X_train, y_train, groups_train)
    fold_plan_metadata = _public_fold_plan(fold_plan)
    no_skill = _no_skill_baselines(y_train)
    if no_skill["no_skill_average_precision"] != 102 / 132:
        raise ValueError("Parkinson training prevalence differs from the frozen protocol.")

    run = VersionedRun(
        root=run_root,
        experiment_id=EXPERIMENT_ID,
        workflow_type="nested_grouped_parkinsons_evaluation",
        dataset_id="uci_parkinsons",
        input_artifacts=input_artifacts,
        output_artifact_paths={
            "source_audit": "input_audit.json",
            "fold_plan": "fold_plan.json",
            "no_skill_baselines": "no_skill_baselines.json",
            "inner_oof_predictions": "inner_oof_predictions.csv",
            "outer_oof_predictions": "outer_oof_predictions.csv",
            "fold_metrics": "fold_metrics.json",
            "group_bootstrap": "group_bootstrap_intervals.json",
            "reliability": "reliability_bins.json",
            "summary": "summary.json",
            "figure": "figures/phase2c-overview.png",
            "models": "model_artifacts/",
            "protocol_snapshot": "protocol.snapshot.md",
        },
        metadata={
            "source_dataset_version": "UCI Parkinsons archive 174, DOI 10.24432/C59C74",
            "source_checksum": source_audit["source_archive_sha256"],
            "prepared_input_checksum": source_audit["prepared_input_sha256"],
            "protocol_sha256": protocol_hash,
            "target_definition": "status: 1=Parkinson's, 0=healthy",
            "feature_schema": source_audit["columns"],
            "excluded_features": ["name", "subject_id"],
            "split_strategy": (
                "Repeated nested StratifiedGroupKFold; 3 outer folds x 3 seeds, "
                "2 inner folds; historical training partition only"
            ),
            "split_fingerprints": {
                "historical_partition": training_metadata["historical_split_index_sha256"],
                "outer_inner_plan": fold_plan_metadata,
            },
            "random_seed": {
                "outer": list(OUTER_SEEDS),
                "inner_rule": "outer_seed * 10 + one_based_outer_fold",
                "bootstrap": BOOTSTRAP_SEED,
            },
            "model_family": list(MODEL_NAMES),
            "hyperparameters": {
                "logistic_c_grid": list(LOGISTIC_C_GRID),
                "other_families": "Existing compare_models._build_candidate fixed settings; grouped=True",
                "tree_workers": 1,
            },
            "selection_metric": "Inner grouped OOF F1 selects threshold; Logistic C by mean inner-fold F1.",
            "calibration_configuration": "None; probabilities are uncalibrated estimator outputs.",
            "classification_threshold": "Per outer fold, selected by highest threshold among inner-OOF F1 ties.",
            "execution_status": "planned",
            "phase_status": "Exploratory; no final winner, no independent test.",
        },
    )
    try:
        run.output_path("protocol.snapshot.md").write_bytes(protocol_path.read_bytes())
        _write_json(run.output_path("input_audit.json"), source_audit | {"training": training_metadata})
        _write_json(run.output_path("fold_plan.json"), fold_plan_metadata)
        _write_json(run.output_path("no_skill_baselines.json"), no_skill)

        inner_prediction_records: list[dict[str, Any]] = []
        outer_prediction_records: list[dict[str, Any]] = []
        fold_results: list[dict[str, Any]] = []
        warnings_by_model: dict[str, int] = Counter()
        for fold in fold_plan:
            seed = int(fold["seed"])
            outer_number = int(fold["outer_fold"])
            fit_positions = fold["fit_positions"]
            score_positions = fold["score_positions"]
            X_outer = X_train.iloc[fit_positions]
            y_outer = y_train.iloc[fit_positions]
            groups_outer = groups_train.iloc[fit_positions]
            X_score = X_train.iloc[score_positions]
            y_score = y_train.iloc[score_positions]
            groups_score = groups_train.iloc[score_positions]
            inner_pairs = [
                (inner["fit_positions"], inner["score_positions"])
                for inner in fold["inner_folds"]
            ]
            for model_name in MODEL_NAMES:
                model_seed = seed + outer_number
                fit_warnings: list[dict[str, str]] = []
                search: GridSearchCV | None = None
                inner_models: list[Any] = []
                selected_params: dict[str, Any]
                if model_name == "logistic_regression":
                    base_model, _ = _build_candidate(
                        "uci_parkinsons",
                        model_name,
                        X_train.columns.tolist(),
                        y_outer,
                        model_seed,
                        grouped=True,
                    )
                    search = GridSearchCV(
                        estimator=base_model,
                        param_grid={"model__C": list(LOGISTIC_C_GRID)},
                        scoring="f1",
                        cv=inner_pairs,
                        n_jobs=1,
                        refit=True,
                        error_score="raise",
                        return_train_score=False,
                    )
                    with warnings.catch_warnings(record=True) as records:
                        warnings.simplefilter("always")
                        search.fit(X_outer, y_outer)
                    fit_warnings.extend(
                        {"category": record.category.__name__, "message": str(record.message)}
                        for record in records
                    )
                    selected_params = {
                        "model__C": float(search.best_params_["model__C"]),
                        "inner_mean_f1_by_C": {
                            str(value): float(mean)
                            for value, mean in zip(
                                LOGISTIC_C_GRID,
                                search.cv_results_["mean_test_score"],
                            )
                        },
                        "selected_mean_inner_f1": float(search.best_score_),
                    }
                    fitted = search.best_estimator_
                else:
                    base_model, parameters = _build_candidate(
                        "uci_parkinsons",
                        model_name,
                        X_train.columns.tolist(),
                        y_outer,
                        model_seed,
                        grouped=True,
                    )
                    if model_name in {"random_forest", "xgboost"}:
                        base_model.set_params(model__n_jobs=1)
                        parameters["n_jobs"] = 1
                    selected_params = dict(parameters)
                    for inner_fit, inner_score in inner_pairs:
                        model = clone(base_model)
                        fit_warnings.extend(
                            _fit_capture_warnings(
                                model,
                                X_outer.iloc[inner_fit],
                                y_outer.iloc[inner_fit],
                            )
                        )
                        inner_models.append(model)
                    fitted = clone(base_model)
                    fit_warnings.extend(_fit_capture_warnings(fitted, X_outer, y_outer))

                oof_scores = np.full(len(y_outer), np.nan, dtype=float)
                for inner_number, (inner_fit, inner_score) in enumerate(inner_pairs, start=1):
                    if search is not None:
                        inner_model = clone(fitted)
                        fit_warnings.extend(
                            _fit_capture_warnings(
                                inner_model,
                                X_outer.iloc[inner_fit],
                                y_outer.iloc[inner_fit],
                            )
                        )
                    else:
                        inner_model = inner_models[inner_number - 1]
                    scores, probabilities = _continuous_scores(
                        inner_model,
                        X_outer.iloc[inner_score],
                        "binary",
                    )
                    oof_scores[inner_score] = scores
                    for local_position, score, probability in zip(inner_score, scores, probabilities if probabilities is not None else [None] * len(scores)):
                        row_position = int(fit_positions[local_position])
                        inner_prediction_records.append(
                            {
                                "seed": seed,
                                "outer_fold": outer_number,
                                "model": model_name,
                                "row_index": int(X_train.index[row_position]),
                                "group": str(groups_train.iloc[row_position]),
                                "target": int(y_train.iloc[row_position]),
                                "score": float(score),
                                "probability": None if probability is None else float(probability),
                            }
                        )
                if not np.isfinite(oof_scores).all():
                    raise ValueError(
                        f"Inner OOF scores are incomplete or non-finite for {model_name}, "
                        f"seed={seed}, fold={outer_number}."
                    )
                threshold, threshold_rule = _best_f1_threshold(y_outer, oof_scores)
                scores, probabilities = _continuous_scores(fitted, X_score, "binary")
                metrics = _binary_metrics(
                    y_score.to_numpy(dtype=int),
                    scores,
                    probabilities,
                    threshold,
                )
                score_support = _partition_support(y_score, groups_score)
                metrics["score_group_count"] = score_support["groups"]
                metrics["score_class_group_counts"] = score_support["class_group_counts"]
                metrics["threshold_selection_rule"] = threshold_rule
                metrics["score_type"] = (
                    "positive-class probability"
                    if probabilities is not None
                    else "linear decision_function margin"
                )
                candidate_relative_path = (
                    f"model_artifacts/{model_name}/seed-{seed}-outer-{outer_number}.joblib"
                )
                model_path = run.output_path(candidate_relative_path)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(fitted, model_path)
                warnings_by_model[model_name] += len(fit_warnings)
                fold_results.append(
                    {
                        "seed": seed,
                        "outer_fold": outer_number,
                        "model": model_name,
                        "fit_rows": int(len(X_outer)),
                        "fit_groups": int(groups_outer.nunique()),
                        "score_rows": int(len(X_score)),
                        "score_groups": int(groups_score.nunique()),
                        "fit_index_sha256": fold["fit_index_sha256"],
                        "score_index_sha256": fold["score_index_sha256"],
                        "selected_parameters": selected_params,
                        "threshold": float(threshold),
                        "threshold_selection_rule": threshold_rule,
                        "fit_warnings": fit_warnings,
                        "metrics": metrics,
                        "model_artifact": candidate_relative_path,
                    }
                )
                for local_position, score, probability in zip(score_positions, scores, probabilities if probabilities is not None else [None] * len(scores)):
                    row_position = int(local_position)
                    outer_prediction_records.append(
                        {
                            "seed": seed,
                            "outer_fold": outer_number,
                            "model": model_name,
                            "row_index": int(X_train.index[row_position]),
                            "group": str(groups_train.iloc[row_position]),
                            "target": int(y_train.iloc[row_position]),
                            "score": float(score),
                            "probability": None if probability is None else float(probability),
                            "threshold": float(threshold),
                        }
                    )

        inner_predictions = pd.DataFrame(inner_prediction_records)
        outer_predictions = pd.DataFrame(outer_prediction_records)
        expected_outer_records = len(X_train) * len(OUTER_SEEDS) * len(MODEL_NAMES)
        if len(outer_predictions) != expected_outer_records:
            raise ValueError("Outer OOF predictions do not cover every training row/model/repeat.")
        if outer_predictions.duplicated(["seed", "model", "row_index"]).any():
            raise ValueError("A training row has multiple outer OOF predictions in a repeat.")
        inner_predictions.to_csv(run.output_path("inner_oof_predictions.csv"), index=False)
        outer_predictions.to_csv(run.output_path("outer_oof_predictions.csv"), index=False)
        _write_json(run.output_path("fold_metrics.json"), fold_results)

        bootstrap_results: dict[str, Any] = {model: {} for model in MODEL_NAMES}
        reliability_results: dict[str, Any] = {model: {} for model in MODEL_NAMES}
        for model_name in MODEL_NAMES:
            for seed in OUTER_SEEDS:
                repeat_rows = outer_predictions[
                    (outer_predictions["model"] == model_name)
                    & (outer_predictions["seed"] == seed)
                ].sort_values("row_index")
                probabilities = (
                    repeat_rows["probability"].to_numpy(dtype=float)
                    if repeat_rows["probability"].notna().all()
                    else None
                )
                bootstrap_results[model_name][str(seed)] = _group_bootstrap_intervals(
                    repeat_rows["target"].to_numpy(dtype=int),
                    repeat_rows["score"].to_numpy(dtype=float),
                    probabilities,
                    repeat_rows["threshold"].to_numpy(dtype=float),
                    repeat_rows["group"].to_numpy(),
                    repeat_rows["outer_fold"].to_numpy(dtype=int),
                    draws=BOOTSTRAP_DRAWS,
                    seed=BOOTSTRAP_SEED,
                )
                if probabilities is not None:
                    reliability_results[model_name][str(seed)] = _reliability_bins(
                        repeat_rows["target"].to_numpy(dtype=int),
                        probabilities,
                        repeat_rows["group"].to_numpy(),
                    )
        _write_json(run.output_path("group_bootstrap_intervals.json"), bootstrap_results)
        _write_json(run.output_path("reliability_bins.json"), reliability_results)
        summary = _aggregate_results(fold_results, bootstrap_results)
        _write_json(run.output_path("summary.json"), summary)
        _save_figure(
            run.output_path("figures/phase2c-overview.png"),
            summary,
        )

        run.update(
            {
                "execution_status": "completed",
                "field_status": {
                    **run.manifest["field_status"],
                    "source_dataset_version": "available",
                    "source_checksum": "available",
                    "prepared_input_checksum": "available",
                    "target_definition": "available",
                    "feature_schema": "available",
                    "excluded_features": "available",
                    "split_strategy": "available",
                    "split_fingerprints": "available",
                    "random_seed": "available",
                    "model_family": "available",
                    "hyperparameters": "available",
                    "selection_metric": "available",
                    "calibration_configuration": "available",
                    "classification_threshold": "available",
                },
                "warnings_by_model": dict(warnings_by_model),
                "outer_fold_count": int(len(fold_results)),
                "inner_fit_fold_count": int(len(fold_results) * INNER_FOLDS * len(MODEL_NAMES)),
                "model_artifact_count": int(len(fold_results)),
                "training_rows_per_repeat": int(len(X_train)),
                "historical_validation_and_test_scored": False,
                "final_winner_selected": False,
                "probability_calibration_fitted": False,
            }
        )
        run.verify_inputs_unchanged()
        return run.finalize("completed")
    except Exception as error:
        run.finalize("failed", error)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args(argv)
    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        raise FileNotFoundError(f"Experiment root directory does not exist: {run_root}")
    manifest_path = run_evaluation(Path(__file__).resolve().parents[2], run_root)
    print(f"Completed Phase 2C run: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
