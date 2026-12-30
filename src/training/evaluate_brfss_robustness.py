"""Run nested, training-partition-only robustness evaluation for BRFSS HGB profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.features.brfss_2024 import (
    BRFSS_EXTENDED_FEATURES,
    BRFSS_FEATURES,
    BRFSS_INPUT_COLUMNS,
    BRFSS_SOURCE_REVISION,
    BRFSS_SOURCE_SHA256,
    BRFSS_TASKS,
    prepare_brfss_features,
)
from src.file_utils import sha256_file
from src.training.compare_brfss_models import _build_hist_gradient_boosting_pipeline
from src.training.config import BRFSS_DATASET_NAMES, DATASET_CONFIGS
from src.training.experiment_safety import VersionedRun
from src.training.logistic_baseline import _index_sha256, _select_brfss_thresholds


EXPERIMENT_ID = "phase2e-brfss-training-robustness-v1"
REPEAT_SEEDS = (42, 101, 211)
OUTER_FOLDS = 3
INNER_FOLDS = 2
INNER_SEED_OFFSET = 1000
PROFILE_COLUMNS = {
    "baseline_12_feature": BRFSS_FEATURES,
    "extended_15_feature": BRFSS_EXTENDED_FEATURES,
}
SUMMARY_METRICS = (
    "average_precision",
    "roc_auc",
    "brier_score",
    "f1_at_0_5",
    "precision_at_0_5",
    "recall_at_0_5",
    "specificity_at_0_5",
    "f1_at_inner_selected_threshold",
    "precision_at_inner_selected_threshold",
    "recall_at_inner_selected_threshold",
    "specificity_at_inner_selected_threshold",
)


def _read_training_partition(
    prepared_path: Path,
    source_path: Path,
    dataset_name: str,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, dict[str, str], dict[str, int]]:
    target_column = DATASET_CONFIGS[dataset_name].target_column
    labels = pd.to_numeric(
        pd.read_csv(prepared_path, usecols=[target_column])[target_column],
        errors="coerce",
    )
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"Prepared BRFSS target contains missing or non-binary values: {dataset_name}")
    labels = labels.astype("int8").reset_index(drop=True)
    if len(labels) != sum(
        int(value)
        for split in config["split_class_counts"].values()
        for value in split.values()
    ):
        raise ValueError(f"Prepared target row count differs from config: {dataset_name}")

    seed = int(config["settings"]["random_state"])
    row_indices = np.arange(len(labels), dtype=np.int64)
    train_indices, temporary_indices = train_test_split(
        row_indices,
        train_size=float(config["settings"]["train_ratio"]),
        random_state=seed,
        stratify=labels.to_numpy(),
    )
    relative_validation_ratio = float(config["settings"]["val_ratio"]) / (
        float(config["settings"]["val_ratio"]) + float(config["settings"]["test_ratio"])
    )
    validation_indices, test_indices = train_test_split(
        temporary_indices,
        train_size=relative_validation_ratio,
        random_state=seed,
        stratify=labels.iloc[temporary_indices].to_numpy(),
    )
    split_indices = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    split_hashes = {
        name: _index_sha256(pd.Index(indices))
        for name, indices in split_indices.items()
    }
    if split_hashes != config["split_index_sha256"]:
        raise ValueError(f"Reconstructed historical split hashes differ: {dataset_name}")
    for split_name, indices in split_indices.items():
        counts = labels.iloc[indices].value_counts().to_dict()
        actual_counts = {str(label): int(count) for label, count in counts.items()}
        expected_counts = config["split_class_counts"][split_name]
        if actual_counts != expected_counts:
            raise ValueError(f"Reconstructed class counts differ for {dataset_name}/{split_name}")

    task = BRFSS_TASKS[dataset_name]
    source_target = pd.to_numeric(
        pd.read_parquet(source_path, columns=[task["target_source"]])[task["target_source"]],
        errors="coerce",
    )
    mapped_source_target = source_target.map(task["valid_codes"])
    valid_source_positions = np.flatnonzero(mapped_source_target.notna().to_numpy())
    valid_source_labels = mapped_source_target.iloc[valid_source_positions].astype("int8").to_numpy()
    if len(valid_source_positions) != len(labels):
        raise ValueError(f"Prepared/source eligible target row counts differ: {dataset_name}")
    if not np.array_equal(valid_source_labels, labels.to_numpy()):
        raise ValueError(f"Prepared/source cohort target ordering differs: {dataset_name}")
    selected_raw_positions = valid_source_positions[train_indices]
    selected_raw_set = set(int(position) for position in selected_raw_positions)
    parquet_file = pq.ParquetFile(source_path)
    selected_batches: list[pd.DataFrame] = []
    row_offset = 0
    for batch in parquet_file.iter_batches(
        batch_size=65536,
        columns=list(BRFSS_INPUT_COLUMNS),
    ):
        batch_end = row_offset + batch.num_rows
        local_positions = [
            position - row_offset
            for position in selected_raw_set
            if row_offset <= position < batch_end
        ]
        if local_positions:
            selected = batch.take(pa.array(local_positions, type=pa.int64())).to_pandas()
            selected.insert(
                0,
                "_phase2e_source_position",
                [row_offset + position for position in local_positions],
            )
            selected_batches.append(selected)
        row_offset = batch_end
    if row_offset != parquet_file.metadata.num_rows:
        raise ValueError(f"Source parquet row scan ended unexpectedly: {dataset_name}")
    if not selected_batches:
        raise ValueError(f"No historical training rows were materialized: {dataset_name}")
    source_training_rows = pd.concat(selected_batches, ignore_index=True)
    source_training_rows = source_training_rows.set_index("_phase2e_source_position").loc[
        selected_raw_positions
    ]
    source_training_rows.index = pd.Index(train_indices)
    expanded_training_features = prepare_brfss_features(
        source_training_rows,
        feature_columns=BRFSS_EXTENDED_FEATURES,
    )

    counts = labels.iloc[train_indices].value_counts().to_dict()
    return (
        expanded_training_features.reset_index(drop=True),
        labels.iloc[train_indices].reset_index(drop=True),
        split_hashes,
        {str(label): int(count) for label, count in counts.items()},
    )


def _specificity(matrix: list[list[int]]) -> float:
    negative_support = matrix[0][0] + matrix[0][1]
    if negative_support <= 0:
        raise ValueError("Cannot calculate specificity without negative-class support.")
    return float(matrix[0][0] / negative_support)


def _score_outer_fold(
    labels: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    if len(labels) != len(probabilities):
        raise ValueError("Outer-fold labels and probabilities have different lengths.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Outer-fold probabilities contain non-finite values.")
    default_predictions = (probabilities >= 0.5).astype("int8")
    selected_predictions = (probabilities >= threshold).astype("int8")
    default_matrix = confusion_matrix(labels, default_predictions, labels=[0, 1]).tolist()
    selected_matrix = confusion_matrix(labels, selected_predictions, labels=[0, 1]).tolist()
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "f1_at_0_5": float(f1_score(labels, default_predictions, zero_division=0)),
        "precision_at_0_5": float(precision_score(labels, default_predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(labels, default_predictions, zero_division=0)),
        "specificity_at_0_5": _specificity(default_matrix),
        "confusion_matrix_at_0_5": default_matrix,
        "inner_selected_threshold": float(threshold),
        "f1_at_inner_selected_threshold": float(
            f1_score(labels, selected_predictions, zero_division=0)
        ),
        "precision_at_inner_selected_threshold": float(
            precision_score(labels, selected_predictions, zero_division=0)
        ),
        "recall_at_inner_selected_threshold": float(
            recall_score(labels, selected_predictions, zero_division=0)
        ),
        "specificity_at_inner_selected_threshold": _specificity(selected_matrix),
        "confusion_matrix_at_inner_selected_threshold": selected_matrix,
    }


def _preflight_nested_support(labels: pd.Series) -> dict[str, int]:
    checked_outer = 0
    checked_inner = 0
    for seed in REPEAT_SEEDS:
        outer = StratifiedKFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=seed,
        )
        for fold_index, (outer_train, outer_score) in enumerate(
            outer.split(np.zeros(len(labels)), labels),
            start=0,
        ):
            for index_set in (outer_train, outer_score):
                if labels.iloc[index_set].nunique() != 2:
                    raise ValueError(f"Outer fold lacks both classes for seed {seed}, fold {fold_index}.")
            checked_outer += 1
            inner = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=seed + INNER_SEED_OFFSET + fold_index,
            )
            for inner_train, inner_score in inner.split(
                np.zeros(len(outer_train)),
                labels.iloc[outer_train],
            ):
                if (
                    labels.iloc[outer_train[inner_train]].nunique() != 2
                    or labels.iloc[outer_train[inner_score]].nunique() != 2
                ):
                    raise ValueError(
                        f"Inner fold lacks both classes for seed {seed}, fold {fold_index}."
                    )
                checked_inner += 1
    return {"outer_splits_checked": checked_outer, "inner_splits_checked": checked_inner}


def _run_task(
    dataset_name: str,
    features: pd.DataFrame,
    labels: pd.Series,
    input_hashes: dict[str, Any],
    class_counts: dict[str, int],
) -> dict[str, Any]:
    task_results: list[dict[str, Any]] = []
    fit_count = 0
    for repeat_index, seed in enumerate(REPEAT_SEEDS, start=1):
        outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
        outer_splits = list(outer.split(np.zeros(len(labels)), labels))
        for fold_index, (outer_train, outer_score) in enumerate(outer_splits):
            outer_train_labels = labels.iloc[outer_train].reset_index(drop=True)
            outer_score_labels = labels.iloc[outer_score].reset_index(drop=True)
            inner = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=seed + INNER_SEED_OFFSET + fold_index,
            )
            inner_splits = list(
                inner.split(np.zeros(len(outer_train_labels)), outer_train_labels)
            )
            for profile_name, feature_columns in PROFILE_COLUMNS.items():
                profile_features = features.loc[:, feature_columns]
                outer_train_features = profile_features.iloc[outer_train]
                outer_score_features = profile_features.iloc[outer_score]
                inner_oof_probabilities = np.empty(len(outer_train_labels), dtype=float)
                for inner_train, inner_score in inner_splits:
                    model = _build_hist_gradient_boosting_pipeline(
                        list(feature_columns),
                        random_state=seed,
                    )
                    model.fit(
                        outer_train_features.iloc[inner_train],
                        outer_train_labels.iloc[inner_train],
                    )
                    fit_count += 1
                    inner_oof_probabilities[inner_score] = model.predict_proba(
                        outer_train_features.iloc[inner_score]
                    )[:, 1]
                selected_threshold = _select_brfss_thresholds(
                    outer_train_labels,
                    inner_oof_probabilities,
                )["selected"]["threshold"]
                outer_model = _build_hist_gradient_boosting_pipeline(
                    list(feature_columns),
                    random_state=seed,
                )
                outer_model.fit(outer_train_features, outer_train_labels)
                fit_count += 1
                outer_probabilities = outer_model.predict_proba(outer_score_features)[:, 1]
                metrics = _score_outer_fold(
                    outer_score_labels,
                    outer_probabilities,
                    selected_threshold,
                )
                task_results.append(
                    {
                        "dataset": dataset_name,
                        "repeat": repeat_index,
                        "seed": seed,
                        "outer_fold": fold_index + 1,
                        "profile": profile_name,
                        "outer_training_rows": int(len(outer_train)),
                        "outer_scoring_rows": int(len(outer_score)),
                        "outer_training_class_counts": {
                            str(key): int(value)
                            for key, value in outer_train_labels.value_counts().items()
                        },
                        "outer_scoring_class_counts": {
                            str(key): int(value)
                            for key, value in outer_score_labels.value_counts().items()
                        },
                        "metrics": metrics,
                    }
                )
    expected_fit_count = len(REPEAT_SEEDS) * OUTER_FOLDS * len(PROFILE_COLUMNS) * (
        INNER_FOLDS + 1
    )
    if fit_count != expected_fit_count:
        raise RuntimeError(f"Unexpected fit count for {dataset_name}: {fit_count}")

    by_repeat: list[dict[str, Any]] = []
    for repeat_index, seed in enumerate(REPEAT_SEEDS, start=1):
        repeat_summary: dict[str, Any] = {
            "repeat": repeat_index,
            "seed": seed,
            "profiles": {},
        }
        for profile_name in PROFILE_COLUMNS:
            folds = [
                row
                for row in task_results
                if row["repeat"] == repeat_index and row["profile"] == profile_name
            ]
            repeat_summary["profiles"][profile_name] = {
                metric: float(
                    np.mean([row["metrics"][metric] for row in folds])
                )
                for metric in SUMMARY_METRICS
            }
        baseline = repeat_summary["profiles"]["baseline_12_feature"]
        extended = repeat_summary["profiles"]["extended_15_feature"]
        repeat_summary["paired_deltas_extended_minus_baseline"] = {
            metric: float(extended[metric] - baseline[metric])
            for metric in SUMMARY_METRICS
        }
        by_repeat.append(repeat_summary)

    profile_summaries: dict[str, Any] = {}
    delta_summaries: dict[str, Any] = {}
    for profile_name in PROFILE_COLUMNS:
        profile_summaries[profile_name] = {}
        for metric in SUMMARY_METRICS:
            repeat_values = [
                repeat["profiles"][profile_name][metric]
                for repeat in by_repeat
            ]
            profile_summaries[profile_name][metric] = {
                "mean_of_repeat_means": float(np.mean(repeat_values)),
                "minimum_repeat_mean": float(np.min(repeat_values)),
                "maximum_repeat_mean": float(np.max(repeat_values)),
                "repeat_means": repeat_values,
            }
    for metric in SUMMARY_METRICS:
        repeat_deltas = [
            repeat["paired_deltas_extended_minus_baseline"][metric]
            for repeat in by_repeat
        ]
        delta_summaries[metric] = {
            "mean_of_repeat_deltas": float(np.mean(repeat_deltas)),
            "minimum_repeat_delta": float(np.min(repeat_deltas)),
            "maximum_repeat_delta": float(np.max(repeat_deltas)),
            "repeat_deltas": repeat_deltas,
        }
    return {
        "dataset": dataset_name,
        "rows_in_original_training_partition": int(len(labels)),
        "original_training_class_counts": class_counts,
        "original_training_positive_prevalence": float(labels.mean()),
        "source_and_prepared_hashes": input_hashes,
        "split_index_sha256": input_hashes["split_index_sha256"],
        "preflight_support": _preflight_nested_support(labels),
        "outer_fold_results": task_results,
        "repeat_macro_means": by_repeat,
        "profile_repeat_ranges": profile_summaries,
        "paired_delta_repeat_ranges": delta_summaries,
        "fits_completed": fit_count,
        "test_or_historical_validation_scores": 0,
    }


def run_evaluation(root: Path, run_root: Path) -> Path:
    root = root.resolve()
    protocol_path = root / "docs" / "research" / "protocols" / "PHASE-2E-BRFSS-TRAINING-ROBUSTNESS-PROTOCOL.md"
    state_path = root / "docs" / "research" / "MASTER-RESEARCH-STATE.json"
    protocol_hash = sha256_file(protocol_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["phases"]["2E"]["protocol_sha256"] != protocol_hash:
        raise ValueError("Phase 2E protocol digest is not frozen in master state.")

    source_path = root / "data" / "external" / "brfss_2024.parquet"
    if sha256_file(source_path) != BRFSS_SOURCE_SHA256:
        raise ValueError("BRFSS source parquet differs from its pinned source hash.")
    phase2d_run = Path(state["phases"]["2D"]["run_root"])
    phase2d_audit_path = phase2d_run / "archived_feature_ablation_audit.json"
    phase2d_manifest_path = phase2d_run / "manifest.final.json"
    if sha256_file(phase2d_manifest_path) != state["phases"]["2D"]["run_manifest_sha256"]:
        raise ValueError("Phase 2D final manifest hash differs from master state.")
    phase2d_manifest = json.loads(phase2d_manifest_path.read_text(encoding="utf-8"))
    if (
        phase2d_manifest["execution_status"] != "completed"
        or phase2d_manifest["output_artifact_hashes"].get("archived_feature_ablation_audit.json")
        != state["phases"]["2D"]["audit_output_sha256"]
        or sha256_file(phase2d_audit_path) != state["phases"]["2D"]["audit_output_sha256"]
    ):
        raise ValueError("Phase 2D audit output does not match its completed manifest/state.")
    phase2d_report = root / state["phases"]["2D"]["report"]
    implementation_paths = {
        "robustness_evaluator": Path(__file__).resolve(),
        "brfss_comparison_implementation": root / "src" / "training" / "compare_brfss_models.py",
        "brfss_feature_preparation": root / "src" / "features" / "brfss_2024.py",
        "training_config": root / "src" / "training" / "config.py",
        "baseline_helpers": root / "src" / "training" / "logistic_baseline.py",
        "experiment_safety": root / "src" / "training" / "experiment_safety.py",
        "file_utils": root / "src" / "file_utils.py",
    }
    input_artifacts: dict[str, Path] = {
        "protocol": protocol_path,
        "source_parquet": source_path,
        "phase2d_audit_json": phase2d_audit_path,
        "phase2d_report": phase2d_report,
        **implementation_paths,
        "requirements": root / "requirements.txt",
        "requirements_dev": root / "requirements-dev.txt",
    }
    task_inputs: dict[str, dict[str, Any]] = {}
    for dataset_name in BRFSS_DATASET_NAMES:
        prepared_path = root / "data" / "processed" / f"{dataset_name}.csv"
        config_path = root / "models" / dataset_name / "train_config.json"
        schema_path = root / "models" / dataset_name / "feature_schema.json"
        input_artifacts[f"{dataset_name}_prepared_input"] = prepared_path
        input_artifacts[f"{dataset_name}_train_config"] = config_path
        input_artifacts[f"{dataset_name}_feature_schema"] = schema_path
        config = json.loads(config_path.read_text(encoding="utf-8"))
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if config["dataset"] != dataset_name:
            raise ValueError(f"Saved configuration task mismatch: {dataset_name}")
        if sha256_file(prepared_path) != config["input_sha256"]:
            raise ValueError(f"Prepared input hash differs from saved config: {dataset_name}")
        if schema["feature_columns"] != list(BRFSS_EXTENDED_FEATURES):
            raise ValueError(f"Saved feature schema differs from frozen 15-feature profile: {dataset_name}")
        task_inputs[dataset_name] = {
            "prepared_path": prepared_path,
            "config": config,
            "prepared_sha256": sha256_file(prepared_path),
        }
    for role, path in input_artifacts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 2E input {role} is missing: {path}")

    prepared_training: dict[str, tuple[pd.DataFrame, pd.Series, dict[str, str], dict[str, int]]] = {}
    for dataset_name, task_input in task_inputs.items():
        prepared_training[dataset_name] = _read_training_partition(
            task_input["prepared_path"],
            source_path,
            dataset_name,
            task_input["config"],
        )
        support = _preflight_nested_support(prepared_training[dataset_name][1])
        if support != {
            "outer_splits_checked": len(REPEAT_SEEDS) * OUTER_FOLDS,
            "inner_splits_checked": len(REPEAT_SEEDS) * OUTER_FOLDS * INNER_FOLDS,
        }:
            raise RuntimeError(f"Nested support preflight incomplete: {dataset_name}")

    run = VersionedRun(
        root=run_root,
        experiment_id=EXPERIMENT_ID,
        workflow_type="brfss_training_partition_nested_robustness",
        dataset_id=list(BRFSS_DATASET_NAMES),
        input_artifacts=input_artifacts,
        output_artifact_paths={"results": "training_robustness_results.json"},
        metadata={
            "source_dataset_version": f"BRFSS 2024 pinned revision {BRFSS_SOURCE_REVISION}",
            "source_checksum": BRFSS_SOURCE_SHA256,
            "prepared_input_checksum": {
                name: task_inputs[name]["prepared_sha256"]
                for name in BRFSS_DATASET_NAMES
            },
            "target_definition": {
                name: BRFSS_TASKS[name]["target_source"]
                for name in BRFSS_DATASET_NAMES
            },
            "feature_schema": {
                name: {
                    "baseline": list(BRFSS_FEATURES),
                    "extended": list(BRFSS_EXTENDED_FEATURES),
                }
                for name in BRFSS_DATASET_NAMES
            },
            "excluded_features": ["_LLCPWT", "historical validation/test predictor rows"],
            "split_strategy": "historical stratified split reconstructed from target-only labels; nested repeated stratified CV on training partition",
            "split_fingerprints": {
                name: prepared_training[name][2]
                for name in BRFSS_DATASET_NAMES
            },
            "random_seed": {
                "outer_repeats": list(REPEAT_SEEDS),
                "inner_fold_seed_offset": INNER_SEED_OFFSET,
            },
            "model_family": "HistGradientBoostingClassifier, matched 12/15 feature profiles",
            "hyperparameters": {
                "learning_rate": 0.1,
                "max_iter": 150,
                "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
                "class_weight": "balanced",
                "early_stopping": True,
            },
            "selection_metric": "Inner out-of-fold F1; highest threshold among ties",
            "calibration_configuration": "None",
            "classification_threshold": "Inner two-fold out-of-fold selected per outer training fold",
            "protocol_sha256": protocol_hash,
            "planned_fit_count": 162,
            "historical_validation_or_test_scoring": False,
            "field_status": {
                "source_dataset_version": "available",
                "source_checksum": "available",
                "prepared_input_checksum": "available_per_dataset",
                "target_definition": "available",
                "feature_schema": "available",
                "excluded_features": "available",
                "split_strategy": "available",
                "split_fingerprints": "available_per_dataset",
                "random_seed": "available",
                "model_family": "available",
                "hyperparameters": "available",
                "selection_metric": "available",
                "calibration_configuration": "not_applicable",
                "classification_threshold": "available_inner_oof",
            },
        },
        protected_input_directories=[root / "data", root / "models"],
    )
    try:
        results = {
            "protocol_sha256": protocol_hash,
            "experiment_id": EXPERIMENT_ID,
            "new_model_fits": 0,
            "new_training_partition_fits": 162,
            "historical_validation_or_test_scores": 0,
            "resampling": {
                "seeds": list(REPEAT_SEEDS),
                "outer_folds": OUTER_FOLDS,
                "inner_folds": INNER_FOLDS,
                "fit_count_per_task": 54,
                "fit_count_total": 162,
                "summary_scope": "per-fold and equal-weight macro mean per repeat; no pooled-fold inference",
            },
            "datasets": [],
        }
        for dataset_name in BRFSS_DATASET_NAMES:
            features, labels, split_hashes, class_counts = prepared_training[dataset_name]
            task_hashes = {
                "prepared_input_sha256": task_inputs[dataset_name]["prepared_sha256"],
                "source_sha256": BRFSS_SOURCE_SHA256,
                "split_index_sha256": split_hashes,
            }
            results["datasets"].append(
                _run_task(
                    dataset_name,
                    features,
                    labels,
                    task_hashes,
                    class_counts,
                )
            )
        if sum(item["fits_completed"] for item in results["datasets"]) != 162:
            raise RuntimeError("Total fit count differs from the frozen Phase 2E plan.")
        output_path = run.output_path("training_robustness_results.json")
        output_path.write_text(
            json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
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
    if not args.run_root.resolve().is_dir():
        raise FileNotFoundError(f"Experiment root directory does not exist: {args.run_root.resolve()}")
    manifest_path = run_evaluation(
        Path(__file__).resolve().parents[2],
        args.run_root.resolve(),
    )
    print(f"Completed Phase 2E training-only robustness run: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
