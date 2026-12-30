"""Audit archived BRFSS 12-vs-15 feature results without model fitting or scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.features.brfss_2024 import (
    BRFSS_ACCESS_FEATURES,
    BRFSS_EXTENDED_FEATURES,
    BRFSS_FEATURES,
    BRFSS_SOURCE_REVISION,
    BRFSS_SOURCE_SHA256,
    BRFSS_TASKS,
)
from src.file_utils import sha256_file
from src.training.config import BRFSS_DATASET_NAMES
from src.training.experiment_safety import VersionedRun


EXPERIMENT_ID = "phase2d-brfss-feature-ablation-audit-v1"
PRIMARY_CANDIDATES = (
    "hist_gradient_boosting",
    "hist_gradient_boosting_access_features",
)
METRIC_KEYS = (
    "pr_auc",
    "roc_auc",
    "brier_score",
    "f1_at_0_5",
    "precision_at_0_5",
    "recall_at_0_5",
)
ESTIMATOR_PARAMETER_KEYS = (
    "learning_rate",
    "max_iter",
    "max_leaf_nodes",
    "l2_regularization",
    "class_weight",
    "early_stopping",
    "random_state",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _confusion_specificity(matrix: list[list[int | float]]) -> float:
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Archived binary confusion matrix must be 2-by-2.")
    true_negative = float(matrix[0][0])
    false_positive = float(matrix[0][1])
    support = true_negative + false_positive
    if support <= 0:
        raise ValueError("Cannot derive specificity from a confusion matrix without negatives.")
    return true_negative / support


def _metric_snapshot(model_result: dict[str, Any], split: str) -> dict[str, Any]:
    if split not in {"validation", "test"}:
        raise ValueError(f"Unsupported archived split: {split}")
    scores = model_result[split]
    confusion = scores["confusion_matrix_at_0_5"]
    selected = model_result[f"selected_threshold_{split}_metrics"]
    selected_confusion = selected.get("confusion_matrix")
    if selected_confusion is None:
        raise ValueError(f"Archived {split} threshold metrics have no confusion matrix.")
    output = {key: float(scores[key]) for key in METRIC_KEYS}
    output["specificity_at_0_5"] = _confusion_specificity(confusion)
    output["false_positive_rate_at_0_5"] = 1.0 - output["specificity_at_0_5"]
    output["selected_threshold"] = float(
        model_result["validation_selected_threshold"]["threshold"]
    )
    output["threshold_selection_rule"] = model_result["validation_selected_threshold"][
        "selection_rule"
    ]
    output["f1_at_validation_selected_threshold"] = float(selected["f1"])
    output["precision_at_validation_selected_threshold"] = float(selected["precision"])
    output["recall_at_validation_selected_threshold"] = float(selected["recall"])
    output["specificity_at_validation_selected_threshold"] = _confusion_specificity(
        selected_confusion
    )
    output["false_positive_rate_at_validation_selected_threshold"] = (
        1.0 - output["specificity_at_validation_selected_threshold"]
    )
    output["selected_threshold_confusion_matrix"] = selected_confusion
    output["fixed_0_5_confusion_matrix"] = confusion
    return output


def _metric_deltas(
    baseline: dict[str, Any],
    extended: dict[str, Any],
) -> dict[str, float]:
    delta: dict[str, float] = {}
    for key in (
        "pr_auc",
        "roc_auc",
        "brier_score",
        "f1_at_0_5",
        "precision_at_0_5",
        "recall_at_0_5",
        "specificity_at_0_5",
        "false_positive_rate_at_0_5",
        "f1_at_validation_selected_threshold",
        "precision_at_validation_selected_threshold",
        "recall_at_validation_selected_threshold",
        "specificity_at_validation_selected_threshold",
        "false_positive_rate_at_validation_selected_threshold",
    ):
        base_value = baseline[key]
        extended_value = extended[key]
        if not np.isfinite(base_value) or not np.isfinite(extended_value):
            raise ValueError(f"Non-finite archived comparison metric: {key}")
        delta[key] = float(extended_value - base_value)
    return delta


def _model_feature_names(model: Any, description: str) -> list[str]:
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(f"Saved {description} candidate does not expose fitted feature names.")
    return [str(column) for column in model.feature_names_in_]


def _inspect_candidate_pair(
    baseline_path: Path,
    extended_path: Path,
    weighted_path: Path,
) -> dict[str, Any]:
    baseline_model = joblib.load(baseline_path)
    extended_model = joblib.load(extended_path)
    weighted_model = joblib.load(weighted_path)
    baseline_features = _model_feature_names(baseline_model, "12-feature")
    extended_features = _model_feature_names(extended_model, "15-feature")
    weighted_features = _model_feature_names(weighted_model, "survey-weighted 15-feature")
    if baseline_features != list(BRFSS_FEATURES):
        raise ValueError("Saved baseline HGB feature names differ from the frozen 12-feature schema.")
    if extended_features != list(BRFSS_EXTENDED_FEATURES):
        raise ValueError("Saved access HGB feature names differ from the frozen 15-feature schema.")
    if weighted_features != list(BRFSS_EXTENDED_FEATURES):
        raise ValueError("Saved survey-weighted HGB feature names differ from the 15-feature schema.")
    if extended_features[: len(baseline_features)] != baseline_features:
        raise ValueError("The extended HGB schema does not preserve the baseline feature order.")

    baseline_params = baseline_model.named_steps["model"].get_params(deep=False)
    extended_params = extended_model.named_steps["model"].get_params(deep=False)
    common_parameters = {
        key: baseline_params[key]
        for key in ESTIMATOR_PARAMETER_KEYS
    }
    extended_common_parameters = {
        key: extended_params[key]
        for key in ESTIMATOR_PARAMETER_KEYS
    }
    if common_parameters != extended_common_parameters:
        raise ValueError("Saved core/access HGB estimators do not share the registered settings.")
    weighted_params = weighted_model.named_steps["model"].get_params(deep=False)
    if weighted_params["class_weight"] is not None:
        raise ValueError("Weighted sensitivity candidate unexpectedly retains class_weight.")

    return {
        "baseline_features": baseline_features,
        "extended_features": extended_features,
        "added_features": extended_features[len(baseline_features) :],
        "weighted_features": weighted_features,
        "shared_hgb_parameters": common_parameters,
        "weighted_hgb_class_weight": weighted_params["class_weight"],
        "pipeline_metadata_only": True,
        "prediction_or_scoring_called": False,
    }


def _audit_task(
    result: dict[str, Any],
    config: dict[str, Any],
    candidate_metadata: dict[str, Any],
) -> dict[str, Any]:
    dataset_name = result["dataset"]
    if dataset_name not in BRFSS_DATASET_NAMES or config.get("dataset") != dataset_name:
        raise ValueError(f"Unexpected or mismatched BRFSS task: {dataset_name}")
    if config.get("input_sha256") is None or config.get("split_index_sha256") is None:
        raise ValueError(f"Saved BRFSS config lacks input/split fingerprints: {dataset_name}")
    if set(config["split_index_sha256"]) != {"train", "validation", "test"}:
        raise ValueError(f"Saved BRFSS split fingerprints are incomplete: {dataset_name}")
    models = result["models"]
    if not all(name in models for name in PRIMARY_CANDIDATES):
        raise ValueError(f"Archived comparison is missing a primary HGB candidate: {dataset_name}")
    baseline_result = models[PRIMARY_CANDIDATES[0]]
    extended_result = models[PRIMARY_CANDIDATES[1]]
    additional = extended_result.get("additional_features")
    if additional != list(BRFSS_ACCESS_FEATURES):
        raise ValueError(f"Archived access candidate features differ from protocol: {dataset_name}")
    if baseline_result.get("parameters") != extended_result.get("parameters"):
        raise ValueError(f"Archived HGB parameter records differ for {dataset_name}")
    baseline_rule = baseline_result["validation_selected_threshold"]["selection_rule"]
    extended_rule = extended_result["validation_selected_threshold"]["selection_rule"]
    if baseline_rule != extended_rule:
        raise ValueError(f"Archived threshold-selection procedures differ: {dataset_name}")

    snapshots = {}
    deltas = {}
    for split in ("validation", "test"):
        baseline_snapshot = _metric_snapshot(baseline_result, split)
        extended_snapshot = _metric_snapshot(extended_result, split)
        snapshots[split] = {
            "baseline_12_feature": baseline_snapshot,
            "extended_15_feature": extended_snapshot,
        }
        deltas[split] = _metric_deltas(baseline_snapshot, extended_snapshot)
    split_row_count = sum(
        int(class_count)
        for split_counts in config["split_class_counts"].values()
        for class_count in split_counts.values()
    )
    if int(result["rows_used"]) != split_row_count:
        raise ValueError(f"Archived BRFSS row count differs from split metadata: {dataset_name}")

    weighted = models["hist_gradient_boosting_survey_weighted"]
    logistic = models["logistic_regression"]
    return {
        "dataset": dataset_name,
        "target_source": BRFSS_TASKS[dataset_name]["target_source"],
        "positive_label": BRFSS_TASKS[dataset_name]["positive_label"],
        "valid_target_codes": BRFSS_TASKS[dataset_name]["valid_codes"],
        "excluded_target_codes": BRFSS_TASKS[dataset_name]["excluded_codes"],
        "rows_used": int(result["rows_used"]),
        "class_prevalence": float(result["class_prevalence"]),
        "split_index_sha256": dict(config["split_index_sha256"]),
        "prepared_input_sha256": config["input_sha256"],
        "selection_metric": result["validation_selection_metric"],
        "historical_validation_winner": result["validation_pr_auc_winner"],
        "baseline_vs_access": snapshots,
        "access_minus_baseline_deltas": deltas,
        "feature_metadata": candidate_metadata,
        "additional_feature_missingness": result["feature_group_eda"],
        "logistic_12_feature_reference": {
            "validation_pr_auc": float(logistic["validation"]["pr_auc"]),
            "test_pr_auc": float(logistic["test"]["pr_auc"]),
            "not_part_of_controlled_hgb_contrast": True,
        },
        "survey_weighted_15_feature_sensitivity": {
            "parameters": weighted["parameters"],
            "archived_evaluation": weighted["evaluation"],
            "not_part_of_controlled_hgb_contrast": True,
        },
        "test_metrics_are_archived_not_new": True,
    }


def audit_report(report: dict[str, Any], configs: dict[str, dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(BRFSS_DATASET_NAMES):
        raise ValueError("Archived BRFSS comparison must contain exactly three task results.")
    if report.get("test_set_used_for_selection") is not False:
        raise ValueError("Archived BRFSS report does not attest that test data were excluded from selection.")
    by_name = {item.get("dataset"): item for item in results}
    if set(by_name) != set(BRFSS_DATASET_NAMES):
        raise ValueError("Archived BRFSS task names do not match the registered task set.")
    audited = [
        _audit_task(by_name[name], configs[name], candidates[name])
        for name in BRFSS_DATASET_NAMES
    ]
    return {
        "audit_type": "retrospective_archived_feature_ablation",
        "new_model_fits": 0,
        "new_predictions": 0,
        "new_validation_or_test_scores": 0,
        "test_metrics_are_historical": True,
        "primary_contrast": {
            "baseline": "unweighted HistGradientBoosting; 12 baseline features",
            "extended": "unweighted HistGradientBoosting; same settings plus three access/checkup features",
            "delta_direction": "extended minus baseline",
            "not_causal": True,
        },
        "datasets": audited,
    }


def run_audit(root: Path, run_root: Path) -> Path:
    root = root.resolve()
    protocol_path = root / "docs" / "research" / "protocols" / "PHASE-2D-BRFSS-FEATURE-ABLATION-AUDIT-PROTOCOL.md"
    state_path = root / "docs" / "research" / "MASTER-RESEARCH-STATE.json"
    protocol_hash = sha256_file(protocol_path)
    state = _read_json(state_path)
    if state["phases"]["2D"]["protocol_sha256"] != protocol_hash:
        raise ValueError("Phase 2D audit protocol digest is not frozen in master state.")

    source_path = root / "data" / "external" / "brfss_2024.parquet"
    eda_path = root / "reports" / "brfss-2024-eda.json"
    report_path = root / "reports" / "brfss-model-comparison.json"
    markdown_report_path = root / "docs" / "reports" / "brfss-model-comparison.md"
    code_paths = {
        "audit_script": Path(__file__).resolve(),
        "comparison_implementation": root / "src" / "training" / "compare_brfss_models.py",
        "feature_preparation": root / "src" / "features" / "brfss_2024.py",
        "training_config": root / "src" / "training" / "config.py",
        "logistic_baseline": root / "src" / "training" / "logistic_baseline.py",
        "experiment_safety": root / "src" / "training" / "experiment_safety.py",
        "file_utils": root / "src" / "file_utils.py",
    }
    input_artifacts: dict[str, Path] = {
        "protocol": protocol_path,
        "source_dataset": source_path,
        "eda_report": eda_path,
        "comparison_json": report_path,
        "comparison_markdown": markdown_report_path,
        **code_paths,
        "requirements": root / "requirements.txt",
        "requirements_dev": root / "requirements-dev.txt",
    }
    configs: dict[str, dict[str, Any]] = {}
    candidates: dict[str, dict[str, Any]] = {}
    for dataset_name in BRFSS_DATASET_NAMES:
        model_dir = root / "models" / dataset_name
        data_path = root / "data" / "processed" / f"{dataset_name}.csv"
        config_path = model_dir / "train_config.json"
        schema_path = model_dir / "feature_schema.json"
        for role, path in (
            ("prepared_input", data_path),
            ("train_config", config_path),
            ("feature_schema", schema_path),
        ):
            input_artifacts[f"{dataset_name}_{role}"] = path
        configs[dataset_name] = _read_json(config_path)
        candidates[dataset_name] = {}
        for model_key, filename in (
            ("baseline", "hist_gradient_boosting_candidate.joblib"),
            ("access", "hist_gradient_boosting_access_candidate.joblib"),
            ("weighted", "hist_gradient_boosting_survey_weighted_candidate.joblib"),
        ):
            candidate_path = model_dir / filename
            input_artifacts[f"{dataset_name}_{model_key}_candidate"] = candidate_path

    for role, path in input_artifacts.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 2D audit input {role} is missing: {path}")
    source_hash = sha256_file(source_path)
    if source_hash != BRFSS_SOURCE_SHA256:
        raise ValueError("BRFSS 2024 source parquet hash differs from the pinned source.")
    eda = _read_json(eda_path)
    if eda.get("source", {}).get("derived_file_sha256") != source_hash:
        raise ValueError("BRFSS EDA report source hash differs from the pinned parquet.")
    for dataset_name, config in configs.items():
        if sha256_file(input_artifacts[f"{dataset_name}_prepared_input"]) != config["input_sha256"]:
            raise ValueError(f"Prepared BRFSS input hash differs from saved config: {dataset_name}")
        saved_schema = _read_json(input_artifacts[f"{dataset_name}_feature_schema"])
        if saved_schema.get("feature_columns") != list(BRFSS_EXTENDED_FEATURES):
            raise ValueError(f"Saved BRFSS serving schema differs from the 15-feature profile: {dataset_name}")
        candidates[dataset_name] = _inspect_candidate_pair(
            root / "models" / dataset_name / "hist_gradient_boosting_candidate.joblib",
            root / "models" / dataset_name / "hist_gradient_boosting_access_candidate.joblib",
            root / "models" / dataset_name / "hist_gradient_boosting_survey_weighted_candidate.joblib",
        )

    archived_report = _read_json(report_path)
    audit = audit_report(archived_report, configs, candidates)
    run = VersionedRun(
        root=run_root,
        experiment_id=EXPERIMENT_ID,
        workflow_type="brfss_archived_feature_ablation_audit",
        dataset_id=list(BRFSS_DATASET_NAMES),
        input_artifacts=input_artifacts,
        output_artifact_paths={"audit": "archived_feature_ablation_audit.json"},
        metadata={
            "source_dataset_version": f"BRFSS 2024 pinned revision {BRFSS_SOURCE_REVISION}",
            "source_checksum": source_hash,
            "prepared_input_checksum": {
                name: configs[name]["input_sha256"]
                for name in BRFSS_DATASET_NAMES
            },
            "target_definition": {
                name: BRFSS_TASKS[name]["target_source"]
                for name in BRFSS_DATASET_NAMES
            },
            "feature_schema": {
                "baseline": list(BRFSS_FEATURES),
                "extended": list(BRFSS_EXTENDED_FEATURES),
            },
            "excluded_features": ["_LLCPWT"],
            "split_strategy": "historical train_config fingerprints; read-only audit; no row-level scoring",
            "split_fingerprints": {
                name: configs[name]["split_index_sha256"]
                for name in BRFSS_DATASET_NAMES
            },
            "random_seed": {
                name: configs[name]["settings"]["random_state"]
                for name in BRFSS_DATASET_NAMES
            },
            "model_family": "HistGradientBoosting; archived 12-vs-15 feature candidates",
            "hyperparameters": {
                name: candidates[name]["shared_hgb_parameters"]
                for name in BRFSS_DATASET_NAMES
            },
            "selection_metric": "Archived validation PR-AUC; no new selection",
            "calibration_configuration": "None fitted or audited as part of the feature contrast.",
            "classification_threshold": "Archived validation-selected thresholds quoted only as operating points.",
            "protocol_sha256": protocol_hash,
            "historical_test_metrics_used": "Archived values only; no new test metric calculated.",
            "new_model_fits": 0,
            "new_predictions": 0,
            "new_test_scores": 0,
            "field_status": {
                "source_dataset_version": "available",
                "source_checksum": "available",
                "prepared_input_checksum": "available_per_dataset",
                "target_definition": "available",
                "feature_schema": "available",
                "excluded_features": "available",
                "split_strategy": "available",
                "random_seed": "available_per_dataset",
                "model_family": "available",
                "selection_metric": "available",
                "calibration_configuration": "not_applicable",
                "classification_threshold": "available_archived_only",
            },
        },
        protected_input_directories=[root / "data", root / "models"],
    )
    try:
        output_path = run.output_path("archived_feature_ablation_audit.json")
        output_path.write_text(
            json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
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
    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        raise FileNotFoundError(f"Experiment root directory does not exist: {run_root}")
    manifest_path = run_audit(Path(__file__).resolve().parents[2], run_root)
    print(f"Completed Phase 2D archived audit: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
