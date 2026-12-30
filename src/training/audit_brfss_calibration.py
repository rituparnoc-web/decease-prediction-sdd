"""Audit archived BRFSS calibration, thresholds, subgroup, and cross-year records."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from src.features.brfss_2024 import BRFSS_SOURCE_REVISION
from src.file_utils import sha256_file
from src.training.compare_brfss_models import build_markdown_report as build_comparison_markdown
from src.training.config import BRFSS_DATASET_NAMES
from src.training.experiment_safety import VersionedRun
from src.training.validate_brfss_external import build_markdown_report as build_external_markdown


EXPERIMENT_ID = "phase2g-brfss-calibration-threshold-audit-v2"
PROTOCOL_SHA256 = "da74621e0ff0ae71c0673a3126413af0b6cd0da62b82d48d4582d8b2ff0625b5"
ACCESS_FEATURES = ("PERSDOC3", "MEDCOST1", "CHECKUP1")
METRIC_NAMES = ("roc_auc", "pr_auc", "brier_score")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_range(value: Any, minimum: float = 0.0, maximum: float = 1.0) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and minimum <= float(value) <= maximum


def _validate_confusion(matrix: Any, expected_total: float | None = None) -> float:
    _require(
        isinstance(matrix, list)
        and len(matrix) == 2
        and all(isinstance(row, list) and len(row) == 2 for row in matrix),
        "Confusion matrix must be 2x2.",
    )
    cells = [float(value) for row in matrix for value in row]
    _require(all(math.isfinite(value) and value >= 0 for value in cells), "Confusion matrix has invalid cells.")
    total = sum(cells)
    if expected_total is not None:
        _require(math.isclose(total, expected_total, rel_tol=1e-10, abs_tol=1e-7), "Confusion matrix total differs.")
    return total


def _operating_summary(
    record: dict[str, Any],
    threshold_override: float | None = None,
) -> dict[str, Any]:
    matrix = record["confusion_matrix"]
    _validate_confusion(matrix)
    true_negative, false_positive = matrix[0]
    negative_total = float(true_negative) + float(false_positive)
    specificity = float(true_negative) / negative_total if negative_total else None
    return {
        "threshold": record.get("threshold", threshold_override),
        "f1": record["f1"],
        "precision": record["precision"],
        "recall": record["recall"],
        "specificity_from_archived_confusion": specificity,
        "confusion_matrix": matrix,
    }


def _validate_bins(bins: Any, eligible_rows: int, weighted: bool) -> float:
    _require(isinstance(bins, list) and 0 < len(bins) <= 10, "Calibration-bin count is outside 1..10.")
    row_total = 0
    weight_total = 0.0
    for row in bins:
        _require(isinstance(row, dict), "Calibration-bin entry must be an object.")
        records = int(row["records"])
        _require(records > 0, "Calibration bins must contain records.")
        row_total += records
        predicted = row["mean_predicted_probability"]
        observed = row["observed_positive_rate"]
        weight_sum = float(row["weight_sum"])
        _require(_finite_range(predicted) and _finite_range(observed), "Calibration-bin rates must be finite probabilities.")
        _require(math.isfinite(weight_sum) and weight_sum > 0, "Calibration-bin weight sum must be finite and positive.")
        if not weighted:
            _require(math.isclose(weight_sum, records, rel_tol=0.0, abs_tol=1e-9), "Unweighted bin weight must equal record count.")
        weight_total += weight_sum
    _require(row_total == eligible_rows, "Calibration-bin records do not sum to eligible N.")
    return weight_total


def _validate_subgroup_records(
    groups: Any,
    test_rows: int,
) -> dict[str, Any]:
    _require(isinstance(groups, dict) and {"sex", "age_band"}.issubset(groups), "Archived test subgroup fields are missing.")
    coverage = {}
    for grouping, records in groups.items():
        _require(bool(isinstance(records, dict) and records), f"Subgroup set is empty: {grouping}")
        row_sum = 0
        for label, item in records.items():
            rows = int(item["rows"])
            positives = int(item["positive_count"])
            _require(0 <= positives <= rows, f"Invalid subgroup support: {grouping}/{label}")
            row_sum += rows
            prevalence = item["positive_prevalence"]
            if rows:
                _require(
                    math.isclose(float(prevalence), positives / rows, rel_tol=1e-12, abs_tol=1e-12),
                    f"Subgroup prevalence arithmetic differs: {grouping}/{label}",
                )
            else:
                _require(prevalence is None, f"Empty subgroup prevalence must be null: {grouping}/{label}")
            for name in ("f1", "precision", "recall"):
                _require(item[name] is None or _finite_range(item[name]), f"Invalid subgroup {name}: {grouping}/{label}")
            for name in ("roc_auc", "pr_auc"):
                _require(item[name] is None or _finite_range(item[name]), f"Invalid subgroup {name}: {grouping}/{label}")
            _require(
                (item["roc_auc"] is None and item["pr_auc"] is None)
                or (positives > 0 and positives < rows),
                f"Subgroup discrimination metrics lack both classes: {grouping}/{label}",
            )
        _require(row_sum <= test_rows, f"Subgroup coverage exceeds test size: {grouping}")
        coverage[grouping] = {
            "rows_covered": row_sum,
            "test_rows": test_rows,
            "coverage_fraction": row_sum / test_rows if test_rows else None,
        }
    return coverage


def _numeric_lines(markdown: str) -> list[str]:
    return [
        line.strip()
        for line in markdown.splitlines()
        if re.search(r"(?<![A-Za-z])[-+]?\d+(?:[,.]\d+)*(?:%|\b)", line)
    ]


def _audit_task(
    task: str,
    comparison: dict[str, Any],
    metrics: dict[str, Any],
    config: dict[str, Any],
    schema: dict[str, Any],
    selected_model_path: Path,
    external: dict[str, Any],
) -> dict[str, Any]:
    _require(comparison["dataset"] == task and config["dataset"] == task, f"Task identity differs: {task}")
    model_records = comparison["models"]
    expected_candidates = {
        "logistic_regression",
        "hist_gradient_boosting",
        "hist_gradient_boosting_access_features",
        "hist_gradient_boosting_survey_weighted",
    }
    _require(set(model_records) == expected_candidates, f"Unexpected candidate set: {task}")
    unweighted_winner = max(
        ("logistic_regression", "hist_gradient_boosting", "hist_gradient_boosting_access_features"),
        key=lambda name: model_records[name]["validation"]["pr_auc"],
    )
    calibration = comparison["calibration_analysis"]
    reported_winner = (
        f"{unweighted_winner}_sigmoid_calibrated"
        if calibration["promoted"]
        else unweighted_winner
    )
    _require(
        comparison["validation_pr_auc_winner"] == reported_winner,
        f"Validation PR-AUC winner differs: {task}",
    )
    _require(
        calibration == metrics["calibration"]
        and metrics["calibration"] == config["calibration"],
        f"Calibration records differ: {task}",
    )
    _require(
        calibration["method"] == "sigmoid"
        and calibration["fit_partition"] == "training only"
        and calibration["cross_validation_folds"] == 3,
        f"Calibration design metadata differs: {task}",
    )
    expected_promotion = (
        calibration["calibrated_validation_brier"]
        < calibration["uncalibrated_validation_brier"]
    )
    _require(calibration["promoted"] is expected_promotion, f"Calibration promotion rule differs: {task}")
    _require(
        metrics["model_family"] == f"{unweighted_winner}_sigmoid_calibrated"
        and config["selected_model"] == metrics["model_family"],
        f"Serving model family differs from calibration promotion: {task}",
    )
    _require(
        config["model_selection_metric"] == "validation PR-AUC"
        and comparison["validation_selection_metric"] == "PR-AUC",
        f"Model selection basis differs: {task}",
    )
    _require(
        schema["feature_columns"] == config["selected_features"],
        f"Serving schema and selected feature list differ: {task}",
    )
    _require(
        selected_model_path.is_file()
        and selected_model_path.name == config["serving_pipeline_file"],
        f"Selected serving pipeline path differs: {task}",
    )

    thresholds = config["decision_thresholds"]
    selected_threshold = thresholds["selected"]["threshold"]
    precision_threshold = thresholds["precision_oriented_candidate"]["threshold"]
    threshold_analysis = metrics["threshold_analysis"]
    _require(threshold_analysis["default_threshold"] == 0.5, f"Default threshold differs: {task}")
    selected = threshold_analysis["selected"]
    precision_candidate = threshold_analysis["precision_oriented_candidate"]
    _require(
        selected["threshold"] == selected_threshold
        and selected["selection_rule"] == thresholds["selected"]["selection_rule"],
        f"Selected threshold/config differs: {task}",
    )
    _require(
        precision_candidate["threshold"] == precision_threshold
        and precision_candidate["validation_recall_floor"]
        == thresholds["precision_oriented_candidate"]["validation_recall_floor"],
        f"Precision-oriented threshold/config differs: {task}",
    )
    split_counts = config["split_class_counts"]
    for split_name in ("validation", "test"):
        expected_rows = sum(int(value) for value in split_counts[split_name].values())
        _require(expected_rows > 0, f"Missing {split_name} support: {task}")
        _validate_confusion(selected[split_name]["confusion_matrix"], expected_rows)
        _validate_confusion(precision_candidate[split_name]["confusion_matrix"], expected_rows)
        for result in (selected[split_name], precision_candidate[split_name]):
            for metric in ("f1", "precision", "recall", "specificity"):
                if metric in result:
                    _require(_finite_range(result[metric]), f"Invalid threshold {metric}: {task}/{split_name}")
    test_rows = sum(int(value) for value in split_counts["test"].values())
    _validate_confusion(metrics["test"]["confusion_matrix"], test_rows)
    _require(_finite_range(metrics["test"]["f1"]), f"Invalid default-threshold F1: {task}")
    _require(_finite_range(metrics["test"]["precision"]), f"Invalid default-threshold precision: {task}")
    _require(_finite_range(metrics["test"]["recall"]), f"Invalid default-threshold recall: {task}")
    subgroup_coverage = _validate_subgroup_records(metrics["test_subgroup_metrics"], test_rows)
    _require(comparison["test_subgroup_metrics"] == metrics["test_subgroup_metrics"], f"Subgroup records differ: {task}")

    missingness = comparison["feature_group_eda"]
    _require(set(missingness) == set(ACCESS_FEATURES), f"Access-feature missingness set differs: {task}")
    missingness_summary = {}
    for feature, record in missingness.items():
        code_counts = record["valid_code_counts"]
        denominator = sum(int(value) for value in code_counts.values())
        missing_count = int(record["missing_count"])
        _require(denominator > 0 and 0 <= missing_count <= denominator, f"Invalid missingness support: {task}/{feature}")
        _require(int(code_counts.get("nan", 0)) == missing_count, f"Missing count differs from NaN code count: {task}/{feature}")
        expected_percent = missing_count / denominator * 100
        _require(
            math.isclose(float(record["missing_percent"]), expected_percent, rel_tol=0.0, abs_tol=1e-10),
            f"Missing percentage arithmetic differs: {task}/{feature}",
        )
        missingness_summary[feature] = {
            "missing_count": missing_count,
            "denominator": denominator,
            "missing_percent": float(record["missing_percent"]),
            "valid_code_counts": code_counts,
        }

    _require(
        external["model_family"] == metrics["model_family"]
        and external["model_file"] == selected_model_path.name,
        f"External-year model identity differs: {task}",
    )
    expected_external_hashes = {
        "model_sha256": sha256_file(selected_model_path),
        "train_config_sha256": sha256_file(selected_model_path.parent / "train_config.json"),
        "feature_schema_sha256": sha256_file(selected_model_path.parent / "feature_schema.json"),
    }
    missing_external_hashes = [
        name for name in expected_external_hashes if name not in external
    ]
    external_hash_status = "NOT_RECORDED" if missing_external_hashes else "VERIFIED"
    if not missing_external_hashes:
        for name, expected_hash in expected_external_hashes.items():
            _require(external[name] == expected_hash, f"External-year {name} differs: {task}")
    _require(
        external["frozen_2024_threshold"] == selected_threshold,
        f"External-year threshold differs from frozen 2024 config: {task}",
    )
    external_rows = int(external["eligible_rows"])
    external_counts = external["class_counts"]
    _require(sum(int(value) for value in external_counts.values()) == external_rows, f"External class counts differ: {task}")
    external_metrics = external["metrics"]
    _require(
        external["threshold_selection_rule"] == thresholds["selected"]["selection_rule"],
        f"External-year threshold selection rule differs: {task}",
    )
    _require(
        math.isclose(
            external_metrics["positive_prevalence_unweighted"],
            int(external_counts["1"]) / external_rows,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
        f"External positive prevalence differs from class counts: {task}",
    )
    _require(
        _finite_range(external_metrics["positive_prevalence_survey_weighted"]),
        f"Invalid survey-weighted prevalence: {task}",
    )
    calibration_bin_totals = {}
    weighted_confusion_totals = None
    for weight_name, weighted in (("unweighted", False), ("survey_weighted", True)):
        record = external_metrics[weight_name]
        for metric in METRIC_NAMES:
            _require(_finite_range(record[metric]), f"Invalid external {metric}: {task}/{weight_name}")
        bin_weight_total = _validate_bins(record["calibration_bins"], external_rows, weighted)
        calibration_bin_totals[weight_name] = {
            "bins": len(record["calibration_bins"]),
            "record_total": external_rows,
            "weight_total": bin_weight_total,
        }
        for threshold_name in ("default_threshold_0_5", "frozen_2024_threshold"):
            operating = record[threshold_name]
            _require(_finite_range(operating["f1"]), f"Invalid external threshold F1: {task}/{weight_name}")
            _require(_finite_range(operating["precision"]), f"Invalid external threshold precision: {task}/{weight_name}")
            _require(_finite_range(operating["recall"]), f"Invalid external threshold recall: {task}/{weight_name}")
            total = _validate_confusion(
                operating["confusion_matrix"],
                None if weighted else external_rows,
            )
            if weighted and threshold_name == "default_threshold_0_5":
                weighted_confusion_totals = total
            if weighted:
                _require(
                    math.isclose(total, bin_weight_total, rel_tol=1e-9, abs_tol=1e-6),
                    f"Weighted confusion total differs from calibration-bin weight total: {task}",
                )
    return {
        "task": task,
        "uncalibrated_validation_brier": calibration["uncalibrated_validation_brier"],
        "calibrated_validation_brier": calibration["calibrated_validation_brier"],
        "uncalibrated_test_brier": calibration["uncalibrated_test_brier"],
        "calibrated_test_brier": calibration["calibrated_test_brier"],
        "calibration_promoted_by_validation": calibration["promoted"],
        "selected_threshold_2024": selected_threshold,
        "precision_oriented_threshold_2024": precision_threshold,
        "test_operating_points_2024": {
            "default_0_5": _operating_summary(metrics["test"], threshold_override=0.5),
            "selected_threshold": _operating_summary(selected["test"]),
            "precision_oriented_candidate": _operating_summary(precision_candidate["test"]),
        },
        "test_subgroup_coverage": subgroup_coverage,
        "test_subgroup_metrics": metrics["test_subgroup_metrics"],
        "missingness": missingness_summary,
        "external_year": {
            "eligible_rows": external_rows,
            "class_counts": external_counts,
            "model_family": external["model_family"],
            "frozen_threshold": external["frozen_2024_threshold"],
            "artifact_hash_status": external_hash_status,
            "missing_artifact_hash_fields": missing_external_hashes,
            "current_model_sha256": expected_external_hashes["model_sha256"],
            "current_train_config_sha256": expected_external_hashes["train_config_sha256"],
            "current_feature_schema_sha256": expected_external_hashes["feature_schema_sha256"],
            "unweighted_pr_auc": external_metrics["unweighted"]["pr_auc"],
            "weighted_pr_auc": external_metrics["survey_weighted"]["pr_auc"],
            "unweighted_brier": external_metrics["unweighted"]["brier_score"],
            "weighted_brier": external_metrics["survey_weighted"]["brier_score"],
            "frozen_threshold_operating": {
                weight_name: _operating_summary(
                    external_metrics[weight_name]["frozen_2024_threshold"]
                )
                for weight_name in ("unweighted", "survey_weighted")
            },
            "calibration_bins": calibration_bin_totals,
            "weighted_confusion_total": weighted_confusion_totals,
        },
    }


def audit(project_root: Path, run_root: Path, protocol_path: Path) -> Path:
    project_root = project_root.resolve()
    protocol_path = protocol_path.resolve()
    if not protocol_path.is_file() or sha256_file(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("Phase 2G protocol file is missing or differs from its frozen digest.")
    comparison_path = project_root / "reports" / "brfss-model-comparison.json"
    comparison_markdown_path = project_root / "docs" / "reports" / "brfss-model-comparison.md"
    external_path = project_root / "reports" / "brfss-2023-external-validation.json"
    external_markdown_path = project_root / "docs" / "reports" / "brfss-2023-external-validation.md"
    comparison = _read_json(comparison_path)
    external = _read_json(external_path)
    _require(set(item["dataset"] for item in comparison["results"]) == set(BRFSS_DATASET_NAMES), "Comparison task set differs.")
    _require(set(external["results"]) == set(BRFSS_DATASET_NAMES), "External task set differs.")
    _require(external["external_year"] == 2023 and external["training_year"] == 2024, "External year labels differ.")
    _require(external["thresholds_or_models_retuned_on_external_year"] is False, "External report indicates retuning.")
    _require(external["source_revision"] == f"hesscl/quackrfss@{BRFSS_SOURCE_REVISION}", "External source revision differs.")

    input_artifacts: dict[str, Path] = {
        "brfss_2024_comparison_json": comparison_path,
        "brfss_2024_comparison_markdown": comparison_markdown_path,
        "brfss_2023_external_json": external_path,
        "brfss_2023_external_markdown": external_markdown_path,
        "phase2g_protocol": protocol_path,
        "comparison_source": project_root / "src" / "training" / "compare_brfss_models.py",
        "external_source": project_root / "src" / "training" / "validate_brfss_external.py",
        "feature_source": project_root / "src" / "features" / "brfss_2024.py",
        "audit_source": Path(__file__).resolve(),
    }
    comparison_by_task = {item["dataset"]: item for item in comparison["results"]}
    task_paths = {}
    for task in BRFSS_DATASET_NAMES:
        model_dir = project_root / "models" / task
        config_path = model_dir / "train_config.json"
        metrics_path = model_dir / "metrics.json"
        schema_path = model_dir / "feature_schema.json"
        config = _read_json(config_path)
        selected_model_path = model_dir / config["serving_pipeline_file"]
        input_artifacts[f"{task}_metrics"] = metrics_path
        input_artifacts[f"{task}_config"] = config_path
        input_artifacts[f"{task}_schema"] = schema_path
        input_artifacts[f"{task}_serving_pipeline"] = selected_model_path
        task_paths[task] = (metrics_path, config_path, schema_path, selected_model_path)

    comparison_markdown = comparison_markdown_path.read_text(encoding="utf-8")
    rendered_comparison_markdown = build_comparison_markdown(comparison["results"])
    comparison_numeric_match = _numeric_lines(comparison_markdown) == _numeric_lines(
        rendered_comparison_markdown
    )
    _require(comparison_numeric_match, "BRFSS 2024 Markdown numeric lines differ from JSON renderer.")
    if build_external_markdown(external).strip() != external_markdown_path.read_text(encoding="utf-8").strip():
        raise ValueError("BRFSS 2023 Markdown report does not match the saved external JSON renderer.")

    run = VersionedRun(
        root=run_root,
        experiment_id=EXPERIMENT_ID,
        workflow_type="retrospective_brfss_calibration_threshold_audit",
        dataset_id=list(BRFSS_DATASET_NAMES),
        input_artifacts=input_artifacts,
        output_artifact_paths={
            "audit": "audit.json",
            "protocol_snapshot": "protocol.snapshot.md",
        },
        metadata={
            "protocol_sha256": PROTOCOL_SHA256,
            "audit_type": "archived aggregate records only",
            "historical_test_or_external_rescoring": False,
            "model_fits": 0,
            "model_loads": 0,
            "row_level_data_access": False,
            "raw_2023_source_access": False,
            "task_names": list(BRFSS_DATASET_NAMES),
        },
    )
    try:
        run.output_path("protocol.snapshot.md").write_bytes(protocol_path.read_bytes())
        tasks = []
        for task in BRFSS_DATASET_NAMES:
            metrics_path, config_path, schema_path, selected_model_path = task_paths[task]
            tasks.append(
                _audit_task(
                    task,
                    comparison_by_task[task],
                    _read_json(metrics_path),
                    _read_json(config_path),
                    _read_json(schema_path),
                    selected_model_path,
                    external["results"][task],
                )
            )
        audit_record = {
            "protocol_sha256": PROTOCOL_SHA256,
            "comparison_markdown_exact_text_matches_json_renderer": (
                comparison_markdown.strip() == rendered_comparison_markdown.strip()
            ),
            "comparison_markdown_numeric_lines_match_json_renderer": comparison_numeric_match,
            "external_markdown_matches_json_renderer": True,
            "external_source_revision": external["source_revision"],
            "external_source_sha256_as_recorded": external["source_sha256"],
            "external_source_rows_as_recorded": external["source_rows"],
            "external_models_or_thresholds_retuned": False,
            "model_fits": 0,
            "model_loads": 0,
            "row_level_data_access": False,
            "historical_validation_test_or_external_rescoring": False,
            "checks": [
                {
                    "name": "2024 comparison Markdown numeric reconciliation",
                    "status": "PASS",
                    "detail": "All numeric lines match the archived JSON renderer.",
                },
                {
                    "name": "2023 external Markdown reconciliation",
                    "status": "PASS",
                    "detail": "External Markdown exactly matches its archived JSON renderer.",
                },
                {
                    "name": "2023 model/config/schema hash provenance",
                    "status": (
                        "PASS"
                        if all(
                            task["external_year"]["artifact_hash_status"] == "VERIFIED"
                            for task in tasks
                        )
                        else "FAIL"
                    ),
                    "detail": (
                        "Archived external records omit model/config/schema hashes; current artifact hashes are recorded but cannot prove which exact artifacts generated the published predictions."
                        if any(
                            task["external_year"]["artifact_hash_status"] == "NOT_RECORDED"
                            for task in tasks
                        )
                        else "Archived external hashes match current frozen model/config/schema artifacts."
                    ),
                },
            ],
            "tasks": tasks,
        }
        _write_json(run.output_path("audit.json"), audit_record)
        provenance_complete = all(
            task["external_year"]["artifact_hash_status"] == "VERIFIED"
            for task in tasks
        )
        quality_gate = "PASS" if provenance_complete else "PARTIAL"
        run.update(
            {
                "execution_status": "completed",
                "quality_gate": quality_gate,
                "task_count": len(tasks),
                "comparison_markdown_numeric_lines_reconciled": True,
                "external_markdown_reconciled": True,
                "external_model_hash_provenance_complete": provenance_complete,
                "all_threshold_records_reconciled": True,
                "row_level_data_access": False,
                "historical_validation_test_or_external_rescoring": False,
                "model_fits": 0,
                "model_loads": 0,
            }
        )
        run.verify_inputs_unchanged()
        return run.finalize("completed")
    except Exception as error:
        run.finalize("failed", error)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    arguments = parser.parse_args(argv)
    manifest_path = audit(arguments.project_root, arguments.run_root, arguments.protocol)
    print(f"Completed Phase 2G BRFSS archive audit: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
