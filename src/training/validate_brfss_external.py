import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.file_utils import sha256_file
from src.features.brfss_2024 import (
    BRFSS_EXTENDED_FEATURES,
    BRFSS_INPUT_COLUMNS,
    BRFSS_TASKS,
    prepare_brfss_cohorts,
)
from src.training.config import BRFSS_DATASET_NAMES
from src.training.experiment_safety import VersionedRun


BRFSS_2023_SOURCE_SHA256 = "078d5ac7e5ae1c4b5c0e0960ded15192562a5ab983ff5c90b4d777c4309c5aa1"
BRFSS_2023_SOURCE_REVISION = "hesscl/quackrfss@4bfe403a04fea665db5b8495194d0f82471753dc"


def _source_revision(source_sha256: str) -> str | None:
    return BRFSS_2023_SOURCE_REVISION if source_sha256 == BRFSS_2023_SOURCE_SHA256 else None


def _verify_report_provenance(summary: dict[str, Any], run: VersionedRun) -> None:
    for field in ("source_sha256", "source_revision", "evaluation_configuration", "results"):
        if field not in summary:
            raise RuntimeError(f"Missing {field} in external evaluation report.")
    hashes = run.manifest["input_artifact_hashes"]
    if summary["source_sha256"] != hashes["external_source"]:
        raise RuntimeError("External source hash in evaluation report does not match the planned manifest.")
    if summary["source_revision"] != _source_revision(hashes["external_source"]):
        raise RuntimeError("External source revision in evaluation report does not match its planned identity.")
    if summary["evaluation_configuration"] != run.manifest["evaluation_configuration"]:
        raise RuntimeError("Evaluation configuration in report does not match the planned manifest.")
    if set(summary["results"]) != set(BRFSS_DATASET_NAMES):
        raise RuntimeError("Evaluation report does not contain every planned BRFSS task.")
    for name in BRFSS_DATASET_NAMES:
        result = summary["results"][name]
        for field in ("model_file", "model_family", "frozen_2024_threshold", "feature_columns"):
            if field not in result:
                raise RuntimeError(f"Missing {field} in evaluation report for {name}.")
        for field, role in (
            ("model_sha256", f"{name}_model"),
            ("train_config_sha256", f"{name}_config"),
            ("feature_schema_sha256", f"{name}_schema"),
        ):
            if field not in result or result[field] != hashes[role]:
                raise RuntimeError(f"Missing or mismatched {field} in evaluation report for {name}.")
        planned_model = Path(run.manifest["input_artifact_paths"][f"{name}_model"]).name
        if result["model_file"] != planned_model:
            raise RuntimeError(f"Model filename in evaluation report does not match the planned input for {name}.")
        if result["frozen_2024_threshold"] != run.manifest["classification_threshold"][name]:
            raise RuntimeError(f"Threshold in evaluation report does not match the planned configuration for {name}.")
        if result["model_family"] != run.manifest["model_family"][name]:
            raise RuntimeError(f"Model family in evaluation report does not match the planned configuration for {name}.")
        if result["feature_columns"] != run.manifest["feature_schema"][name]:
            raise RuntimeError(f"Feature order in evaluation report does not match the planned schema for {name}.")


def _calibration_bins(
    target: pd.Series,
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None,
    bins: int = 10,
) -> list[dict[str, float | int]]:
    frame = pd.DataFrame(
        {
            "target": target.to_numpy(dtype=float),
            "probability": probabilities,
            "weight": np.ones(len(target)) if sample_weights is None else sample_weights,
        }
    )
    frame["bin"] = pd.qcut(frame["probability"], q=bins, labels=False, duplicates="drop")
    summaries = []
    for _, group in frame.groupby("bin", observed=True):
        weights = group["weight"].to_numpy(dtype=float)
        summaries.append(
            {
                "records": int(len(group)),
                "weight_sum": float(weights.sum()),
                "mean_predicted_probability": float(np.average(group["probability"], weights=weights)),
                "observed_positive_rate": float(np.average(group["target"], weights=weights)),
            }
        )
    return summaries


def evaluate_frozen_predictions(
    target: pd.Series,
    probabilities: np.ndarray,
    sample_weights: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    weights = pd.to_numeric(sample_weights, errors="coerce").to_numpy(dtype=float)
    valid_weights = np.isfinite(weights) & (weights > 0)
    if not valid_weights.all():
        raise ValueError("External BRFSS evaluation requires finite positive survey weights for all eligible records.")

    def summarize(sample_weight: np.ndarray | None) -> dict[str, Any]:
        default_prediction = probabilities >= 0.5
        selected_prediction = probabilities >= threshold
        return {
            "roc_auc": float(roc_auc_score(target, probabilities, sample_weight=sample_weight)),
            "pr_auc": float(average_precision_score(target, probabilities, sample_weight=sample_weight)),
            "brier_score": float(brier_score_loss(target, probabilities, sample_weight=sample_weight)),
            "default_threshold_0_5": {
                "threshold": 0.5,
                "f1": float(f1_score(target, default_prediction, sample_weight=sample_weight, zero_division=0)),
                "precision": float(precision_score(target, default_prediction, sample_weight=sample_weight, zero_division=0)),
                "recall": float(recall_score(target, default_prediction, sample_weight=sample_weight, zero_division=0)),
                "confusion_matrix": confusion_matrix(target, default_prediction, sample_weight=sample_weight).tolist(),
            },
            "frozen_2024_threshold": {
                "threshold": float(threshold),
                "f1": float(f1_score(target, selected_prediction, sample_weight=sample_weight, zero_division=0)),
                "precision": float(precision_score(target, selected_prediction, sample_weight=sample_weight, zero_division=0)),
                "recall": float(recall_score(target, selected_prediction, sample_weight=sample_weight, zero_division=0)),
                "confusion_matrix": confusion_matrix(target, selected_prediction, sample_weight=sample_weight).tolist(),
            },
            "calibration_bins": _calibration_bins(target, probabilities, sample_weight),
        }

    return {
        "unweighted": summarize(None),
        "survey_weighted": summarize(weights),
        "positive_prevalence_unweighted": float(target.mean()),
        "positive_prevalence_survey_weighted": float(np.average(target, weights=weights)),
    }


def validate_external_year(
    source_path: Path,
    models_dir: Path,
) -> dict[str, Any]:
    source_sha256 = sha256_file(source_path)
    raw_frame = pd.read_parquet(source_path, columns=list(BRFSS_INPUT_COLUMNS))
    features, cohorts = prepare_brfss_cohorts(raw_frame, feature_columns=BRFSS_EXTENDED_FEATURES)
    results: dict[str, Any] = {}

    for dataset_name in BRFSS_DATASET_NAMES:
        model_dir = models_dir / dataset_name
        config = json.loads((model_dir / "train_config.json").read_text(encoding="utf-8"))
        schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))
        model_path = model_dir / config.get("serving_pipeline_file", "selected_pipeline.joblib")
        model = joblib.load(model_path)

        cohort = cohorts[dataset_name]
        feature_order = schema["feature_columns"]
        missing = [column for column in feature_order if column not in cohort.columns]
        if missing:
            raise ValueError(f"BRFSS 2023 cohort is missing model features for {dataset_name}: {missing}")
        X_external = cohort.reindex(columns=feature_order)
        probabilities = model.predict_proba(X_external)[:, 1]
        target = cohort["target"]
        weights = cohort["_LLCPWT"]

        threshold_info = config.get("decision_thresholds", {}).get("selected", {})
        threshold = float(threshold_info.get("threshold", 0.5))
        results[dataset_name] = {
            "target_source": BRFSS_TASKS[dataset_name]["target_source"],
            "eligible_rows": int(len(cohort)),
            "class_counts": {str(label): int(count) for label, count in target.value_counts().sort_index().items()},
            "model_family": config.get("selected_model"),
            "model_file": model_path.name,
            "feature_columns": feature_order,
            "frozen_2024_threshold": threshold,
            "threshold_selection_rule": threshold_info.get("selection_rule"),
            "model_sha256": sha256_file(model_path),
            "train_config_sha256": sha256_file(model_dir / "train_config.json"),
            "feature_schema_sha256": sha256_file(model_dir / "feature_schema.json"),
            "metrics": evaluate_frozen_predictions(target, probabilities, weights, threshold),
        }

    return {
        "evaluation": "historical cross-year transportability check; not prospective validation",
        "evaluation_configuration": {
            "training_year": 2024,
            "external_year": 2023,
            "thresholds_or_models_retuned_on_external_year": False,
            "metrics": ["ROC-AUC", "PR-AUC", "Brier", "F1", "precision", "recall", "calibration bins"],
            "weighting": ["unweighted", "survey-weighted using positive finite _LLCPWT"],
        },
        "training_year": 2024,
        "external_year": 2023,
        "thresholds_or_models_retuned_on_external_year": False,
        "source_rows": int(len(raw_frame)),
        "source_sha256": source_sha256,
        "source_file": str(source_path),
        "source_revision": _source_revision(source_sha256),
        "features": list(BRFSS_EXTENDED_FEATURES),
        "results": results,
    }


def build_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# BRFSS 2023 External-Year Validation",
        "",
        "This is a historical cross-year transportability check: models and thresholds were selected on 2024 and evaluated on 2023 without retuning. It is not prospective validation, and BRFSS is repeated cross-sectional self-report data.",
        "",
        f"2023 records: {summary['source_rows']:,}",
        f"Source SHA-256: `{summary['source_sha256']}`",
        "",
        "| Task | Model | Threshold | Eligible N | Prevalence (unweighted) | PR-AUC unweighted | PR-AUC weighted | ROC-AUC unweighted | F1 frozen threshold (unweighted) | Precision | Recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset_name, result in summary["results"].items():
        metrics = result["metrics"]
        unweighted = metrics["unweighted"]
        weighted = metrics["survey_weighted"]
        operating = unweighted["frozen_2024_threshold"]
        lines.append(
            f"| {dataset_name} | {result['model_family']} | {result['frozen_2024_threshold']:.4f} | "
            f"{result['eligible_rows']:,} | {metrics['positive_prevalence_unweighted']:.3%} | "
            f"{unweighted['pr_auc']:.4f} | {weighted['pr_auc']:.4f} | {unweighted['roc_auc']:.4f} | "
            f"{operating['f1']:.4f} | {operating['precision']:.4f} | {operating['recall']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Detailed unweighted and survey-weighted confusion matrices, default-threshold results, frozen-threshold results, Brier scores, and calibration bins are in `reports/brfss-2023-external-validation.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score frozen BRFSS 2024 serving models on the 2023 release.")
    parser.add_argument("--source", default="data/external/brfss_2023.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output", default="reports/brfss-2023-external-validation.json")
    parser.add_argument("--markdown-output", default="docs/reports/brfss-2023-external-validation.md")
    parser.add_argument("--experiment-id")
    parser.add_argument("--experiment-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.experiment_id) != bool(args.experiment_root):
        raise ValueError("--experiment-id and --experiment-root must be provided together.")
    source_path = Path(args.source)
    models_dir = Path(args.models_dir)
    output_path = Path(args.output)
    markdown_path = Path(args.markdown_output)
    versioned_run = None
    if args.experiment_id:
        if args.output != "reports/brfss-2023-external-validation.json" or args.markdown_output != "docs/reports/brfss-2023-external-validation.md":
            raise ValueError("Versioned evaluation fixes report paths inside the experiment; omit --output and --markdown-output.")
        if not args.experiment_root.is_dir():
            raise FileNotFoundError(f"Experiment root directory does not exist: {args.experiment_root}")
        inputs = {"external_source": source_path}
        source_checksum = sha256_file(source_path)
        source_revision = _source_revision(source_checksum)
        thresholds = {}
        model_families = {}
        feature_schemas = {}
        for dataset_name in BRFSS_DATASET_NAMES:
            model_dir = models_dir / dataset_name
            config_path = model_dir / "train_config.json"
            schema_path = model_dir / "feature_schema.json"
            if not config_path.is_file():
                raise FileNotFoundError(f"Frozen model configuration is missing: {config_path}")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            threshold_info = config.get("decision_thresholds", {}).get("selected", {})
            if "threshold" not in threshold_info:
                raise ValueError(f"Frozen selected threshold is missing for {dataset_name}: {config_path}")
            threshold = float(threshold_info["threshold"])
            if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"Frozen selected threshold is invalid for {dataset_name}: {threshold}")
            if not config.get("selected_model"):
                raise ValueError(f"Frozen model family is missing for {dataset_name}: {config_path}")
            if not schema.get("feature_columns"):
                raise ValueError(f"Frozen feature schema is missing for {dataset_name}: {schema_path}")
            model_path = model_dir / config.get("serving_pipeline_file", "selected_pipeline.joblib")
            inputs[f"{dataset_name}_model"] = model_path
            inputs[f"{dataset_name}_config"] = config_path
            inputs[f"{dataset_name}_schema"] = schema_path
            thresholds[dataset_name] = threshold
            model_families[dataset_name] = config["selected_model"]
            feature_schemas[dataset_name] = schema["feature_columns"]
        versioned_run = VersionedRun(
            args.experiment_root, args.experiment_id, "brfss_external_year_evaluation",
            list(BRFSS_DATASET_NAMES), inputs,
            {"json_report": "reports/brfss-2023-external-validation.json",
             "markdown_report": "reports/brfss-2023-external-validation.md"},
            metadata={
                "source_dataset_version": source_revision,
                "source_revision": source_revision,
                "source_checksum": source_checksum,
                "prepared_input_checksum": None,
                "target_definition": "Frozen BRFSS 2024 target definitions applied to BRFSS 2023 source.",
                "feature_schema": feature_schemas,
                "excluded_features": ["_LLCPWT is used only for survey-weighted reporting."],
                "split_strategy": "external-year cohort; no train/validation/test split",
                "evaluation_configuration": {
                    "training_year": 2024,
                    "external_year": 2023,
                    "thresholds_or_models_retuned_on_external_year": False,
                    "metrics": ["ROC-AUC", "PR-AUC", "Brier", "F1", "precision", "recall", "calibration bins"],
                    "weighting": ["unweighted", "survey-weighted using positive finite _LLCPWT"],
                },
                "calibration_configuration": "frozen 2024 pipelines; no refitting",
                "model_family": model_families,
                "classification_threshold": thresholds,
                "field_status": {
                    "source_dataset_version": "available" if source_revision else "unavailable",
                    "source_checksum": "available",
                    "prepared_input_checksum": "not_applicable",
                    "target_definition": "available",
                    "feature_schema": "available",
                    "excluded_features": "available",
                    "split_strategy": "not_applicable",
                    "split_fingerprints": "not_applicable",
                    "random_seed": "not_applicable",
                    "model_family": "available_in_frozen_config",
                    "hyperparameters": "available_in_frozen_model_artifacts",
                    "selection_metric": "not_applicable",
                    "calibration_configuration": "available",
                    "classification_threshold": "available",
                },
                "unknown_reasons": {} if source_revision else {
                    "source_dataset_version": "Source hash does not match the pinned BRFSS 2023 release."
                },
            },
            protected_input_directories=[models_dir],
        )
        output_path = versioned_run.output_path("reports/brfss-2023-external-validation.json")
        markdown_path = versioned_run.output_path("reports/brfss-2023-external-validation.md")
    try:
        if versioned_run is not None:
            if source_checksum != versioned_run.manifest["input_artifact_hashes"]["external_source"]:
                raise RuntimeError("External source changed while the planned manifest was being created.")
            versioned_run.verify_inputs_unchanged()
        summary = validate_external_year(source_path, models_dir)
        if versioned_run is not None:
            versioned_run.verify_inputs_unchanged()
            _verify_report_provenance(summary, versioned_run)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        markdown_path.write_text(build_markdown_report(summary), encoding="utf-8")
        if versioned_run is not None:
            versioned_run.verify_inputs_unchanged()
            versioned_run.finalize("completed")
    except Exception as error:
        if versioned_run is not None:
            versioned_run.finalize("failed", error)
        raise
    print(json.dumps(summary, indent=2))
    print(f"JSON report written to: {output_path}")
    print(f"Markdown report written to: {markdown_path}")


if __name__ == "__main__":
    main()