import argparse
import hashlib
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

from src.features.brfss_2024 import (
    BRFSS_EXTENDED_FEATURES,
    BRFSS_INPUT_COLUMNS,
    BRFSS_TASKS,
    prepare_brfss_cohorts,
)
from src.training.config import BRFSS_DATASET_NAMES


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
    raw_frame = pd.read_parquet(source_path, columns=list(BRFSS_INPUT_COLUMNS))
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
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
            "frozen_2024_threshold": threshold,
            "threshold_selection_rule": threshold_info.get("selection_rule"),
            "metrics": evaluate_frozen_predictions(target, probabilities, weights, threshold),
        }

    return {
        "evaluation": "historical cross-year transportability check; not prospective validation",
        "training_year": 2024,
        "external_year": 2023,
        "thresholds_or_models_retuned_on_external_year": False,
        "source_rows": int(len(raw_frame)),
        "source_sha256": source_sha256,
        "source_file": str(source_path),
        "source_revision": "hesscl/quackrfss@4bfe403a04fea665db5b8495194d0f82471753dc",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = validate_external_year(Path(args.source), Path(args.models_dir))
    output_path = Path(args.output)
    markdown_path = Path(args.markdown_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown_path.write_text(build_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"JSON report written to: {output_path}")
    print(f"Markdown report written to: {markdown_path}")


if __name__ == "__main__":
    main()