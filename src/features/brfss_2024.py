import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.file_utils import sha256_file
from src.training.experiment_safety import VersionedRun


BRFSS_NUMERIC_FEATURES = ("_AGE80", "PHYSHLTH", "MENTHLTH", "_BMI5")
BRFSS_CATEGORICAL_FEATURES = (
    "GENHLTH",
    "EXERANY2",
    "_SMOKER3",
    "SEXVAR",
    "EDUCA",
    "INCOME3",
    "EMPLOY1",
    "_RACE",
)
BRFSS_FEATURES = (*BRFSS_NUMERIC_FEATURES, *BRFSS_CATEGORICAL_FEATURES)
BRFSS_ACCESS_FEATURES = ("PERSDOC3", "MEDCOST1", "CHECKUP1")
BRFSS_EXTENDED_CATEGORICAL_FEATURES = (*BRFSS_CATEGORICAL_FEATURES, *BRFSS_ACCESS_FEATURES)
BRFSS_EXTENDED_FEATURES = (*BRFSS_FEATURES, *BRFSS_ACCESS_FEATURES)
BRFSS_TASKS = {
    "brfss_diabetes": {
        "target_source": "DIABETE4",
        "target_name": "target",
        "positive_label": "self-reported diabetes",
        "valid_codes": {1: 1, 3: 0},
        "excluded_codes": [2, 4, 7, 9],
    },
    "brfss_heart": {
        "target_source": "_MICHD",
        "target_name": "target",
        "positive_label": "self-reported MI or coronary heart disease",
        "valid_codes": {1: 1, 2: 0},
        "excluded_codes": [],
    },
    "brfss_kidney": {
        "target_source": "CHCKDNY2",
        "target_name": "target",
        "positive_label": "self-reported kidney disease",
        "valid_codes": {1: 1, 2: 0},
        "excluded_codes": [7, 9],
    },
}
BRFSS_INPUT_COLUMNS = (
    *BRFSS_EXTENDED_FEATURES,
    *(task["target_source"] for task in BRFSS_TASKS.values()),
    "_LLCPWT",
)
BRFSS_SOURCE_REVISION = "4bfe403a04fea665db5b8495194d0f82471753dc"
BRFSS_SOURCE_SHA256 = "652a7cd3e9658cf7f4a88cf8bca6a77f12285dc15dcb3ff625ddde418b3c04d6"


def prepare_brfss_features(
    raw_frame: pd.DataFrame,
    feature_columns: tuple[str, ...] = BRFSS_FEATURES,
) -> pd.DataFrame:
    required_columns = [
        *feature_columns,
        *(task["target_source"] for task in BRFSS_TASKS.values()),
        "_LLCPWT",
    ]
    missing_columns = [column for column in required_columns if column not in raw_frame]
    if missing_columns:
        raise KeyError(f"BRFSS 2024 file is missing required columns: {missing_columns}")

    features = raw_frame.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce").copy()

    features["_AGE80"] = features["_AGE80"].where(features["_AGE80"].between(18, 80))
    bmi = features["_BMI5"]
    features["_BMI5"] = (bmi / 100).where(bmi.between(1000, 9999))

    for column in ("PHYSHLTH", "MENTHLTH"):
        values = features[column].replace(88, 0)
        features[column] = values.where(values.between(0, 30))

    valid_category_codes = {
        "GENHLTH": set(range(1, 6)),
        "EXERANY2": {1, 2},
        "_SMOKER3": {1, 2, 3, 4},
        "SEXVAR": {1, 2},
        "EDUCA": set(range(1, 7)),
        "INCOME3": set(range(1, 12)),
        "EMPLOY1": set(range(1, 9)),
        "_RACE": set(range(1, 9)),
        "PERSDOC3": {1, 2, 3},
        "MEDCOST1": {1, 2},
        "CHECKUP1": {1, 2, 3, 4, 8},
    }
    for column, valid_codes in valid_category_codes.items():
        if column in features:
            features[column] = features[column].where(features[column].isin(valid_codes))

    return features


def prepare_brfss_cohorts(
    raw_frame: pd.DataFrame,
    feature_columns: tuple[str, ...] = BRFSS_FEATURES,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    features = prepare_brfss_features(raw_frame, feature_columns=feature_columns)
    survey_weights = pd.to_numeric(raw_frame["_LLCPWT"], errors="coerce")
    cohorts: dict[str, pd.DataFrame] = {}

    for dataset_name, task in BRFSS_TASKS.items():
        source_target = pd.to_numeric(raw_frame[task["target_source"]], errors="coerce")
        target = source_target.map(task["valid_codes"])
        valid_target = target.notna()

        cohort = features.loc[valid_target].copy()
        cohort["target"] = target.loc[valid_target].astype("int8")
        cohort["_LLCPWT"] = survey_weights.loc[valid_target]
        cohorts[dataset_name] = cohort.reset_index(drop=True)

    return features, cohorts


def _target_summary(raw_frame: pd.DataFrame, cohorts: dict[str, pd.DataFrame]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for dataset_name, task in BRFSS_TASKS.items():
        raw_target = pd.to_numeric(raw_frame[task["target_source"]], errors="coerce")
        cohort = cohorts[dataset_name]
        target = cohort["target"]
        weights = pd.to_numeric(cohort["_LLCPWT"], errors="coerce")
        valid_weights = weights.notna() & (weights > 0)
        summary[dataset_name] = {
            "target_source": task["target_source"],
            "positive_label": task["positive_label"],
            "source_code_counts": {
                str(code): int(count)
                for code, count in raw_target.value_counts(dropna=False).sort_index().items()
            },
            "eligible_rows": int(len(cohort)),
            "excluded_rows": int(len(raw_frame) - len(cohort)),
            "class_counts": {str(code): int(count) for code, count in target.value_counts().sort_index().items()},
            "positive_prevalence_unweighted": float(target.mean()),
            "positive_prevalence_weighted": float(
                np.average(target[valid_weights], weights=weights[valid_weights])
            ),
        }
    return summary


def build_eda_summary(
    raw_frame: pd.DataFrame,
    features: pd.DataFrame,
    cohorts: dict[str, pd.DataFrame],
    source_sha256: str,
) -> dict[str, Any]:
    numeric_summary = features.loc[:, BRFSS_NUMERIC_FEATURES].describe().round(3)
    numeric_summary.index = [str(index) for index in numeric_summary.index]
    numeric_summary.columns = [str(column) for column in numeric_summary.columns]
    categorical_distributions = {}
    for column in BRFSS_CATEGORICAL_FEATURES:
        counts = features[column].value_counts(dropna=False).sort_index()
        categorical_distributions[column] = {
            "missing": int(counts[counts.index.isna()].sum()) if counts.index.isna().any() else 0,
            "counts": {
                str(value): int(count)
                for value, count in counts.items()
                if not pd.isna(value)
            },
        }

    numeric_by_target = {}
    for dataset_name, cohort in cohorts.items():
        numeric_by_target[dataset_name] = {}
        for target_value, target_label in ((0, "no"), (1, "yes")):
            group = cohort.loc[cohort["target"] == target_value, BRFSS_NUMERIC_FEATURES]
            numeric_by_target[dataset_name][target_label] = {
                column: {
                    "count": int(group[column].count()),
                    "mean": float(group[column].mean()),
                    "median": float(group[column].median()),
                }
                for column in BRFSS_NUMERIC_FEATURES
            }

    return {
        "source": {
            "dataset": "CDC BRFSS 2024 annual respondent file",
            "source_url": "https://www.cdc.gov/brfss/annual_data/annual_2024.html",
            "derived_file": "hesscl/quackrfss BRFSS_2024.parquet",
            "derived_file_url": (
                "https://huggingface.co/datasets/hesscl/quackrfss/resolve/"
                f"{BRFSS_SOURCE_REVISION}/data/BRFSS_2024.parquet"
            ),
            "derived_file_revision": BRFSS_SOURCE_REVISION,
            "derived_file_sha256": source_sha256,
        },
        "raw_rows": int(len(raw_frame)),
        "raw_columns_loaded": int(len(BRFSS_INPUT_COLUMNS)),
        "features": list(BRFSS_FEATURES),
        "numeric_features": list(BRFSS_NUMERIC_FEATURES),
        "categorical_features": list(BRFSS_CATEGORICAL_FEATURES),
        "feature_missing_counts": {
            str(column): int(count)
            for column, count in features.isna().sum().items()
        },
        "feature_missing_percent": {
            str(column): float(round(percent, 4))
            for column, percent in (features.isna().mean() * 100).items()
        },
        "numeric_describe": numeric_summary.to_dict(orient="index"),
        "categorical_distributions": categorical_distributions,
        "numeric_by_target": numeric_by_target,
        "numeric_feature_correlation": features.loc[:, BRFSS_NUMERIC_FEATURES]
        .corr()
        .round(3)
        .to_dict(),
        "targets": _target_summary(raw_frame, cohorts),
    }


def _write_eda_report(
    summary: dict[str, Any],
    features: pd.DataFrame,
    report_path: Path,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, len(BRFSS_TASKS), figsize=(12, 4), constrained_layout=True)
    for axis, (dataset_name, details) in zip(axes, summary["targets"].items()):
        counts = details["class_counts"]
        axis.bar(["No", "Yes"], [counts.get("0", 0), counts.get("1", 0)], color=["#5086a8", "#d17b49"])
        axis.set_title(dataset_name.replace("brfss_", "").title())
        axis.set_ylabel("Respondents")
        axis.ticklabel_format(axis="y", style="plain")
    figure.savefig(figures_dir / "brfss_2024_target_counts.png", dpi=150)
    plt.close(figure)

    missing = pd.Series(summary["feature_missing_percent"]).sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axis.barh(missing.index[::-1], missing.values[::-1], color="#5086a8")
    axis.set_xlabel("Missing or recoded nonresponse (%)")
    axis.set_title("BRFSS 2024 modeling-feature missingness")
    figure.savefig(figures_dir / "brfss_2024_feature_missingness.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for axis, feature in zip(axes.flat, BRFSS_NUMERIC_FEATURES):
        axis.hist(features[feature].dropna(), bins=30, color="#5086a8")
        axis.set_title(feature)
        axis.set_xlabel("Prepared value")
        axis.set_ylabel("Respondents")
    figure.savefig(figures_dir / "brfss_2024_numeric_distributions.png", dpi=150)
    plt.close(figure)

    lines = [
        "# BRFSS 2024 EDA and Preparation",
        "",
        f"Source: [CDC BRFSS 2024]({summary['source']['source_url']})",
        "",
        f"Rows: {summary['raw_rows']:,}; selected raw columns loaded: {summary['raw_columns_loaded']}",
        f"Source-file SHA-256: `{summary['source']['derived_file_sha256']}`",
        "",
        "## Outcomes",
        "",
        "| Task | Source variable | Eligible rows | Excluded rows | No | Yes | Unweighted prevalence | Survey-weighted prevalence |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset_name, details in summary["targets"].items():
        counts = details["class_counts"]
        lines.append(
            f"| {dataset_name} | `{details['target_source']}` | {details['eligible_rows']:,} | "
            f"{details['excluded_rows']:,} | {counts.get('0', 0):,} | {counts.get('1', 0):,} | "
            f"{details['positive_prevalence_unweighted']:.3%} | {details['positive_prevalence_weighted']:.3%} |"
        )
    lines.extend(
        [
            "",
            "![Target counts](figures/brfss_2024_target_counts.png)",
            "",
            "## Preparation and Features",
            "",
            "Each outcome is written to a separate target-specific CSV. Respondents from BRFSS are not appended to the legacy Pima, heart, or CKD files.",
            "",
            "- Diabetes is positive for `DIABETE4=1` and negative for `DIABETE4=3`; pregnancy-only diabetes, prediabetes, and nonresponse values are excluded.",
            "- Heart disease is positive/negative from the CDC-derived `_MICHD` variable (`1`/`2`).",
            "- Kidney disease is positive/negative from `CHCKDNY2` (`1`/`2`).",
            "- `_AGE80`, `PHYSHLTH`, `MENTHLTH`, and `_BMI5` are numeric. BMI is converted from the CDC hundredths scale; code `88` for unhealthy days becomes zero, while nonresponse/invalid values become missing.",
            "- Coded categorical predictors are restricted to documented valid ranges; nonresponse codes become missing and will be imputed inside the training pipeline.",
            "- Predictors exclude disease outcome fields, IDs, and survey weights. `_LLCPWT` is retained only for weighted EDA and later excluded by the model schema.",
            "",
            f"Numeric features: {', '.join(summary['numeric_features'])}",
            "",
            f"Categorical features: {', '.join(summary['categorical_features'])}",
            "",
            "### Feature Missingness",
            "",
            "| Feature | Missing / recoded nonresponse |",
            "|---|---:|",
        ]
    )
    for feature, percent in sorted(summary["feature_missing_percent"].items(), key=lambda item: item[1], reverse=True):
        count = summary["feature_missing_counts"][feature]
        lines.append(f"| `{feature}` | {count:,} ({percent:.2f}%) |")
    lines.extend(
        [
            "",
            "![Feature missingness](figures/brfss_2024_feature_missingness.png)",
            "",
            "### Numeric Summary",
            "",
            "| Statistic | " + " | ".join(summary["numeric_features"]) + " |",
            "|---|" + "---:|" * len(summary["numeric_features"]),
        ]
    )
    for statistic, values in summary["numeric_describe"].items():
        lines.append("| " + statistic + " | " + " | ".join(f"{values[feature]:,.3f}" for feature in summary["numeric_features"]) + " |")
    lines.extend(
        [
            "",
            "![Numeric feature distributions](figures/brfss_2024_numeric_distributions.png)",
            "",
            "### Categorical Level Frequencies",
            "",
            "| Feature | Code | Respondents |",
            "|---|---:|---:|",
        ]
    )
    for feature, details in summary["categorical_distributions"].items():
        for code, count in details["counts"].items():
            lines.append(f"| `{feature}` | {code} | {count:,} |")
        if details["missing"]:
            lines.append(f"| `{feature}` | missing | {details['missing']:,} |")
    lines.extend(
        [
            "",
            "### Numeric Features by Outcome",
            "",
            "Unweighted descriptive means and medians; these are not adjusted effect estimates.",
            "",
            "| Task | Feature | Mean (no) | Mean (yes) | Median (no) | Median (yes) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for dataset_name, class_summary in summary["numeric_by_target"].items():
        for feature in summary["numeric_features"]:
            no_stats = class_summary["no"][feature]
            yes_stats = class_summary["yes"][feature]
            lines.append(
                f"| {dataset_name} | `{feature}` | {no_stats['mean']:.3f} | {yes_stats['mean']:.3f} | "
                f"{no_stats['median']:.3f} | {yes_stats['median']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "BRFSS is cross-sectional and self-reported. These models classify reported prior diagnoses, not future onset or clinical diagnosis. Outcomes have different eligible row counts; compare each task on its own held-out split. Weighted prevalence is descriptive and does not make the unweighted logistic training procedure survey-design-adjusted.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    input_path: Path,
    processed_dir: Path,
    report_path: Path,
    json_report_path: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    source_sha256 = sha256_file(input_path)
    if source_sha256 != BRFSS_SOURCE_SHA256:
        raise ValueError(
            "BRFSS source checksum did not match the pinned release. "
            f"Expected {BRFSS_SOURCE_SHA256}, got {source_sha256}."
        )
    raw_frame = pd.read_parquet(input_path, columns=list(BRFSS_INPUT_COLUMNS))
    features, cohorts = prepare_brfss_cohorts(raw_frame)

    processed_dir.mkdir(parents=True, exist_ok=True)
    for dataset_name, cohort in cohorts.items():
        cohort.to_csv(processed_dir / f"{dataset_name}.csv", index=False)

    summary = build_eda_summary(raw_frame, features, cohorts, source_sha256)
    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_eda_report(summary, features, report_path, figures_dir)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare BRFSS 2024 cohorts and generate EDA outputs.")
    parser.add_argument("--input", default="data/external/brfss_2024.parquet")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--report", default="docs/datasets/brfss-2024-eda.md")
    parser.add_argument("--json-report", default="reports/brfss-2024-eda.json")
    parser.add_argument("--figures-dir", default="reports/figures")
    parser.add_argument("--experiment-id")
    parser.add_argument("--experiment-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.experiment_id) != bool(args.experiment_root):
        raise ValueError("--experiment-id and --experiment-root must be provided together.")
    input_path = Path(args.input)
    versioned_run = None
    if args.experiment_id:
        if (args.processed_dir != "data/processed" or args.report != "docs/datasets/brfss-2024-eda.md"
                or args.json_report != "reports/brfss-2024-eda.json"
                or args.figures_dir != "reports/figures"):
            raise ValueError("Versioned preparation fixes output paths inside the experiment; omit output path overrides.")
        if not args.experiment_root.is_dir():
            raise FileNotFoundError(f"Experiment root directory does not exist: {args.experiment_root}")
        versioned_run = VersionedRun(
            args.experiment_root, args.experiment_id, "brfss_2024_dataset_preparation",
            ["brfss_diabetes", "brfss_heart", "brfss_kidney"],
            {"brfss_2024_source": input_path},
            {
                "processed_csvs": [
                    f"processed/{name}.csv"
                    for name in ("brfss_diabetes", "brfss_heart", "brfss_kidney")
                ],
                "eda_json": "reports/brfss-2024-eda.json",
                "eda_markdown": "reports/brfss-2024-eda.md",
                "figures": [
                    f"reports/figures/brfss_2024_{name}.png"
                    for name in ("target_counts", "feature_missingness", "numeric_distributions")
                ],
            },
            metadata={
                "source_dataset_version": f"BRFSS 2024 pinned revision {BRFSS_SOURCE_REVISION}",
                "source_checksum": sha256_file(input_path),
                "prepared_input_checksum": None,
                "target_definition": {name: details["target_source"] for name, details in BRFSS_TASKS.items()},
                "feature_schema": list(BRFSS_FEATURES),
                "excluded_features": ["source target fields", "IDs", "_LLCPWT from predictors"],
                "split_strategy": "Not applicable: cohort preparation and descriptive EDA.",
                "random_seed": "Not applicable: deterministic recoding and descriptive summaries.",
                "model_family": "Not applicable: data preparation.",
                "selection_metric": "Not applicable: data preparation.",
                "calibration_configuration": "Not applicable: data preparation.",
                "classification_threshold": "Not applicable: data preparation.",
                "field_status": {
                    "source_dataset_version": "available",
                    "source_checksum": "available",
                    "prepared_input_checksum": "not_applicable",
                    "target_definition": "available",
                    "feature_schema": "available",
                    "excluded_features": "available",
                    "split_strategy": "not_applicable",
                    "random_seed": "not_applicable",
                    "model_family": "not_applicable",
                    "hyperparameters": "not_applicable",
                    "selection_metric": "not_applicable",
                    "calibration_configuration": "not_applicable",
                    "classification_threshold": "not_applicable",
                },
                "unknown_reasons": {},
            },
            protected_input_directories=[input_path.parent],
        )
        processed_dir = versioned_run.output_path("processed")
        report_path = versioned_run.output_path("reports/brfss-2024-eda.md")
        json_report_path = versioned_run.output_path("reports/brfss-2024-eda.json")
        figures_dir = versioned_run.output_path("reports/figures")
    else:
        processed_dir = Path(args.processed_dir)
        report_path = Path(args.report)
        json_report_path = Path(args.json_report)
        figures_dir = Path(args.figures_dir)
    try:
        summary = run_pipeline(
            input_path=input_path,
            processed_dir=processed_dir,
            report_path=report_path,
            json_report_path=json_report_path,
            figures_dir=figures_dir,
        )
        if versioned_run is not None:
            versioned_run.verify_inputs_unchanged()
            versioned_run.update({
                "target_definition": {
                    name: details["target_source"] for name, details in summary["targets"].items()
                },
            })
            versioned_run.finalize("completed")
    except Exception as error:
        if versioned_run is not None:
            versioned_run.finalize("failed", error)
        raise
    print(json.dumps({"raw_rows": summary["raw_rows"], "targets": summary["targets"]}, indent=2))


if __name__ == "__main__":
    main()