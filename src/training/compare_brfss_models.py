import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.file_utils import sha256_file
from src.features.brfss_2024 import (
    BRFSS_ACCESS_FEATURES,
    BRFSS_EXTENDED_FEATURES,
    BRFSS_INPUT_COLUMNS,
    BRFSS_SOURCE_REVISION,
    BRFSS_SOURCE_SHA256,
    BRFSS_TASKS,
    prepare_brfss_cohorts,
)
from src.training.config import BRFSS_CATEGORICAL_FEATURES, BRFSS_DATASET_NAMES, DATASET_CONFIGS, get_input_path
from src.training.logistic_baseline import (
    TrainingSettings,
    _build_features_and_target,
    _fit_model,
    _index_sha256,
    _select_brfss_thresholds,
    _binary_metrics_at_threshold,
)
from src.training.experiment_safety import VersionedRun


@dataclass(frozen=True)
class BRFSSComparisonInputs:
    expanded_features: pd.DataFrame
    expanded_cohorts: dict[str, pd.DataFrame]


def _load_comparison_inputs(source_path: Path) -> BRFSSComparisonInputs:
    source_sha256 = sha256_file(source_path)
    if source_sha256 != BRFSS_SOURCE_SHA256:
        raise ValueError(
            f"BRFSS source file does not match the pinned 2024 release: {source_sha256}."
        )

    raw_frame = pd.read_parquet(source_path, columns=list(BRFSS_INPUT_COLUMNS))
    expanded_features, expanded_cohorts = prepare_brfss_cohorts(
        raw_frame,
        feature_columns=BRFSS_EXTENDED_FEATURES,
    )
    return BRFSSComparisonInputs(expanded_features, expanded_cohorts)


def _load_splits(
    dataset_name: str,
    data_dir: Path,
    models_dir: Path,
    frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, TrainingSettings]:
    model_dir = models_dir / dataset_name
    config = json.loads((model_dir / "train_config.json").read_text(encoding="utf-8"))
    settings_values = dict(config["settings"])
    settings_values["c_grid"] = tuple(settings_values["c_grid"])
    settings = TrainingSettings(**settings_values)

    input_path = get_input_path(data_dir, dataset_name)
    input_sha256 = sha256_file(input_path)
    if input_sha256 != config.get("input_sha256"):
        raise ValueError(
            f"Prepared input for {dataset_name} does not match its saved training config. "
            "Regenerate the baseline model/config before comparing models."
        )

    if frame is None:
        frame = pd.read_csv(input_path)
    X_all, y_all, _, _ = _build_features_and_target(frame, DATASET_CONFIGS[dataset_name].target_column, dataset_name)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_all,
        y_all,
        train_size=settings.train_ratio,
        stratify=y_all,
        random_state=settings.random_state,
    )
    relative_val_ratio = settings.val_ratio / (settings.val_ratio + settings.test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=relative_val_ratio,
        stratify=y_temp,
        random_state=settings.random_state,
    )

    expected_hashes = config.get("split_index_sha256", {})
    actual_hashes = {
        "train": _index_sha256(X_train.index),
        "validation": _index_sha256(X_val.index),
        "test": _index_sha256(X_test.index),
    }
    if actual_hashes != expected_hashes:
        raise ValueError(
            f"Recreated split for {dataset_name} does not match saved split fingerprints. "
            "Refusing to compare models on different rows."
        )

    return X_train, y_train, X_val, y_val, X_test, y_test, settings


def _build_hist_gradient_boosting_pipeline(
    feature_columns: list[str],
    random_state: int,
    class_weight: str | None = "balanced",
) -> Pipeline:
    categorical_columns = [column for column in feature_columns if column in BRFSS_CATEGORICAL_FEATURES]
    numeric_columns = [column for column in feature_columns if column not in BRFSS_CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_columns),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.1,
                    max_iter=150,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    class_weight=class_weight,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _evaluate_model(
    model: Any,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> dict[str, Any]:
    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    thresholds = _select_brfss_thresholds(y_validation, validation_probabilities)

    def summarize(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
        default_predictions = probabilities >= 0.5
        return {
            "roc_auc": float(roc_auc_score(y_true, probabilities)),
            "pr_auc": float(average_precision_score(y_true, probabilities)),
            "brier_score": float(brier_score_loss(y_true, probabilities)),
            "f1_at_0_5": float(f1_score(y_true, default_predictions, zero_division=0)),
            "precision_at_0_5": float(precision_score(y_true, default_predictions, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_true, default_predictions, zero_division=0)),
            "confusion_matrix_at_0_5": confusion_matrix(y_true, default_predictions).tolist(),
        }

    precision_threshold = thresholds["precision_oriented_candidate"]["threshold"]
    return {
        "validation": summarize(y_validation, validation_probabilities),
        "validation_selected_threshold": thresholds["selected"],
        "selected_threshold_validation_metrics": _binary_metrics_at_threshold(
            y_validation,
            validation_probabilities,
            thresholds["selected"]["threshold"],
        ),
        "precision_oriented_candidate": {
            **thresholds["precision_oriented_candidate"],
            "validation_metrics": _binary_metrics_at_threshold(
                y_validation,
                validation_probabilities,
                precision_threshold,
            ),
        },
    }


def _evaluate_model_test(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    validation_metrics: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    probabilities = model.predict_proba(X_test)[:, 1]
    thresholds = validation_metrics["validation_selected_threshold"]
    precision_threshold = validation_metrics["precision_oriented_candidate"]["threshold"]

    default_predictions = probabilities >= 0.5
    test_metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "f1_at_0_5": float(f1_score(y_test, default_predictions, zero_division=0)),
        "precision_at_0_5": float(precision_score(y_test, default_predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_test, default_predictions, zero_division=0)),
        "confusion_matrix_at_0_5": confusion_matrix(y_test, default_predictions).tolist(),
    }
    return (
        {
            "test": test_metrics,
            "selected_threshold_test_metrics": _binary_metrics_at_threshold(
                y_test,
                probabilities,
                thresholds["threshold"],
            ),
            "precision_oriented_candidate": {
                **validation_metrics["precision_oriented_candidate"],
                "test_metrics": _binary_metrics_at_threshold(
                    y_test,
                    probabilities,
                    precision_threshold,
                ),
            },
        },
        probabilities,
    )


def _bootstrap_test_intervals(
    y_test: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    random_state: int,
    replicates: int = 200,
) -> dict[str, Any]:
    target = y_test.to_numpy(dtype=np.int8)
    positive_indices = np.flatnonzero(target == 1)
    negative_indices = np.flatnonzero(target == 0)
    if not positive_indices.size or not negative_indices.size:
        raise ValueError("Stratified bootstrap requires both outcome classes in the test split.")

    rng = np.random.default_rng(random_state)
    score_order = np.argsort(-probabilities, kind="stable")
    sorted_scores = probabilities[score_order]
    group_starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    sampled_metrics: dict[str, list[float]] = {
        "pr_auc": [],
        "roc_auc": [],
        "f1": [],
        "precision": [],
        "recall": [],
        "brier_score": [],
    }
    for _ in range(replicates):
        positive_multiplicity = np.bincount(
            rng.choice(positive_indices, size=len(positive_indices), replace=True),
            minlength=len(target),
        )
        negative_multiplicity = np.bincount(
            rng.choice(negative_indices, size=len(negative_indices), replace=True),
            minlength=len(target),
        )
        total_multiplicity = positive_multiplicity + negative_multiplicity

        # Pre-sorted score groups let each replicate reuse ranking order and avoid copying the cohort.
        positive_by_group = np.add.reduceat(positive_multiplicity[score_order], group_starts)
        negative_by_group = np.add.reduceat(negative_multiplicity[score_order], group_starts)
        cumulative_positive = np.cumsum(positive_by_group)
        cumulative_total = np.cumsum(positive_by_group + negative_by_group)
        cumulative_negative = np.cumsum(negative_by_group)
        positive_total = float(positive_by_group.sum())
        negative_total = float(negative_by_group.sum())

        observed_groups = cumulative_total > 0
        precision_by_group = np.divide(
            cumulative_positive[observed_groups],
            cumulative_total[observed_groups],
            out=np.zeros(int(observed_groups.sum()), dtype=float),
            where=cumulative_total[observed_groups] > 0,
        )
        recall_increments = positive_by_group[observed_groups] / positive_total
        sampled_metrics["pr_auc"].append(float(np.sum(precision_by_group * recall_increments)))

        negative_below = negative_total - cumulative_negative + negative_by_group
        auc_numerator = np.sum(
            positive_by_group * (negative_below - 0.5 * negative_by_group)
        )
        sampled_metrics["roc_auc"].append(float(auc_numerator / (positive_total * negative_total)))

        prediction = probabilities >= threshold
        true_positive = float(positive_multiplicity[prediction].sum())
        false_positive = float(negative_multiplicity[prediction].sum())
        precision_value = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall_value = true_positive / positive_total if positive_total else 0.0
        f1_value = (
            2 * precision_value * recall_value / (precision_value + recall_value)
            if precision_value + recall_value
            else 0.0
        )
        sampled_metrics["f1"].append(float(f1_value))
        sampled_metrics["precision"].append(float(precision_value))
        sampled_metrics["recall"].append(float(recall_value))
        sampled_metrics["brier_score"].append(
            float(np.sum(total_multiplicity * (probabilities - target) ** 2) / total_multiplicity.sum())
        )

    return {
        "method": "stratified respondent bootstrap; not survey-design based",
        "replicates": replicates,
        "confidence_level": 0.95,
        "metrics": {
            metric: {
                "lower": float(np.percentile(values, 2.5)),
                "upper": float(np.percentile(values, 97.5)),
            }
            for metric, values in sampled_metrics.items()
        },
    }


def _test_subgroup_metrics(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    subgroup_masks: dict[str, dict[str, pd.Series]] = {}
    if "SEXVAR" in X_test:
        subgroup_masks["sex"] = {
            "male": X_test["SEXVAR"] == 1,
            "female": X_test["SEXVAR"] == 2,
        }
    if "_AGE80" in X_test:
        ages = pd.to_numeric(X_test["_AGE80"], errors="coerce")
        subgroup_masks["age_band"] = {
            "18-44": ages.between(18, 44),
            "45-64": ages.between(45, 64),
            "65+": ages.ge(65),
        }

    output: dict[str, Any] = {}
    for grouping, groups in subgroup_masks.items():
        output[grouping] = {}
        for label, mask in groups.items():
            positions = np.flatnonzero(mask.fillna(False).to_numpy())
            target = y_test.iloc[positions]
            subset_probabilities = probabilities[positions]
            predictions = subset_probabilities >= threshold
            subgroup: dict[str, Any] = {
                "rows": int(len(positions)),
                "positive_count": int(target.sum()),
                "positive_prevalence": float(target.mean()) if len(target) else None,
                "f1": float(f1_score(target, predictions, zero_division=0)) if len(target) else None,
                "precision": float(precision_score(target, predictions, zero_division=0)) if len(target) else None,
                "recall": float(recall_score(target, predictions, zero_division=0)) if len(target) else None,
            }
            if target.nunique() == 2:
                subgroup["roc_auc"] = float(roc_auc_score(target, subset_probabilities))
                subgroup["pr_auc"] = float(average_precision_score(target, subset_probabilities))
            else:
                subgroup["roc_auc"] = None
                subgroup["pr_auc"] = None
            output[grouping][label] = subgroup
    return output


def _calibration_bins(
    y_true: pd.Series,
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None,
    bins: int = 10,
) -> list[dict[str, float | int]]:
    frame = pd.DataFrame(
        {
            "target": y_true.to_numpy(dtype=float),
            "probability": probabilities,
            "weight": np.ones(len(y_true)) if sample_weights is None else sample_weights,
        }
    )
    frame["bin"] = pd.qcut(frame["probability"], q=bins, labels=False, duplicates="drop")
    rows = []
    for _, group in frame.groupby("bin", observed=True):
        weights = group["weight"].to_numpy(dtype=float)
        rows.append(
            {
                "records": int(len(group)),
                "mean_predicted_probability": float(np.average(group["probability"], weights=weights)),
                "observed_positive_rate": float(np.average(group["target"], weights=weights)),
                "weight_sum": float(weights.sum()),
            }
        )
    return rows


def _evaluate_survey_weighted_validation(
    model: Pipeline,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    validation_weights: pd.Series,
) -> dict[str, Any]:
    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    validation_weight_values = validation_weights.to_numpy(dtype=float)

    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_probabilities,
        sample_weight=validation_weight_values,
    )
    f1_by_threshold = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    max_f1 = float(np.nanmax(f1_by_threshold))
    tied = np.flatnonzero(np.isclose(f1_by_threshold, max_f1))
    selected_index = int(tied[-1])
    recall_floor = 0.5
    precision_candidates = np.flatnonzero(recall[:-1] >= recall_floor)
    precision_index = int(precision_candidates[-1]) if precision_candidates.size else selected_index
    selected_threshold = float(thresholds[selected_index])
    precision_threshold = float(thresholds[precision_index])

    def metrics(
        y_true: pd.Series,
        probabilities: np.ndarray,
        sample_weights: np.ndarray | None,
        threshold: float,
    ) -> dict[str, Any]:
        prediction = probabilities >= threshold
        return {
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y_true, probabilities, sample_weight=sample_weights)),
            "pr_auc": float(average_precision_score(y_true, probabilities, sample_weight=sample_weights)),
            "brier_score": float(brier_score_loss(y_true, probabilities, sample_weight=sample_weights)),
            "f1": float(f1_score(y_true, prediction, sample_weight=sample_weights, zero_division=0)),
            "precision": float(precision_score(y_true, prediction, sample_weight=sample_weights, zero_division=0)),
            "recall": float(recall_score(y_true, prediction, sample_weight=sample_weights, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, prediction, sample_weight=sample_weights).tolist(),
        }

    val_default = metrics(y_validation, validation_probabilities, None, 0.5)
    return {
        "validation_weighted_pr_auc": float(
            average_precision_score(y_validation, validation_probabilities, sample_weight=validation_weight_values)
        ),
        "validation_unweighted": val_default,
        "validation_weighted": metrics(y_validation, validation_probabilities, validation_weight_values, 0.5),
        "weighted_selected_threshold": selected_threshold,
        "weighted_threshold_validation": metrics(
            y_validation,
            validation_probabilities,
            validation_weight_values,
            selected_threshold,
        ),
        "precision_oriented_threshold": precision_threshold,
    }


def _evaluate_survey_weighted_test(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_weights: pd.Series,
    validation_metrics: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    probabilities = model.predict_proba(X_test)[:, 1]
    test_weight_values = test_weights.to_numpy(dtype=float)

    def metrics(
        y_true: pd.Series,
        scores: np.ndarray,
        sample_weights: np.ndarray | None,
        threshold: float,
    ) -> dict[str, Any]:
        predictions = scores >= threshold
        return {
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y_true, scores, sample_weight=sample_weights)),
            "pr_auc": float(average_precision_score(y_true, scores, sample_weight=sample_weights)),
            "brier_score": float(brier_score_loss(y_true, scores, sample_weight=sample_weights)),
            "f1": float(f1_score(y_true, predictions, sample_weight=sample_weights, zero_division=0)),
            "precision": float(precision_score(y_true, predictions, sample_weight=sample_weights, zero_division=0)),
            "recall": float(recall_score(y_true, predictions, sample_weight=sample_weights, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, predictions, sample_weight=sample_weights).tolist(),
        }

    selected_threshold = validation_metrics["weighted_selected_threshold"]
    precision_threshold = validation_metrics["precision_oriented_threshold"]
    return (
        {
            "test_unweighted": metrics(y_test, probabilities, None, 0.5),
            "test_weighted": metrics(y_test, probabilities, test_weight_values, 0.5),
            "test_calibration_unweighted": _calibration_bins(y_test, probabilities, None),
            "test_calibration_survey_weighted": _calibration_bins(
                y_test,
                probabilities,
                test_weight_values,
            ),
            "weighted_threshold_test": metrics(
                y_test,
                probabilities,
                test_weight_values,
                selected_threshold,
            ),
            "precision_oriented_threshold_test_weighted": metrics(
                y_test,
                probabilities,
                test_weight_values,
                precision_threshold,
            ),
        },
        probabilities,
    )


def compare_dataset(
    dataset_name: str,
    data_dir: Path,
    models_dir: Path,
    source_path: Path,
    comparison_inputs: BRFSSComparisonInputs | None = None,
    output_models_dir: Path | None = None,
) -> dict[str, Any]:
    output_models_dir = output_models_dir or models_dir
    model_dir = output_models_dir / dataset_name
    model_dir.mkdir(parents=True, exist_ok=True)
    if comparison_inputs is None:
        comparison_inputs = _load_comparison_inputs(source_path)
    prepared_frame = pd.read_csv(get_input_path(data_dir, dataset_name))
    X_train, y_train, X_val, y_val, X_test, y_test, settings = _load_splits(
        dataset_name,
        data_dir,
        models_dir,
        frame=prepared_frame,
    )
    _, y_all, _, _ = _build_features_and_target(
        prepared_frame,
        DATASET_CONFIGS[dataset_name].target_column,
        dataset_name,
    )
    all_weights = pd.to_numeric(prepared_frame.loc[y_all.index, "_LLCPWT"], errors="coerce")
    train_weights = all_weights.loc[X_train.index]
    validation_weights = all_weights.loc[X_val.index]

    logistic_started = time.perf_counter()
    logistic_search = _fit_model(
        dataset_name=dataset_name,
        X_train=X_train,
        y_train=y_train,
        max_iter=settings.max_iter,
        c_grid=settings.c_grid,
        cv_max_folds=settings.cv_max_folds,
    )
    logistic_seconds = time.perf_counter() - logistic_started

    tree_model = _build_hist_gradient_boosting_pipeline(X_train.columns.tolist(), settings.random_state)
    tree_started = time.perf_counter()
    tree_model.fit(X_train, y_train)
    tree_seconds = time.perf_counter() - tree_started

    expanded_features = comparison_inputs.expanded_features
    expanded_cohorts = comparison_inputs.expanded_cohorts
    expanded_cohort = expanded_cohorts[dataset_name]
    expanded_X = expanded_cohort.drop(columns=["target", "_LLCPWT"])
    expanded_y = expanded_cohort["target"]
    base_y = pd.concat([y_train, y_val, y_test]).sort_index()
    if not base_y.index.equals(expanded_y.index) or not np.array_equal(
        base_y.to_numpy(dtype=np.int8),
        expanded_y.to_numpy(dtype=np.int8),
    ):
        raise ValueError(f"Expanded feature cohort labels do not align with baseline rows for {dataset_name}.")
    X_train_expanded = expanded_X.loc[X_train.index]
    X_val_expanded = expanded_X.loc[X_val.index]
    X_test_expanded = expanded_X.loc[X_test.index]

    expanded_tree = _build_hist_gradient_boosting_pipeline(
        X_train_expanded.columns.tolist(),
        settings.random_state,
    )
    expanded_tree_started = time.perf_counter()
    expanded_tree.fit(X_train_expanded, y_train)
    expanded_tree_seconds = time.perf_counter() - expanded_tree_started

    weighted_tree = _build_hist_gradient_boosting_pipeline(
        X_train_expanded.columns.tolist(),
        settings.random_state,
        class_weight=None,
    )
    normalized_train_weights = train_weights / train_weights.mean()
    weighted_tree_started = time.perf_counter()
    weighted_tree.fit(
        X_train_expanded,
        y_train,
        model__sample_weight=normalized_train_weights.to_numpy(dtype=float),
    )
    weighted_tree_seconds = time.perf_counter() - weighted_tree_started

    logistic_metrics = _evaluate_model(logistic_search.best_estimator_, X_val, y_val)
    tree_metrics = _evaluate_model(tree_model, X_val, y_val)
    expanded_tree_metrics = _evaluate_model(expanded_tree, X_val_expanded, y_val)
    models = {
        "logistic_regression": {
            **logistic_metrics,
            "best_params": logistic_search.best_params_,
            "training_seconds": round(logistic_seconds, 3),
            "cv_best_f1": float(logistic_search.best_score_),
        },
        "hist_gradient_boosting": {
            **tree_metrics,
            "parameters": {
                "learning_rate": 0.1,
                "max_iter": 150,
                "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
            },
            "training_seconds": round(tree_seconds, 3),
        },
        "hist_gradient_boosting_access_features": {
            **expanded_tree_metrics,
            "parameters": {
                "learning_rate": 0.1,
                "max_iter": 150,
                "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
            },
            "additional_features": list(BRFSS_ACCESS_FEATURES),
            "training_seconds": round(expanded_tree_seconds, 3),
        },
        "hist_gradient_boosting_survey_weighted": {
            "evaluation": _evaluate_survey_weighted_validation(
                weighted_tree,
                X_val_expanded,
                y_val,
                validation_weights,
            ),
            "parameters": {
                "learning_rate": 0.1,
                "max_iter": 150,
                "max_leaf_nodes": 15,
                "l2_regularization": 1.0,
                "class_weight": None,
                "sample_weight": "_LLCPWT normalized to mean 1 within training split",
            },
            "additional_features": list(BRFSS_ACCESS_FEATURES),
            "training_seconds": round(weighted_tree_seconds, 3),
        },
    }

    winner = max(
        (
            "logistic_regression",
            "hist_gradient_boosting",
            "hist_gradient_boosting_access_features",
        ),
        key=lambda name: models[name]["validation"]["pr_auc"],
    )
    candidate_path = model_dir / "hist_gradient_boosting_candidate.joblib"
    joblib.dump(tree_model, candidate_path)
    access_candidate_path = model_dir / "hist_gradient_boosting_access_candidate.joblib"
    joblib.dump(expanded_tree, access_candidate_path)
    weighted_candidate_path = model_dir / "hist_gradient_boosting_survey_weighted_candidate.joblib"
    joblib.dump(weighted_tree, weighted_candidate_path)

    feature_group_eda = {
        feature: {
            "missing_count": int(expanded_features[feature].isna().sum()),
            "missing_percent": float(expanded_features[feature].isna().mean() * 100),
            "valid_code_counts": {
                str(code): int(count)
                for code, count in expanded_features[feature].value_counts(dropna=False).sort_index().items()
            },
        }
        for feature in BRFSS_ACCESS_FEATURES
    }

    reference_model_dir = models_dir / dataset_name
    reference_metrics_path = reference_model_dir / "metrics.json"
    baseline_metrics_path = model_dir / "logistic_baseline_metrics.json"
    if reference_metrics_path.exists() and not baseline_metrics_path.exists():
        baseline_metrics_path.write_text(reference_metrics_path.read_text(encoding="utf-8"), encoding="utf-8")

    selected_result = models[winner]
    selected_model_family = winner
    selected_pipeline = {
        "logistic_regression": logistic_search.best_estimator_,
        "hist_gradient_boosting": tree_model,
        "hist_gradient_boosting_access_features": expanded_tree,
    }[winner]

    calibration_started = time.perf_counter()
    calibrated_pipeline = CalibratedClassifierCV(
        estimator=selected_pipeline,
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    if winner == "hist_gradient_boosting_access_features":
        calibrated_pipeline.fit(X_train_expanded, y_train)
        calibration_X_val = X_val_expanded
    else:
        calibrated_pipeline.fit(X_train, y_train)
        calibration_X_val = X_val
    calibration_seconds = time.perf_counter() - calibration_started
    calibrated_metrics = _evaluate_model(calibrated_pipeline, calibration_X_val, y_val)
    calibration_analysis = {
        "method": "sigmoid",
        "cross_validation_folds": 3,
        "fit_partition": "training only",
        "training_seconds": round(calibration_seconds, 3),
        "uncalibrated_validation_brier": selected_result["validation"]["brier_score"],
        "calibrated_validation_brier": calibrated_metrics["validation"]["brier_score"],
        "promoted": (
            calibrated_metrics["validation"]["brier_score"]
            < selected_result["validation"]["brier_score"]
        ),
    }
    calibrated_candidate_path = model_dir / "calibrated_pipeline_candidate.joblib"
    joblib.dump(calibrated_pipeline, calibrated_candidate_path)
    if calibration_analysis["promoted"]:
        selected_pipeline = calibrated_pipeline
        selected_result = {
            **selected_result,
            "validation": calibrated_metrics["validation"],
            "validation_selected_threshold": calibrated_metrics["validation_selected_threshold"],
            "selected_threshold_validation_metrics": calibrated_metrics["selected_threshold_validation_metrics"],
            "precision_oriented_candidate": calibrated_metrics["precision_oriented_candidate"],
        }
        winner = f"{winner}_sigmoid_calibrated"

    test_weights = all_weights.loc[X_test.index]
    test_inputs = {
        "logistic_regression": (logistic_search.best_estimator_, X_test, logistic_metrics),
        "hist_gradient_boosting": (tree_model, X_test, tree_metrics),
        "hist_gradient_boosting_access_features": (expanded_tree, X_test_expanded, expanded_tree_metrics),
    }
    test_probabilities: dict[str, np.ndarray] = {}
    for model_name, (model, X_test_model, validation_metrics) in test_inputs.items():
        test_metrics, probabilities = _evaluate_model_test(
            model,
            X_test_model,
            y_test,
            validation_metrics,
        )
        models[model_name].update(test_metrics)
        test_probabilities[model_name] = probabilities

    weighted_test_metrics, weighted_test_probabilities = _evaluate_survey_weighted_test(
        weighted_tree,
        X_test_expanded,
        y_test,
        test_weights,
        models["hist_gradient_boosting_survey_weighted"]["evaluation"],
    )
    models["hist_gradient_boosting_survey_weighted"]["evaluation"].update(weighted_test_metrics)
    test_probabilities["hist_gradient_boosting_survey_weighted"] = weighted_test_probabilities

    calibrated_test_metrics, calibrated_test_probabilities = _evaluate_model_test(
        calibrated_pipeline,
        X_test_expanded if selected_model_family == "hist_gradient_boosting_access_features" else X_test,
        y_test,
        calibrated_metrics,
    )
    calibration_analysis["uncalibrated_test_brier"] = models[selected_model_family]["test"]["brier_score"]
    calibration_analysis["calibrated_test_brier"] = calibrated_test_metrics["test"]["brier_score"]
    if calibration_analysis["promoted"]:
        selected_result.update(calibrated_test_metrics)
        test_probabilities["selected"] = calibrated_test_probabilities
    else:
        test_probabilities["selected"] = test_probabilities[selected_model_family]

    evaluation_X_test = (
        X_test_expanded
        if selected_model_family == "hist_gradient_boosting_access_features"
        else X_test
    )
    final_test_probabilities = test_probabilities["selected"]
    final_selected_threshold = selected_result["validation_selected_threshold"]["threshold"]
    uncertainty = _bootstrap_test_intervals(
        y_test,
        final_test_probabilities,
        final_selected_threshold,
        random_state=settings.random_state,
    )
    subgroup_metrics = _test_subgroup_metrics(
        evaluation_X_test,
        y_test,
        final_test_probabilities,
        final_selected_threshold,
    )
    selected_pipeline_path = model_dir / "selected_pipeline.joblib"
    joblib.dump(selected_pipeline, selected_pipeline_path)

    def standard_split(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "f1": result["f1_at_0_5"],
            "precision": result["precision_at_0_5"],
            "recall": result["recall_at_0_5"],
            "confusion_matrix": result["confusion_matrix_at_0_5"],
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
            "brier_score": result["brier_score"],
        }

    selected_threshold = selected_result["validation_selected_threshold"]
    precision_candidate = selected_result["precision_oriented_candidate"]
    serving_metrics = {
        "task_type": "binary",
        "model_family": winner,
        "best_params": selected_result.get("best_params", selected_result.get("parameters", {})),
        "validation": standard_split(selected_result["validation"]),
        "test": standard_split(selected_result["test"]),
        "threshold_analysis": {
            "default_threshold": 0.5,
            "selected": {
                **selected_threshold,
                "validation": selected_result["selected_threshold_validation_metrics"],
                "test": selected_result["selected_threshold_test_metrics"],
            },
            "precision_oriented_candidate": {
                **precision_candidate,
                "validation": precision_candidate["validation_metrics"],
                "test": precision_candidate["test_metrics"],
            },
        },
        "dataset_rows": int(len(X_train) + len(X_val) + len(X_test)),
        "rows_used": int(len(X_train) + len(X_val) + len(X_test)),
        "calibration": calibration_analysis,
        "test_confidence_intervals": uncertainty,
        "test_subgroup_metrics": subgroup_metrics,
    }
    (model_dir / "metrics.json").write_text(json.dumps(serving_metrics, indent=2), encoding="utf-8")

    reference_train_config_path = reference_model_dir / "train_config.json"
    train_config = json.loads(reference_train_config_path.read_text(encoding="utf-8"))
    train_config_path = model_dir / "train_config.json"
    train_config["selected_model"] = winner
    train_config["model_selection_metric"] = "validation PR-AUC"
    train_config["serving_pipeline_file"] = selected_pipeline_path.name
    train_config["calibration"] = calibration_analysis
    selected_features = (
        X_train_expanded.columns.tolist()
        if selected_model_family == "hist_gradient_boosting_access_features"
        else X_train.columns.tolist()
    )
    train_config["selected_features"] = selected_features
    train_config["selected_feature_group"] = (
        "healthcare_access_and_checkup_recency"
        if selected_model_family == "hist_gradient_boosting_access_features"
        else "baseline_12"
    )
    train_config["decision_thresholds"] = {
        "selected": {
            "threshold": selected_threshold["threshold"],
            "selection_rule": selected_threshold["selection_rule"],
        },
        "precision_oriented_candidate": {
            "threshold": precision_candidate["threshold"],
            "validation_recall_floor": precision_candidate["validation_recall_floor"],
            "selection_rule": precision_candidate["selection_rule"],
        },
    }
    train_config_path.write_text(json.dumps(train_config, indent=2), encoding="utf-8")

    if selected_model_family == "hist_gradient_boosting_access_features":
        schema_path = model_dir / "feature_schema.json"
        reference_schema_path = reference_model_dir / "feature_schema.json"
        schema = json.loads(reference_schema_path.read_text(encoding="utf-8"))
        schema["feature_columns"] = selected_features
        schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    return {
        "dataset": dataset_name,
        "rows_used": int(len(X_train) + len(X_val) + len(X_test)),
        "class_prevalence": float(y_train.mean()),
        "validation_selection_metric": "PR-AUC",
        "validation_pr_auc_winner": winner,
        "selected_pipeline_path": str(selected_pipeline_path),
        "candidate_model_path": str(candidate_path),
        "access_candidate_model_path": str(access_candidate_path),
        "survey_weighted_candidate_model_path": str(weighted_candidate_path),
        "calibrated_candidate_model_path": str(calibrated_candidate_path),
        "calibration_analysis": calibration_analysis,
        "test_confidence_intervals": uncertainty,
        "test_subgroup_metrics": subgroup_metrics,
        "feature_group_eda": feature_group_eda,
        "models": models,
    }


def build_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# BRFSS Model Comparison",
        "",
        "Logistic regression and fixed HistGradientBoosting baselines were evaluated on matching training, validation, and test rows. The third model adds healthcare-access/checkup-recency variables. Validation PR-AUC selects the serving model and validation Brier determines calibration promotion; only after those decisions are fixed are test metrics calculated for reporting.",
        "",
        "Primary model comparisons are unweighted. A separate survey-weighted HistGradientBoosting candidate uses _LLCPWT for fitting and weighted validation/test metrics. Weighted metrics use respondent weights but do not account for full BRFSS complex-design variance. The dataset remains cross-sectional and self-reported.",
        "",
        "| Task | Model | Added features | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 (0.5) | Test F1 (val threshold) | Test precision | Test recall | Brier | Fit seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        winner = result["validation_pr_auc_winner"]
        for model_name, metrics in result["models"].items():
            if model_name == "hist_gradient_boosting_survey_weighted":
                evaluation = metrics["evaluation"]
                test = evaluation["test_weighted"]
                validation_pr_auc = evaluation["validation_weighted_pr_auc"]
                test_pr_auc = test["pr_auc"]
                test_roc_auc = test["roc_auc"]
                test_f1_default = test["f1"]
                selected = evaluation["weighted_threshold_test"]
                precision = selected["precision"]
                recall = selected["recall"]
                brier = test["brier_score"]
            else:
                test = metrics["test"]
                validation_pr_auc = metrics["validation"]["pr_auc"]
                test_pr_auc = test["pr_auc"]
                test_roc_auc = test["roc_auc"]
                test_f1_default = test["f1_at_0_5"]
                selected = metrics["selected_threshold_test_metrics"]
                precision = selected["precision"]
                recall = selected["recall"]
                brier = test["brier_score"]
            lines.append(
                f"| {result['dataset']} | {model_name} | {', '.join(metrics.get('additional_features', [])) or '-'} | {validation_pr_auc:.4f} | "
                f"{test_pr_auc:.4f} | {test_roc_auc:.4f} | {test_f1_default:.4f} | "
                f"{selected['f1']:.4f} | {precision:.4f} | {recall:.4f} | "
                f"{brier:.4f} | {metrics['training_seconds']:.1f} |"
            )
        lines.append(f"\nValidation PR-AUC winner and promoted serving model: **{winner}**. Logistic artifacts remain available as the baseline.\n")
        lines.append("Additional-feature missingness and valid response-code counts:")
        for feature, details in result["feature_group_eda"].items():
            lines.append(
                f"- `{feature}`: {details['missing_count']:,} missing ({details['missing_percent']:.2f}%); "
                f"codes `{details['valid_code_counts']}`."
            )
        lines.append("")
        calibration = result["calibration_analysis"]
        lines.append(
            "Sigmoid calibration fit on training-only cross-validation: "
            f"validation Brier {calibration['uncalibrated_validation_brier']:.4f} -> "
            f"{calibration['calibrated_validation_brier']:.4f}; "
            f"{'promoted' if calibration['promoted'] else 'not promoted'} by validation Brier."
        )
        lines.append("")
        lines.append("Stratified respondent-bootstrap 95% CIs (not survey-design based):")
        lines.append("")
        lines.append("| Metric | 95% interval |")
        lines.append("|---|---:|")
        for metric, interval in result["test_confidence_intervals"]["metrics"].items():
            lines.append(f"| {metric} | [{interval['lower']:.4f}, {interval['upper']:.4f}] |")
        lines.append("")
        lines.append("Test subgroup results at the validation-selected threshold (unweighted):")
        lines.append("")
        lines.append("| Grouping | Group | N | Positive prevalence | F1 | Precision | Recall | ROC-AUC | PR-AUC |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for grouping, groups in result["test_subgroup_metrics"].items():
            for subgroup_name, subgroup in groups.items():
                lines.append(
                    f"| {grouping} | {subgroup_name} | {subgroup['rows']:,} | "
                    f"{subgroup['positive_prevalence']:.3%} | {subgroup['f1']:.4f} | "
                    f"{subgroup['precision']:.4f} | {subgroup['recall']:.4f} | "
                    f"{subgroup['roc_auc'] if subgroup['roc_auc'] is not None else '-'} | "
                    f"{subgroup['pr_auc'] if subgroup['pr_auc'] is not None else '-'} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "A sigmoid calibrator is fit using training-only cross-validation and promoted only when validation Brier score improves. Brier scores are reported on validation/test data. Threshold-derived metrics use validation-selected thresholds; weighted candidates are a sensitivity analysis and do not automatically replace the unweighted validation-PR-AUC winner.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare logistic regression with HistGradientBoosting on BRFSS tasks.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--source-file", default="data/external/brfss_2024.parquet")
    parser.add_argument("--output", default="reports/brfss-model-comparison.json")
    parser.add_argument("--markdown-output", default="docs/reports/brfss-model-comparison.md")
    parser.add_argument("--experiment-id")
    parser.add_argument("--experiment-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_id = getattr(args, "experiment_id", None)
    experiment_root = getattr(args, "experiment_root", None)
    if bool(experiment_id) != bool(experiment_root):
        raise ValueError("--experiment-id and --experiment-root must be provided together.")
    experiment_root_path = experiment_root if isinstance(experiment_root, Path) else None
    if experiment_id and experiment_root_path is None:
        raise ValueError("--experiment-root must be a filesystem path.")
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    source_path = Path(args.source_file)
    versioned_run = None
    output_models_dir = models_dir
    output_path = Path(args.output)
    markdown_path = Path(args.markdown_output)
    if experiment_id:
        if args.output != "reports/brfss-model-comparison.json" or args.markdown_output != "docs/reports/brfss-model-comparison.md":
            raise ValueError("Versioned comparison fixes report paths inside the experiment; omit --output and --markdown-output.")
        if experiment_root_path is None:
            raise ValueError("--experiment-root must be a filesystem path.")
        if not experiment_root_path.is_dir():
            raise FileNotFoundError(f"Experiment root directory does not exist: {experiment_root_path}")
        inputs = {"source_dataset": source_path}
        for dataset_name in BRFSS_DATASET_NAMES:
            model_dir = models_dir / dataset_name
            for name in ("train_config.json", "feature_schema.json", "metrics.json"):
                path = model_dir / name
                if path.exists():
                    inputs[f"{dataset_name}_{name[:-5]}"] = path
            config = json.loads((model_dir / "train_config.json").read_text(encoding="utf-8"))
            serving_model = model_dir / config.get("serving_pipeline_file", "selected_pipeline.joblib")
            inputs[f"{dataset_name}_serving_model"] = serving_model
            inputs[f"{dataset_name}_prepared_data"] = get_input_path(data_dir, dataset_name)
        output_paths = {
            "brfss_diabetes_artifacts": [
                f"models/brfss_diabetes/{name}" for name in (
                    "hist_gradient_boosting_candidate.joblib",
                    "hist_gradient_boosting_access_candidate.joblib",
                    "hist_gradient_boosting_survey_weighted_candidate.joblib",
                    "calibrated_pipeline_candidate.joblib",
                    "selected_pipeline.joblib",
                    "metrics.json", "train_config.json", "feature_schema.json",
                    "logistic_baseline_metrics.json",
                )
            ],
            "brfss_heart_artifacts": [
                f"models/brfss_heart/{name}" for name in (
                    "hist_gradient_boosting_candidate.joblib",
                    "hist_gradient_boosting_access_candidate.joblib",
                    "hist_gradient_boosting_survey_weighted_candidate.joblib",
                    "calibrated_pipeline_candidate.joblib",
                    "selected_pipeline.joblib",
                    "metrics.json", "train_config.json", "feature_schema.json",
                    "logistic_baseline_metrics.json",
                )
            ],
            "brfss_kidney_artifacts": [
                f"models/brfss_kidney/{name}" for name in (
                    "hist_gradient_boosting_candidate.joblib",
                    "hist_gradient_boosting_access_candidate.joblib",
                    "hist_gradient_boosting_survey_weighted_candidate.joblib",
                    "calibrated_pipeline_candidate.joblib",
                    "selected_pipeline.joblib",
                    "metrics.json", "train_config.json", "feature_schema.json",
                    "logistic_baseline_metrics.json",
                )
            ],
            "json_report": "reports/brfss-model-comparison.json",
            "markdown_report": "reports/brfss-model-comparison.md",
        }
        versioned_run = VersionedRun(
            experiment_root_path, experiment_id, "brfss_model_comparison",
            list(BRFSS_DATASET_NAMES), inputs, output_paths,
            metadata={
                "source_dataset_version": f"BRFSS 2024 pinned QuackRFSS revision {BRFSS_SOURCE_REVISION}",
                "source_checksum": sha256_file(source_path),
                "prepared_input_checksum": {
                    name: sha256_file(get_input_path(data_dir, name)) for name in BRFSS_DATASET_NAMES
                },
                "target_definition": {name: BRFSS_TASKS[name]["target_source"] for name in BRFSS_DATASET_NAMES},
                "feature_schema": {name: "reference schema plus configured access-feature comparison" for name in BRFSS_DATASET_NAMES},
                "excluded_features": ["_LLCPWT"],
                "split_strategy": "recreated from reference training settings and checked against stored split fingerprints",
                "random_seed": "per-dataset seed from reference train_config.json",
                "model_family": ["logistic_regression", "hist_gradient_boosting"],
                "selection_metric": "validation PR-AUC",
                "calibration_configuration": {"method": "sigmoid", "cross_validation_folds": 3, "fit_partition": "training only"},
                "classification_threshold": "selected on validation; preserved in isolated output configurations",
                "field_status": {
                    "source_dataset_version": "available",
                    "source_checksum": "available",
                    "prepared_input_checksum": "available_per_dataset_in_input_artifacts",
                    "random_seed": "available_per_dataset_in_reference_config",
                },
                "unknown_reasons": {
                    "source_checksum": "See input_artifact_hashes.source_dataset.",
                    "prepared_input_checksum": "See per-dataset input_artifact_hashes.",
                },
            },
            protected_input_directories=[data_dir, models_dir],
        )
        output_models_dir = versioned_run.output_path("models")
        output_path = versioned_run.output_path("reports/brfss-model-comparison.json")
        markdown_path = versioned_run.output_path("reports/brfss-model-comparison.md")
    try:
        comparison_inputs = _load_comparison_inputs(source_path)
    except Exception as error:
        if versioned_run is not None:
            versioned_run.finalize("failed", error)
        raise
    try:
        if versioned_run is None:
            results = [
                compare_dataset(name, data_dir, models_dir, source_path, comparison_inputs)
                for name in BRFSS_DATASET_NAMES
            ]
        else:
            results = [
                compare_dataset(name, data_dir, models_dir, source_path, comparison_inputs, output_models_dir)
                for name in BRFSS_DATASET_NAMES
            ]
        summary = {
            "primary_selection_metric": "validation PR-AUC",
            "test_set_used_for_selection": False,
            "test_evaluation": "performed after model and calibration decisions based on validation data",
            "results": results,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        markdown_path.write_text(build_markdown_report(results), encoding="utf-8")
        if versioned_run is not None:
            versioned_run.verify_inputs_unchanged()
            versioned_run.update({"prepared_input_checksum": {
                name: sha256_file(get_input_path(data_dir, name)) for name in BRFSS_DATASET_NAMES
            }})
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