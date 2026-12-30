"""Train and compare model families without changing serving artifacts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.file_utils import sha256_file as _sha256_file
from src.training.config import (
    BRFSS_CATEGORICAL_FEATURES,
    BRFSS_DATASET_NAMES,
    DATASET_CATEGORICAL_FEATURES,
    DATASET_CONFIGS,
    LEGACY_DATASET_NAMES,
    PUBLIC_BENCHMARK_DATASET_NAMES,
    get_input_path,
)
from src.training.logistic_baseline import (
    TrainingSettings,
    _assert_no_target_proxy_features,
    _build_pipeline as _build_logistic_pipeline,
    _find_target_proxy_features,
    _get_task_type,
    _index_sha256,
    _resolve_heart_feature_types,
    _fit_model,
    _build_features_and_target,
    _split_train_validation_test,
)


MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "linear_svm",
    "mlp",
)
BRFSS_MODEL_NAMES = (*MODEL_NAMES, "hist_gradient_boosting")
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "linear_svm": "Linear SVM",
    "mlp": "Neural network (MLP)",
    "hist_gradient_boosting": "HistGradientBoosting",
}
TASK_CAVEATS = {
    "uci_liver": "583-row single-source benchmark; treat this as exploratory, not independent clinical validation.",
    "uci_parkinsons": "195 voice recordings; splits are disjoint by parsed recording-name prefix, but participant-disjointness is unverified and each held-out group has limited support.",
    "uci_breast": "Features summarize digitized fine-needle-aspirate images; they are not routine questionnaire or general patient measurements.",
    "nhanes_anemia": "Anemia is defined from contemporaneous hemoglobin cutoffs; correlated CBC indices can reconstruct this label. This is classification of measured status, not future-risk prediction. Survey weights are excluded from predictors and these metrics are unweighted.",
}


@dataclass
class TaskSplits:
    dataset_name: str
    task_type: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_validation: pd.DataFrame
    y_validation: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    groups_train: pd.Series | None
    groups_validation: pd.Series | None
    groups_test: pd.Series | None
    metadata: dict[str, Any]


def _load_task_splits(dataset_name: str, data_dir: Path, models_dir: Path) -> TaskSplits:
    if dataset_name not in DATASET_CONFIGS:
        raise KeyError(f"Unsupported dataset: {dataset_name}")

    model_config_path = models_dir / dataset_name / "train_config.json"
    if not model_config_path.exists() and dataset_name not in PUBLIC_BENCHMARK_DATASET_NAMES:
        raise FileNotFoundError(f"Training config is required to reproduce the split: {model_config_path}")
    saved_config = (
        json.loads(model_config_path.read_text(encoding="utf-8"))
        if model_config_path.exists()
        else {}
    )
    if saved_config:
        settings_values = dict(saved_config["settings"])
        settings_values["c_grid"] = tuple(settings_values["c_grid"])
        settings = TrainingSettings(**settings_values)
    else:
        settings = TrainingSettings()

    input_path = get_input_path(data_dir, dataset_name)
    current_input_hash = _sha256_file(input_path)
    saved_input_hash = saved_config.get("input_sha256")
    input_matches_saved = current_input_hash == saved_input_hash if saved_input_hash else None
    if dataset_name in BRFSS_DATASET_NAMES and not input_matches_saved:
        raise ValueError(
            f"Prepared input for {dataset_name} does not match its saved training config. "
            "Regenerate the BRFSS baseline/config before comparing models."
        )

    frame = pd.read_csv(input_path)
    X_all, y_all, dropped_columns, dropped_reasons = _build_features_and_target(
        frame,
        DATASET_CONFIGS[dataset_name].target_column,
        dataset_name,
    )
    leakage_guard = _find_target_proxy_features(X_all, y_all)
    _assert_no_target_proxy_features(
        leakage_guard,
        dataset_name,
        DATASET_CONFIGS[dataset_name].target_column,
    )

    group_column = DATASET_CONFIGS[dataset_name].group_column
    groups = frame.loc[y_all.index, group_column] if group_column else None
    X_train, X_validation, X_test, y_train, y_validation, y_test = _split_train_validation_test(
        X_all,
        y_all,
        settings,
        groups=groups,
    )

    split_hashes = {
        "train": _index_sha256(X_train.index),
        "validation": _index_sha256(X_validation.index),
        "test": _index_sha256(X_test.index),
    }
    saved_split_hashes = saved_config.get("split_index_sha256", {})
    if input_matches_saved and saved_split_hashes and split_hashes != saved_split_hashes:
        raise ValueError(
            f"Recreated split for {dataset_name} differs from its saved split fingerprints. "
            "Refusing to compare models on different rows."
        )
    if dataset_name in BRFSS_DATASET_NAMES and split_hashes != saved_split_hashes:
        raise ValueError(
            f"Recreated BRFSS split for {dataset_name} differs from its saved split fingerprints."
        )

    split_class_counts = {
        name: {str(label): int(count) for label, count in target.value_counts().sort_index().items()}
        for name, target in (
            ("train", y_train),
            ("validation", y_validation),
            ("test", y_test),
        )
    }
    metadata = {
        "input_file": str(input_path),
        "input_sha256": current_input_hash,
        "reference_train_config_input_sha256": saved_input_hash,
        "input_matches_saved_training_config": input_matches_saved,
        "reference_train_config_present": bool(saved_config),
        "split_index_sha256": split_hashes,
        "split_strategy": "group-disjoint" if group_column else "stratified-row-wise",
        "group_column": group_column,
        "split_class_counts": split_class_counts,
        "split_group_counts": (
            {
                "train": int(groups.loc[X_train.index].nunique()),
                "validation": int(groups.loc[X_validation.index].nunique()),
                "test": int(groups.loc[X_test.index].nunique()),
            }
            if groups is not None
            else None
        ),
        "class_distribution": {
            str(label): int(count) for label, count in y_all.value_counts().sort_index().items()
        },
        "feature_columns": X_all.columns.tolist(),
        "dropped_columns": dropped_columns,
        "dropped_column_reasons": dropped_reasons,
        "target_leakage_guard": leakage_guard,
        "settings": {
            **settings.__dict__,
            "c_grid": list(settings.c_grid),
        },
    }
    return TaskSplits(
        dataset_name=dataset_name,
        task_type=_get_task_type(y_all),
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
        groups_train=groups.loc[X_train.index] if groups is not None else None,
        groups_validation=groups.loc[X_validation.index] if groups is not None else None,
        groups_test=groups.loc[X_test.index] if groups is not None else None,
        metadata=metadata,
    )


def _feature_types(dataset_name: str, feature_columns: list[str]) -> tuple[list[str], list[str]]:
    if dataset_name == "heart":
        return _resolve_heart_feature_types(feature_columns)
    if dataset_name in BRFSS_DATASET_NAMES:
        categorical = [column for column in feature_columns if column in BRFSS_CATEGORICAL_FEATURES]
        numeric = [column for column in feature_columns if column not in categorical]
        return numeric, categorical
    if dataset_name in DATASET_CATEGORICAL_FEATURES:
        categorical_features = set(DATASET_CATEGORICAL_FEATURES[dataset_name])
        categorical = [column for column in feature_columns if column in categorical_features]
        numeric = [column for column in feature_columns if column not in categorical_features]
        return numeric, categorical
    return feature_columns, []


def _build_preprocessor(
    dataset_name: str,
    feature_columns: list[str],
    *,
    scale_numeric: bool,
    dense_output: bool = False,
) -> ColumnTransformer:
    numeric_columns, categorical_columns = _feature_types(dataset_name, feature_columns)
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=numeric_steps), numeric_columns))
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=not dense_output,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0 if dense_output else 1.0,
    )


def _build_hist_gradient_boosting_pipeline(
    dataset_name: str,
    feature_columns: list[str],
    random_state: int,
) -> Pipeline:
    preprocessor = _build_preprocessor(
        dataset_name,
        feature_columns,
        scale_numeric=False,
        dense_output=True,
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
                    class_weight="balanced",
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _build_candidate(
    dataset_name: str,
    model_name: str,
    feature_columns: list[str],
    y_train: pd.Series,
    random_state: int,
    grouped: bool = False,
) -> tuple[Pipeline, dict[str, Any]]:
    class_counts = y_train.value_counts()
    binary = len(class_counts) == 2
    negative_count = int(class_counts.get(0, 1)) if binary else 1
    positive_count = int(class_counts.get(1, 1)) if binary else 1
    scale_pos_weight = negative_count / max(positive_count, 1)

    if model_name == "logistic_regression":
        estimator = _build_logistic_pipeline(dataset_name, feature_columns, max_iter=2000)
        return estimator, {"C_search": "training-only stratified CV", "class_weight": "balanced"}

    if model_name == "hist_gradient_boosting":
        if dataset_name not in BRFSS_DATASET_NAMES:
            raise ValueError("HistGradientBoosting is registered only for BRFSS tasks.")
        return _build_hist_gradient_boosting_pipeline(dataset_name, feature_columns, random_state), {
            "learning_rate": 0.1,
            "max_iter": 150,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
            "class_weight": "balanced",
        }

    scale_numeric = model_name in {"linear_svm", "mlp"}
    preprocessor = _build_preprocessor(
        dataset_name,
        feature_columns,
        scale_numeric=scale_numeric,
    )
    if model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=random_state,
        )
        params = {
            "n_estimators": 100,
            "max_depth": 16,
            "max_features": "sqrt",
            "min_samples_leaf": 5,
            "class_weight": "balanced_subsample",
            "n_jobs": 4,
        }
    elif model_name == "xgboost":
        parameters: dict[str, Any] = {
            "n_estimators": 180,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "n_jobs": 4,
            "random_state": random_state,
            "verbosity": 0,
        }
        if binary:
            parameters.update(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
            )
        else:
            parameters.update(
                objective="multi:softprob",
                eval_metric="mlogloss",
                num_class=int(y_train.nunique()),
            )
        classifier = XGBClassifier(**parameters)
        params = parameters
    elif model_name == "linear_svm":
        classifier = LinearSVC(
            C=1.0,
            class_weight="balanced",
            dual="auto",
            max_iter=5000,
            random_state=random_state,
        )
        params = {"C": 1.0, "class_weight": "balanced", "kernel": "linear", "max_iter": 5000}
    elif model_name == "mlp":
        early_stopping = not grouped
        classifier = MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=max(1, min(1024, int(len(y_train) * (0.8 if early_stopping else 1.0)))),
            learning_rate_init=0.001,
            max_iter=35,
            early_stopping=early_stopping,
            n_iter_no_change=5,
            validation_fraction=0.1,
            random_state=random_state,
        )
        params = {
            "hidden_layer_sizes": [32],
            "activation": "relu",
            "alpha": 0.0001,
            "batch_size": max(1, min(1024, int(len(y_train) * (0.8 if early_stopping else 1.0)))),
            "max_iter": 35,
            "early_stopping": early_stopping,
            "class_weight": "not supported by MLPClassifier",
        }
    else:
        raise KeyError(f"Unknown model candidate: {model_name}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", classifier)]), params


def _continuous_scores(model: Any, X: pd.DataFrame, task_type: str) -> tuple[np.ndarray, np.ndarray | None]:
    probabilities: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X))
    if task_type == "binary":
        if probabilities is not None:
            positive_index = list(model.classes_).index(1)
            return probabilities[:, positive_index], probabilities[:, positive_index]
        if hasattr(model, "decision_function"):
            return np.asarray(model.decision_function(X)).reshape(-1), None
        return np.asarray(model.predict(X), dtype=float), None
    if probabilities is not None:
        return probabilities, probabilities
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)), None
    return np.asarray(model.predict(X)), None


def _best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> tuple[float, str]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if not thresholds.size:
        raise ValueError("Cannot select a threshold from an empty validation score array.")
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = float(np.nanmax(f1_values))
    tied = np.flatnonzero(np.isclose(f1_values, best))
    best_index = int(tied[-1])
    return float(thresholds[best_index]), "maximize validation F1; choose highest threshold among ties"


def _threshold_metrics(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = scores >= threshold
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def _binary_split_metrics(
    y_true: pd.Series,
    scores: np.ndarray,
    probabilities: np.ndarray | None,
    threshold: float,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "prevalence": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if y_true.nunique() == 2 else None,
        "at_selected_threshold": _threshold_metrics(y_true, scores, threshold),
    }
    if probabilities is not None:
        output["brier_score"] = float(brier_score_loss(y_true, probabilities))
        output["at_default_threshold_0_5"] = _threshold_metrics(y_true, probabilities, 0.5)
    else:
        output["brier_score"] = None
        output["at_default_threshold_0_5"] = None
    return output


def _multiclass_split_metrics(
    model: Any,
    y_true: pd.Series,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    labels = list(model.classes_)
    class_precision, class_recall, class_f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=labels,
        zero_division=0,
    )
    try:
        roc_auc = float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        roc_auc = None
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
        "class_metrics": {
            str(label): {
                "precision": float(class_precision[index]),
                "recall": float(class_recall[index]),
                "f1": float(class_f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }


def _evaluate_candidate_validation(model: Any, splits: TaskSplits) -> dict[str, Any]:
    if splits.task_type == "binary":
        validation_scores, validation_probabilities = _continuous_scores(
            model, splits.X_validation, "binary"
        )
        threshold, threshold_rule = _best_f1_threshold(splits.y_validation, validation_scores)
        return {
            "validation": _binary_split_metrics(
                splits.y_validation,
                validation_scores,
                validation_probabilities,
                threshold,
            ),
            "selected_threshold": threshold,
            "threshold_selection_rule": threshold_rule,
            "selection_metric": "validation PR-AUC",
            "validation_selection_score": float(average_precision_score(splits.y_validation, validation_scores)),
        }

    validation_predictions = np.asarray(model.predict(splits.X_validation))
    validation_scores, _ = _continuous_scores(model, splits.X_validation, "multiclass")
    validation_metrics = _multiclass_split_metrics(
        model, splits.y_validation, validation_predictions, validation_scores
    )
    return {
        "validation": validation_metrics,
        "selected_threshold": None,
        "threshold_selection_rule": None,
        "selection_metric": "validation macro F1",
        "validation_selection_score": validation_metrics["macro_f1"],
    }


def _evaluate_candidate_test(
    model: Any,
    splits: TaskSplits,
    validation_metrics: dict[str, Any],
) -> dict[str, Any]:
    if splits.task_type == "binary":
        test_scores, test_probabilities = _continuous_scores(model, splits.X_test, "binary")
        return _binary_split_metrics(
            splits.y_test,
            test_scores,
            test_probabilities,
            validation_metrics["selected_threshold"],
        )

    test_predictions = np.asarray(model.predict(splits.X_test))
    test_scores, _ = _continuous_scores(model, splits.X_test, "multiclass")
    return _multiclass_split_metrics(model, splits.y_test, test_predictions, test_scores)


def _candidate_names(dataset_name: str) -> tuple[str, ...]:
    return BRFSS_MODEL_NAMES if dataset_name in BRFSS_DATASET_NAMES else MODEL_NAMES


def _fit_candidate(
    dataset_name: str,
    model_name: str,
    splits: TaskSplits,
) -> tuple[Any, dict[str, Any], float, list[str]]:
    settings = splits.metadata["settings"]
    if model_name == "logistic_regression":
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("always")
            search = _fit_model(
                dataset_name=dataset_name,
                X_train=splits.X_train,
                y_train=splits.y_train,
                max_iter=settings["max_iter"],
                c_grid=tuple(settings["c_grid"]),
                cv_max_folds=settings["cv_max_folds"],
                groups=splits.groups_train,
                random_state=settings["random_state"],
            )
        elapsed = time.perf_counter() - started
        captured_warnings = [str(record.message) for record in warning_records]
        return search.best_estimator_, search.best_params_, elapsed, captured_warnings

    model, parameters = _build_candidate(
        dataset_name,
        model_name,
        splits.X_train.columns.tolist(),
        splits.y_train,
        settings["random_state"],
        grouped=splits.groups_train is not None,
    )
    captured_warnings: list[str] = []
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always")
        model.fit(splits.X_train, splits.y_train)
    elapsed = time.perf_counter() - started
    captured_warnings = [str(record.message) for record in warning_records]
    return model, parameters, elapsed, captured_warnings


def _primary_metric(task_type: str) -> str:
    return "pr_auc" if task_type == "binary" else "macro_f1"


def _select_winner(models: dict[str, dict[str, Any]], task_type: str) -> str | None:
    leaders = _top_validation_models(models, task_type)
    return leaders[0] if leaders else None


def _top_validation_models(models: dict[str, dict[str, Any]], task_type: str) -> list[str]:
    metric_name = _primary_metric(task_type)
    successful = {
        name: result
        for name, result in models.items()
        if result.get("status") == "completed"
        and result.get("metrics", {}).get("validation", {}).get(metric_name) is not None
    }
    if not successful:
        return []
    best_score = max(
        result["metrics"]["validation"][metric_name] for result in successful.values()
    )
    return [
        name
        for name, result in successful.items()
        if np.isclose(result["metrics"]["validation"][metric_name], best_score)
    ]


def compare_one_dataset(
    dataset_name: str,
    data_dir: Path,
    models_dir: Path,
    candidate_dir: Path,
) -> dict[str, Any]:
    splits = _load_task_splits(dataset_name, data_dir, models_dir)
    candidate_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}
    artifact_dir = candidate_dir / dataset_name
    artifact_dir.mkdir(parents=True, exist_ok=True)

    for model_name in _candidate_names(dataset_name):
        try:
            model, parameters, fit_seconds, fit_warnings = _fit_candidate(dataset_name, model_name, splits)
            metrics = _evaluate_candidate_validation(model, splits)
            artifact_path = artifact_dir / f"{model_name}.joblib"
            joblib.dump(model, artifact_path)
            fitted_models[model_name] = model
            candidate_results[model_name] = {
                "status": "completed",
                "parameters": parameters,
                "training_seconds": round(fit_seconds, 3),
                "warnings": fit_warnings,
                "artifact_path": str(artifact_path),
                "artifact_sha256": _sha256_file(artifact_path),
                "metrics": metrics,
            }
        except Exception as error:
            candidate_results[model_name] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }

    selected_model = _select_winner(candidate_results, splits.task_type)
    if selected_model is not None:
        for model_name, model_result in candidate_results.items():
            if model_result.get("status") != "completed":
                continue
            try:
                model_result["metrics"]["test"] = _evaluate_candidate_test(
                    fitted_models[model_name],
                    splits,
                    model_result["metrics"],
                )
                model_result["test_status"] = "completed"
            except Exception as error:
                model_result["test_status"] = "failed"
                model_result["test_error"] = f"{type(error).__name__}: {error}"

    return {
        "dataset": dataset_name,
        "task_type": splits.task_type,
        "selection_metric": "validation PR-AUC" if splits.task_type == "binary" else "validation macro F1",
        "selected_model": selected_model,
        "validation_tied_models": _top_validation_models(candidate_results, splits.task_type),
        "primary_metric": _primary_metric(splits.task_type),
        "test_evaluation": "after validation-based model selection; test metrics are descriptive only",
        "metadata": splits.metadata,
        "models": candidate_results,
    }


def _chart_metric(result: dict[str, Any], split_name: str, task_type: str) -> float | None:
    return result.get("metrics", {}).get(split_name, {}).get(
        "pr_auc" if task_type == "binary" else "macro_f1"
    )


def build_comparison_chart(results: list[dict[str, Any]], output_path: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 2 if len(results) <= 4 else 3
    rows = int(np.ceil(len(results) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(16, 5.2 * rows), squeeze=False)
    colors = {"validation": "#277da1", "test": "#f8961e"}

    for axis, task_result in zip(axes.flat, results):
        dataset_name = task_result["dataset"]
        task_type = task_result["task_type"]
        successful = {
            name: value
            for name, value in task_result["models"].items()
            if value.get("status") == "completed"
        }
        names = list(successful)
        positions = np.arange(len(names), dtype=float)
        width = 0.38
        for offset, split_name in ((-width / 2, "validation"), (width / 2, "test")):
            values = [_chart_metric(successful[name], split_name, task_type) for name in names]
            axis.bar(
                positions + offset,
                [np.nan if value is None else value for value in values],
                width,
                label=split_name.title(),
                color=colors[split_name],
            )
        if task_type == "binary" and successful:
            prevalence = next(iter(successful.values()))["metrics"]["validation"]["prevalence"]
            axis.axhline(prevalence, color="#6c757d", linestyle="--", linewidth=1, label="Prevalence")
            axis.set_ylabel("Average precision (PR-AUC)")
        else:
            axis.set_ylabel("Macro F1")
        selected = task_result.get("selected_model")
        tied = task_result.get("validation_tied_models", [])
        tie_label = " (tie)" if len(tied) > 1 else ""
        title = f"{dataset_name}\nValidation leader: {MODEL_LABELS.get(selected, 'none')}{tie_label}"
        axis.set_title(title)
        axis.set_xticks(positions)
        axis.set_xticklabels(
            [MODEL_LABELS.get(name, name) for name in names],
            rotation=25,
            ha="right",
            fontsize=8,
        )
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.2)

    for axis in axes.flat[len(results):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            ncol=len(labels),
            frameon=False,
        )
    figure.suptitle(
        "Model comparison by task: validation selects; test reports generalization",
        fontsize=14,
        x=0.01,
        ha="left",
        y=0.99,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def build_markdown_report(
    results: list[dict[str, Any]],
    chart_reference: str = "../../reports/figures/model-comparison.png",
) -> str:
    lines = [
        "# Model Family Comparison",
        "",
        "Candidates are selected independently for each task using validation PR-AUC (binary) or validation macro F1 (multiclass). Test results are shown separately and do not determine model or threshold selection.",
        "",
        "BRFSS results describe classification of self-reported prior diagnoses, not prospective disease onset or clinical diagnosis. The NHANES anemia task uses a threshold-derived cross-sectional label. Each task is reported separately; metrics are not pooled across datasets.",
        "Public dataset sources, target rules, and limitations are documented in [PUBLIC-DISEASE-BENCHMARKS.md](../datasets/PUBLIC-DISEASE-BENCHMARKS.md).",
        "",
        "## Results",
        "",
    ]
    for task in results:
        metric = task["primary_metric"]
        lines.extend(
            [
                f"### {task['dataset']}",
                "",
                f"Task: {task['task_type']}; selection metric: {task['selection_metric']}; validation leader: **{MODEL_LABELS.get(task['selected_model'], 'none')}**.",
                "",
                *([TASK_CAVEATS[task["dataset"]], ""] if task["dataset"] in TASK_CAVEATS else []),
                f"| Model | Status | Validation {metric} | Test {metric} | Test accuracy | Fit seconds |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for model_name, model_result in task["models"].items():
            if model_result.get("status") != "completed":
                lines.append(
                    f"| {MODEL_LABELS[model_name]} | failed | - | - | - | - |"
                )
                lines.append("")
                lines.append(f"Failure: `{model_result.get('error', 'unknown error')}`")
                continue
            metrics = model_result["metrics"]
            validation = metrics["validation"]
            test = metrics.get("test", {})
            test_accuracy = test.get("accuracy")
            if task["task_type"] == "binary":
                test_accuracy = test.get("at_selected_threshold", {}).get("accuracy")
            lines.append(
                f"| {MODEL_LABELS[model_name]} | completed | {validation.get(metric, float('nan')):.4f} | "
                f"{test.get(metric, float('nan')):.4f} | {test_accuracy if test_accuracy is not None else float('nan'):.4f} | "
                f"{model_result['training_seconds']:.3f} |"
            )
            if model_result.get("test_status") == "failed":
                lines.append("")
                lines.append(f"Test evaluation failure: `{model_result.get('test_error', 'unknown error')}`")
        lines.append("")
        tied_models = task.get("validation_tied_models", [])
        if len(tied_models) > 1:
            tied_labels = ", ".join(MODEL_LABELS.get(name, name) for name in tied_models)
            lines.append(f"Validation metric tie: {tied_labels}.")
            lines.append("")
        if task["dataset"] == "kidney" and task["task_type"] == "binary":
            perfect_models = [
                name
                for name, model_result in task["models"].items()
                if model_result.get("status") == "completed"
                and model_result["metrics"]["validation"].get("pr_auc") == 1.0
                and model_result.get("test_status") == "completed"
                and model_result["metrics"]["test"].get("pr_auc") == 1.0
            ]
            if perfect_models:
                lines.append(
                    "Caution: validation and test PR-AUC are both 1.0 for multiple models on this small legacy dataset. "
                    "Treat this as a leakage/data-duplication investigation signal, not evidence of expected generalization."
                )
                lines.append("")
        if task["metadata"].get("reference_train_config_present") is False:
            lines.append(
                "Note: this public benchmark has no pre-existing project training config; "
                "the documented fixed-seed split was created for this comparison."
            )
            lines.append("")
        elif task["metadata"].get("input_matches_saved_training_config") is False:
            lines.append(
                "Note: the current input differs from the saved training-config hash. "
                "This comparison uses a newly recreated deterministic split; do not compare its metrics "
                "directly with the older saved report."
            )
            lines.append("")
        elif (
            task["metadata"].get("reference_train_config_present") is True
            and task["metadata"].get("input_matches_saved_training_config") is None
        ):
            lines.append(
                "Note: the saved training config has no input hash, so equivalence with the "
                "historical training input and split is unverified."
            )
            lines.append("")
    lines.extend(
        [
            "## Artifacts and Protocol",
            "",
            "Machine-readable metrics include input and split hashes, class counts, dropped columns, leakage-guard findings, candidate parameters, runtime, validation/test results, and failures. Candidate pipelines are saved separately from serving artifacts. Test scores are for final reporting only.",
            "",
            f"![Per-task model comparison]({chart_reference})",
            "",
        ]
    )
    return "\n".join(lines)


def run_comparison(
    dataset_names: list[str],
    data_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
    candidate_dir: Path = Path("models/comparison_candidates"),
    output_path: Path = Path("reports/model-comparison.json"),
    markdown_path: Path = Path("docs/reports/model-comparison.md"),
    chart_path: Path = Path("reports/figures/model-comparison.png"),
) -> dict[str, Any]:
    results = [
        compare_one_dataset(dataset_name, data_dir, models_dir, candidate_dir)
        for dataset_name in dataset_names
    ]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": 1,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
        },
        "selection_protocol": {
            "binary": "validation PR-AUC",
            "multiclass": "validation macro F1",
            "test_set_used_for_selection": False,
            "test_evaluation": "performed after per-task validation-based model selection",
        },
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    chart_results = [
        {**task, "task_type": task["task_type"]}
        for task in results
    ]
    build_comparison_chart(chart_results, chart_path)
    chart_reference = Path(os.path.relpath(chart_path, markdown_path.parent)).as_posix()
    markdown_path.write_text(build_markdown_report(results, chart_reference), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare model families per disease task.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "legacy-all", "brfss-all", "public-benchmarks", *DATASET_CONFIGS.keys()],
    )
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--candidate-dir", default="models/comparison_candidates")
    parser.add_argument("--output", default="reports/model-comparison.json")
    parser.add_argument("--markdown-output", default="docs/reports/model-comparison.md")
    parser.add_argument("--chart-output", default="reports/figures/model-comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "all":
        dataset_names = [*LEGACY_DATASET_NAMES, *BRFSS_DATASET_NAMES]
    elif args.dataset == "legacy-all":
        dataset_names = list(LEGACY_DATASET_NAMES)
    elif args.dataset == "brfss-all":
        dataset_names = list(BRFSS_DATASET_NAMES)
    elif args.dataset == "public-benchmarks":
        dataset_names = list(PUBLIC_BENCHMARK_DATASET_NAMES)
    else:
        dataset_names = [args.dataset]

    report = run_comparison(
        dataset_names,
        data_dir=Path(args.data_dir),
        models_dir=Path(args.models_dir),
        candidate_dir=Path(args.candidate_dir),
        output_path=Path(args.output),
        markdown_path=Path(args.markdown_output),
        chart_path=Path(args.chart_output),
    )
    failures = [
        f"{task['dataset']}/{name}: {candidate['error']}"
        for task in report["results"]
        for name, candidate in task["models"].items()
        if candidate["status"] != "completed"
    ]
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit("One or more model candidates failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()