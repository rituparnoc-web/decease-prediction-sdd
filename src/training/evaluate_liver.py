"""Run the frozen Phase 2B ILPD evaluation in a new experiment directory."""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.features.public_disease_benchmarks import (
    ILPD_COLUMNS,
    UCI_SOURCES,
    prepare_uci_liver,
)
from src.file_utils import sha256_file
from src.training.compare_models import (
    MODEL_LABELS,
    MODEL_NAMES,
    _best_f1_threshold,
    _binary_split_metrics,
    _build_candidate,
    _continuous_scores,
)
from src.training.config import DATASET_CONFIGS, get_input_path
from src.training.experiment_safety import VersionedRun, group_predictor_profiles
from src.training.logistic_baseline import (
    TrainingSettings,
    _assert_no_target_proxy_features,
    _find_target_proxy_features,
    _index_sha256,
    _split_train_validation_test,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = "uci_liver"
TARGET = DATASET_CONFIGS[DATASET].target_column
FEATURES = list(ILPD_COLUMNS[:-1])
SETTINGS = TrainingSettings()
REPEAT_SEEDS = (101, 211, 307)
BOOTSTRAP_SEED = 631
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_MINIMUM = 1900
EXPECTED_SOURCE = "60e18fbfe7f84daf58c178ea280ba5fe8db7e2507aabce01b57425b3b822cf0b"
EXPECTED_PREPARED = "18d70bde22b2a33c130c52630d6ead72e1da9dea5fb5608fe3f81d2e2318e190"
PROTOCOL = "docs/research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md"
PROTOCOL_SHA256 = "e13ce285a7471cbb2447f50dd8c869b9e91b103b4013bc48ee4387fb205f59e1"
THRESHOLD_RULE = "Maximize validation F1; highest threshold among np.isclose ties; positive if score >= threshold."


def _partition_summary(y: pd.Series, groups: pd.Series) -> dict[str, Any]:
    return {
        "rows": len(y),
        "groups": groups.nunique(),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "prevalence": float(y.mean()),
        "index_sha256": _index_sha256(y.index),
    }


def _checked_partitions(
    partitions: dict[str, pd.Index], y: pd.Series, groups: pd.Series, *,
    grouped: bool, context: str,
) -> dict[str, Any]:
    assigned = [i for index in partitions.values() for i in index]
    if len(assigned) != len(y) or set(assigned) != set(y.index) or len(set(assigned)) != len(y):
        raise ValueError(f"{context}: partitions must assign every row exactly once.")
    for name, index in partitions.items():
        if set(y.loc[index]) != {0, 1}:
            raise ValueError(f"{context}: {name} must contain both target classes.")
    memberships = {name: set(groups.loc[index]) for name, index in partitions.items()}
    overlaps = {
        f"{left}-{right}": len(memberships[left] & memberships[right])
        for i, left in enumerate(partitions) for right in list(partitions)[i + 1:]
    }
    if grouped and any(overlaps.values()):
        raise ValueError(f"{context}: exact-profile group overlap: {overlaps}.")
    return {
        "partitions": {name: _partition_summary(y.loc[idx], groups.loc[idx])
                       for name, idx in partitions.items()},
        "profile_overlap": overlaps,
    }


def holdout(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, settings: TrainingSettings = SETTINGS,
) -> tuple[dict[str, pd.Index], dict[str, Any]]:
    split = _split_train_validation_test(X, y, settings, groups=groups)
    indices = {name: x.index for name, x in zip(("train", "validation", "test"), split[:3], strict=True)}
    summary = _checked_partitions(indices, y, groups, grouped=True, context="Primary holdout")
    return indices, summary


def checked_folds(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, seed: int, *,
    grouped: bool = True, folds: int = SETTINGS.cv_max_folds,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    support = pd.DataFrame({"target": y, "group": groups}).groupby("target")["group"].nunique()
    if set(support.index) != {0, 1} or int(support.min()) < folds:
        raise ValueError(f"Seed {seed}: {folds}-fold CV requires at least {folds} groups per class; got {support.to_dict()}.")
    if grouped:
        splits = list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))
    if sorted(np.concatenate([score for _, score in splits]).tolist()) != list(range(len(y))):
        raise ValueError(f"Seed {seed}: CV must score every training row exactly once.")
    summaries = [
        _checked_partitions({"fit": X.index[fit], "score": X.index[score]}, y, groups,
                            grouped=grouped, context=f"Seed {seed}, fold {i + 1}")
        for i, (fit, score) in enumerate(splits)
    ]
    return splits, summaries


def _fit(
    name: str, X: pd.DataFrame, y: pd.Series, cv: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[Pipeline, dict[str, Any]]:
    model, _ = _build_candidate(DATASET, name, X.columns.tolist(), y, SETTINGS.random_state, grouped=True)
    if name in {"random_forest", "xgboost"}:
        model.set_params(model__n_jobs=1)
    result: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        if name == "logistic_regression":
            search = GridSearchCV(
                model, {"model__C": list(SETTINGS.c_grid)}, scoring="f1", cv=cv,
                n_jobs=1, refit=True, error_score="raise",
            )
            search.fit(X, y)
            model = search.best_estimator_
            result["c_search"] = [
                {"C": c, "mean_fold_f1": float(score)}
                for c, score in zip(SETTINGS.c_grid, search.cv_results_["mean_test_score"], strict=True)
            ]
        else:
            model.fit(X, y)
    result["parameters"] = {
        key: "NaN (missing sentinel)" if isinstance(value, float) and np.isnan(value) else value
        for key, value in model.named_steps["model"].get_params(deep=False).items()
    }
    result["warnings"] = dict(Counter(f"{w.category.__name__}: {w.message}" for w in emitted))
    return model, result


def _scores(model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    scores, probabilities = _continuous_scores(model, X, "binary")
    if not np.isfinite(scores).all():
        raise ValueError("Candidate returned non-finite binary scores.")
    return scores, probabilities


def validation_result(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    scores, probabilities = _scores(model, X)
    threshold, _ = _best_f1_threshold(y, scores)
    return {
        "metrics": _binary_split_metrics(y, scores, probabilities, threshold),
        "threshold": threshold,
        "score_type": "probability" if probabilities is not None else "decision_function",
    }


def validation_winner(results: dict[str, Any]) -> str:
    return max(MODEL_NAMES, key=lambda name: results[name]["metrics"]["pr_auc"])


def development_stability(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> dict[str, Any]:
    modes: dict[str, Any] = {}
    for mode in ("grouped", "row_wise"):
        records = []
        for seed in REPEAT_SEEDS:
            folds, summaries = checked_folds(X, y, groups, seed, grouped=mode == "grouped")
            for fold, ((fit, score), summary) in enumerate(zip(folds, summaries, strict=True), start=1):
                X_fit, y_fit = X.iloc[fit], y.iloc[fit]
                inner, inner_summary = checked_folds(X_fit, y_fit, groups.iloc[fit], SETTINGS.random_state)
                metrics = {}
                for name in MODEL_NAMES:
                    model, config = _fit(name, X_fit, y_fit, inner)
                    values, _ = _scores(model, X.iloc[score])
                    metrics[name] = {
                        "pr_auc": float(average_precision_score(y.iloc[score], values)),
                        "roc_auc": float(roc_auc_score(y.iloc[score], values)),
                        "C": config["parameters"]["C"] if name == "logistic_regression" else None,
                        "warnings": config["warnings"],
                    }
                ranking = sorted(MODEL_NAMES, key=lambda name: -metrics[name]["pr_auc"])
                records.append({
                    "seed": seed, "fold": fold,
                    **summary, "inner_logistic_cv": inner_summary, "models": metrics, "ap_ranking": ranking,
                })
        aggregate = {}
        for name in MODEL_NAMES:
            aggregate[name] = {
                metric: _distribution([r["models"][name][metric] for r in records])
                for metric in ("pr_auc", "roc_auc")
            }
            aggregate[name].update({
                "mean_rank": float(np.mean([r["ap_ranking"].index(name) + 1 for r in records])),
                "first_places": sum(r["ap_ranking"][0] == name for r in records),
            })
        modes[mode] = {"folds": records, "summary": aggregate, "invalid_folds": 0}
    differences = {
        str(seed): {
            name: float(np.mean([r["models"][name]["pr_auc"] for r in modes["grouped"]["folds"] if r["seed"] == seed])
                        - np.mean([r["models"][name]["pr_auc"] for r in modes["row_wise"]["folds"] if r["seed"] == seed]))
            for name in MODEL_NAMES
        } for seed in REPEAT_SEEDS
    }
    return {**modes, "grouped_minus_row_wise_mean_ap_by_seed": differences}


def _distribution(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": min(values), "max": max(values)}


def bootstrap_test(
    y: pd.Series, scores: np.ndarray, groups: pd.Series, threshold: float, *,
    draws: int = BOOTSTRAP_DRAWS, minimum: int = BOOTSTRAP_MINIMUM, seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if not y.index.equals(groups.index) or len(y) != len(scores) or groups.isna().any():
        raise ValueError("Bootstrap requires aligned scores, labels and non-missing profile groups.")
    if set(y) != {0, 1} or groups.nunique() < 2 or not 1 <= minimum <= draws:
        raise ValueError("Bootstrap requires both classes, multiple groups and a valid draw minimum.")
    labels = y.to_numpy()
    members = list(groups.groupby(groups, sort=False).indices.values())
    rng = np.random.default_rng(seed)
    metrics = {"pr_auc": [], "roc_auc": [], "f1": []}
    positives = scores >= threshold
    for sampled in rng.integers(len(members), size=(draws, len(members))):
        positions = np.concatenate([members[i] for i in sampled])
        target = labels[positions]
        if target.min() == target.max():
            continue
        metrics["pr_auc"].append(average_precision_score(target, scores[positions]))
        metrics["roc_auc"].append(roc_auc_score(target, scores[positions]))
        metrics["f1"].append(f1_score(target, positives[positions], zero_division=0))
    valid = len(metrics["pr_auc"])
    if valid < minimum:
        raise ValueError(f"Group bootstrap had {valid}/{draws} two-class draws; need {minimum}.")
    return {
        "seed": seed, "groups": len(members), "draws": draws, "valid_draws": valid,
        "invalid_draws": draws - valid, "percentiles": [2.5, 97.5],
        "intervals": {name: np.percentile(values, [2.5, 97.5], method="linear").tolist()
                      for name, values in metrics.items()},
    }


def _load_inputs(paths: dict[str, Path], hashes: dict[str, str]) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    if hashes["protocol"] != PROTOCOL_SHA256:
        raise ValueError("Phase 2B protocol does not match its frozen SHA-256.")
    preparation = json.loads(paths["preparation_manifest"].read_text(encoding="utf-8"))
    provenance = preparation["sources"][DATASET]
    if hashes["prepared"] != EXPECTED_PREPARED or hashes["source"] != EXPECTED_SOURCE or provenance["sha256"] != EXPECTED_SOURCE:
        raise ValueError("ILPD source/prepared SHA-256 does not match the registered protocol and preparation manifest.")
    frame = pd.read_csv(paths["prepared"])
    if frame.shape != (583, 11) or frame.columns.tolist() != [*FEATURES, TARGET]:
        raise ValueError("Unexpected ILPD input shape or feature/target schema.")
    target = frame[TARGET]
    if target.isna().any() or set(target) != {0, 1}:
        raise ValueError("ILPD labels must all be non-missing binary 0/1 values.")
    pd.testing.assert_frame_equal(frame, prepare_uci_liver(paths["source"]), check_dtype=False, check_exact=True)
    history = json.loads(paths["historical_report"].read_text(encoding="utf-8"))
    historical = next(row for row in history["results"] if row["dataset"] == DATASET)
    if historical["metadata"]["input_sha256"] != EXPECTED_PREPARED:
        raise ValueError("Historical liver report does not match the registered prepared input.")
    return frame[FEATURES], target.astype(int), historical


def _partitions(X: pd.DataFrame, y: pd.Series, groups: pd.Series, historical: dict[str, Any]) -> tuple[dict[str, pd.Index], dict[str, Any]]:
    indices, primary = holdout(X, y, groups)
    for (name, part), fraction in zip(primary["partitions"].items(), (0.7, 0.15, 0.15), strict=True):
        if abs(part["rows"] / len(y) - fraction) > 0.02 or abs(part["prevalence"] - y.mean()) > 0.02:
            raise ValueError(f"Primary {name} partition is outside the registered size/prevalence tolerance.")
    history_metadata = historical["metadata"]
    legacy_settings = TrainingSettings(**{**history_metadata["settings"], "c_grid": tuple(history_metadata["settings"]["c_grid"])})
    historic_split = _split_train_validation_test(X, y, legacy_settings)
    historic_indices = {name: x.index for name, x in zip(indices, historic_split[:3], strict=True)}
    historic = _checked_partitions(historic_indices, y, groups, grouped=False, context="Historical holdout")
    repeats = groups.isin(groups.value_counts().loc[lambda counts: counts > 1].index)
    for name, part in historic["partitions"].items():
        if (part["index_sha256"] != history_metadata["split_index_sha256"][name]
                or part["class_counts"] != history_metadata["split_class_counts"][name]):
            raise ValueError(f"Recreated historical {name} split does not match saved fingerprint/counts.")
    for summary, partition_indices in ((primary, indices), (historic, historic_indices)):
        for name, index in partition_indices.items():
            summary["partitions"][name]["repeated_profile_rows"] = int(repeats.loc[index].sum())
    return indices, {"primary": primary, "historical": historic, "group_size_counts": {
        str(k): int(v) for k, v in groups.value_counts().value_counts().sort_index().items()
    }, "exact_duplicate_rows_beyond_first": int(X.assign(**{TARGET: y}).duplicated().sum()),
        "conflicting_profile_groups": 0, "missing_cells": {key: int(n) for key, n in X.isna().sum().items()}}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _render(run: VersionedRun, development: dict[str, Any], selection: dict[str, Any], test: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout="constrained")
    for ax, mode in zip(axes, ("grouped", "row_wise"), strict=True):
        rows = development["stability"][mode]["folds"]
        ax.boxplot([[row["models"][name]["pr_auc"] for row in rows] for name in MODEL_NAMES],
                   tick_labels=["Logistic", "Forest", "XGBoost", "SVM", "MLP"])
        ax.set_title("Group-disjoint" if mode == "grouped" else "Row-wise diagnostic")
        ax.set_ylabel("Fold average precision")
    figure.suptitle("ILPD training-only stability (3 seeds x 5 folds)")
    figure.savefig(run.output_path("development.png"), dpi=150)
    plt.close(figure)

    lines = [
        "# ILPD duplicate-profile evaluation", "",
        f"Experiment: `{run.manifest['experiment_id']}`. Candidate-only; not for clinical use.", "",
        "| Candidate | Validation AP | ROC-AUC | F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, candidate in development["validation"].items():
        m = candidate["metrics"]
        lines.append(f"| {MODEL_LABELS[name]} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['at_selected_threshold']['f1']:.4f} |")
    metrics = test["metrics"]
    lines.extend([
        "", (f"Frozen winner: {MODEL_LABELS[selection['model']]}; "
             f"threshold {selection['threshold']:.8f} ({selection['score_type']})."),
        (f"Winner-only test: AP {metrics['pr_auc']:.4f}, ROC-AUC {metrics['roc_auc']:.4f}, "
         f"F1 {metrics['at_selected_threshold']['f1']:.4f}."),
        "", ("See `development.json`, `selection.json` and `test.json` for support, "
             "metrics, stability distributions and conditional group bootstrap intervals."),
        "", "![Training-only AP distributions](development.png)", "",
    ])
    with run.output_path("evaluation.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def _execute(run: VersionedRun, inputs: dict[str, Path]) -> None:
    X, y, historical = _load_inputs(inputs, run.manifest["input_artifact_hashes"])
    groups = group_predictor_profiles(X, y)
    indices, audit = _partitions(X, y, groups, historical)
    train, val = indices["train"], indices["validation"]
    X_train, y_train, train_groups = X.loc[train], y.loc[train], groups.loc[train]
    guard = _find_target_proxy_features(X_train, y_train)
    _assert_no_target_proxy_features(guard, DATASET, TARGET)
    cv, cv_summary = checked_folds(X_train, y_train, train_groups, SETTINGS.random_state)
    _write_json(run.output_path("splits.json"), {
        **audit, "profile_group_by_row": groups.tolist(),
        "indices": {name: index.tolist() for name, index in indices.items()},
        "primary_logistic_cv": cv_summary,
    })
    historical_winner = historical["selected_model"]
    development: dict[str, Any] = {
        "validation": {}, "train_only_target_proxy_guard": guard,
        "historical": {"winner": historical_winner,
                       "validation_pr_auc": {name: row["metrics"]["validation"]["pr_auc"]
                                             for name, row in historical["models"].items()},
                       "winner_test": historical["models"][historical_winner]["metrics"]["test"]},
    }
    for name in MODEL_NAMES:
        model, config = _fit(name, X_train, y_train, cv)
        validation = validation_result(model, X.loc[val], y.loc[val])
        artifact = run.output_path(f"candidates/{name}.joblib")
        artifact.parent.mkdir(exist_ok=True)
        joblib.dump(model, artifact)
        development["validation"][name] = {
            **config, **validation, "artifact": f"candidates/{name}.joblib", "sha256": sha256_file(artifact),
        }
    development["stability"] = development_stability(X_train, y_train, train_groups)
    _write_json(run.output_path("development.json"), development)
    winner = validation_winner(development["validation"])
    candidate = development["validation"][winner]
    selection = {
        "model": winner, "threshold": candidate["threshold"], "score_type": candidate["score_type"],
        "validation_average_precision": candidate["metrics"]["pr_auc"], "threshold_rule": THRESHOLD_RULE,
        "artifact": candidate["artifact"], "model_sha256": candidate["sha256"],
        "validation_index_sha256": _index_sha256(val),
    }
    run.verify_inputs_unchanged()
    _write_json(run.output_path("selection.json"), selection)
    run.update({
        "split_fingerprints": {name: _index_sha256(index) for name, index in indices.items()},
        "hyperparameters": {name: row["parameters"] for name, row in development["validation"].items()},
        "selected_model": winner, "classification_threshold": selection,
    })
    for field in ("split_fingerprints", "hyperparameters", "classification_threshold"):
        run.manifest["field_status"][field] = "available"
        run.manifest["unknown_reasons"].pop(field, None)

    test_index = indices["test"]
    model_path = run.output_path(selection["artifact"])
    if sha256_file(model_path) != selection["model_sha256"]:
        raise RuntimeError("Frozen model artifact hash changed before test evaluation.")
    model = joblib.load(model_path)
    scores, probabilities = _scores(model, X.loc[test_index])
    target = y.loc[test_index]
    threshold = selection["threshold"]
    test = {
        "selection_sha256": sha256_file(run.output_path("selection.json")),
        "test_index_sha256": _index_sha256(test_index),
        "metrics": _binary_split_metrics(target, scores, probabilities, threshold),
        "uncertainty": bootstrap_test(target, scores, groups.loc[test_index], threshold),
    }
    _write_json(run.output_path("test.json"), test)
    _render(run, development, selection, test)


def run_evaluation(root: Path, experiment_id: str) -> Path:
    source = UCI_SOURCES[DATASET]
    inputs = {
        "source": ROOT / "data/external" / source["filename"],
        "prepared": get_input_path(ROOT / "data/processed", DATASET),
        "preparation_manifest": ROOT / "reports/public-disease-dataset-preparation.json",
        "historical_report": ROOT / "reports/public-disease-model-comparison.json",
        "protocol": ROOT / PROTOCOL,
        "research_requirements": ROOT / "requirements-research.txt",
        **{f"code_{Path(name).stem}": ROOT / "src" / name for name in (
            "training/evaluate_liver.py", "training/compare_models.py", "training/config.py",
            "training/experiment_safety.py", "training/logistic_baseline.py",
            "features/public_disease_benchmarks.py", "file_utils.py",
        )},
    }
    run = VersionedRun(
        root, experiment_id, "ilpd_duplicate_profile_evaluation", DATASET, inputs,
        {"candidates": [f"candidates/{name}.joblib" for name in MODEL_NAMES],
         "splits": "splits.json", "development": "development.json", "selection": "selection.json",
         "test": "test.json", "markdown": "evaluation.md", "figure": "development.png"},
        metadata={
            "source_dataset_version": source["citation"], "source_checksum": EXPECTED_SOURCE,
            "prepared_input_checksum": EXPECTED_PREPARED,
            "target_definition": {"column": TARGET, "uci_selector": {"1": 1, "2": 0}},
            "feature_schema": FEATURES, "excluded_features": [TARGET, "derived profile group identifier"],
            "split_strategy": "Two-stage balance-selected GroupShuffleSplit; see registered protocol.",
            "random_seed": {"holdout": [42, 43], "training_and_inner_cv": 42,
                            "development": REPEAT_SEEDS, "bootstrap": BOOTSTRAP_SEED},
            "model_family": list(MODEL_NAMES), "selection_metric": "validation average precision",
            "calibration_configuration": {"method": "none"},
        },
    )
    try:
        with threadpool_limits(limits=1):
            _execute(run, inputs)
        run.verify_inputs_unchanged()
    except Exception as error:
        run.finalize("failed", error)
        raise
    run.finalize("completed")
    return run.directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    print(f"Experiment completed: {run_evaluation(args.experiment_root, args.experiment_id)}")


if __name__ == "__main__":
    main()
