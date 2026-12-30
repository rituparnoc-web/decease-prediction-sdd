"""Analyze Phase 2C Parkinson model explanations on training-only outer folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.file_utils import sha256_file
from src.training.evaluate_parkinsons import (
    EXPERIMENT_ID as PHASE_2C_ID,
    OUTER_FOLDS,
    OUTER_SEEDS,
    _build_fold_plan,
    _load_training_partition,
    _public_fold_plan,
)
from src.training.experiment_safety import VersionedRun


EXPERIMENT_ID = "phase2f-parkinsons-explanation-stability-v2"
PROTOCOL_SHA256 = "12bd7d72a6856d9cea0b510ac7fd1f5143509df5a95bb7fdb1b52c15b18ce130"
PHASE_2C_MANIFEST_SHA256 = "4a78b45b674b972cdf0454b59d73d2b91f8b286c6a21caf8540d123319bb6b97"
PHASE_2C_SPLIT_HASHES = {
    "train": "00bde5b9a76f312f971044bbecbcc416da2a22f81025e19efd427905edd50547",
    "validation": "f6093489f1c9eac27ac73d38dbdf01ac12c2c8f585542a8e3bb7492c5bb395b5",
    "test": "7bdb6a63a8e2b89b1694fd9cb7efcb77a01bd75b6630117e3d2bec8a67ffc020",
}
MODELS = ("logistic_regression", "random_forest")
MODEL_SEED_CODES = {"logistic_regression": 1, "random_forest": 2}
PERMUTATION_REPEATS = 20
PROBABILITY_REPLAY_ATOL = 2e-16
FEATURE_FAMILIES = {
    "frequency": ("MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"),
    "jitter": ("MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP"),
    "shimmer": (
        "MDVP:Shimmer",
        "MDVP:Shimmer(dB)",
        "Shimmer:APQ3",
        "Shimmer:APQ5",
        "MDVP:APQ",
        "Shimmer:DDA",
    ),
    "noise_harmonics": ("NHR", "HNR"),
    "nonlinear_dynamics": ("RPDE", "DFA", "spread1", "spread2", "D2", "PPE"),
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _validate_phase2c_run(run_directory: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = run_directory / "manifest.final.json"
    if sha256_file(manifest_path) != PHASE_2C_MANIFEST_SHA256:
        raise ValueError("Phase 2C final manifest hash differs from the frozen protocol.")
    manifest = _read_json(manifest_path)
    if manifest["experiment_id"] != PHASE_2C_ID or manifest["execution_status"] != "completed":
        raise ValueError("Phase 2C run is not the expected completed experiment.")

    input_paths = {
        role: Path(path).resolve()
        for role, path in manifest["input_artifact_paths"].items()
    }
    if set(input_paths) != set(manifest["input_artifact_hashes"]):
        raise ValueError("Phase 2C input path/hash roles do not match.")
    for role, path in input_paths.items():
        if sha256_file(path) != manifest["input_artifact_hashes"][role]:
            raise ValueError(f"Phase 2C input hash mismatch: {role}")

    output_paths: dict[str, Path] = {}
    for relative_path, expected_hash in manifest["output_artifact_hashes"].items():
        path = (run_directory / relative_path).resolve()
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Phase 2C output hash mismatch: {relative_path}")
        output_paths[relative_path] = path
    expected_models = {
        f"model_artifacts/{model}/seed-{seed}-outer-{fold}.joblib"
        for model in MODELS
        for seed in OUTER_SEEDS
        for fold in range(1, OUTER_FOLDS + 1)
    }
    if not expected_models.issubset(output_paths):
        raise ValueError("Phase 2C manifest is missing a required saved model pipeline.")
    if manifest["split_fingerprints"]["historical_partition"] != PHASE_2C_SPLIT_HASHES:
        raise ValueError("Phase 2C historical split fingerprints differ from protocol v1.")
    return manifest, output_paths


def _positive_probability(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("Phase 2F registered pipelines must expose predict_proba.")
    probabilities = np.asarray(estimator.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape != (len(features), 2):
        raise ValueError("Saved pipeline returned probabilities with an unexpected shape.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Saved pipeline returned non-finite probabilities.")
    return probabilities[:, 1]


def _probabilities_match(replayed: np.ndarray, saved: np.ndarray) -> bool:
    return replayed.shape == saved.shape and bool(
        np.allclose(replayed, saved, rtol=0.0, atol=PROBABILITY_REPLAY_ATOL)
    )


def _permuted_frame(
    features: pd.DataFrame,
    columns: tuple[str, ...],
    seed: int,
) -> pd.DataFrame:
    if not columns or any(column not in features for column in columns):
        raise ValueError("Permutation columns must be a non-empty subset of the predictors.")
    rng = np.random.default_rng(seed)
    row_order = rng.permutation(len(features))
    permuted = features.copy()
    permuted.loc[:, list(columns)] = features.iloc[row_order][list(columns)].to_numpy()
    return permuted


def _permutation_drops(
    estimator: Any,
    features: pd.DataFrame,
    target: pd.Series,
    columns: tuple[str, ...],
    seed: int,
) -> list[float]:
    drops = []
    baseline = float(average_precision_score(target, _positive_probability(estimator, features)))
    for repeat in range(PERMUTATION_REPEATS):
        permuted = _permuted_frame(features, columns, seed + repeat)
        permuted_ap = float(average_precision_score(target, _positive_probability(estimator, permuted)))
        drops.append(baseline - permuted_ap)
    return drops


def _distribution(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("Importance values must be non-empty and finite.")
    return {
        "mean_ap_drop": float(array.mean()),
        "std_ap_drop": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "positive_repeats": int((array > 0).sum()),
        "permutation_ap_drops": [float(value) for value in array],
    }


def _rank_summary(
    fold_results: list[dict[str, Any]],
    result_key: str,
    value_key: str,
) -> dict[str, dict[str, Any]]:
    all_names = sorted(
        {
            name
            for fold in fold_results
            for name in fold[result_key]
        }
    )
    ranks: dict[str, list[int]] = {name: [] for name in all_names}
    means: dict[str, list[float]] = {name: [] for name in all_names}
    for fold in fold_results:
        order = sorted(
            fold[result_key],
            key=lambda name: (-fold[result_key][name][value_key], name),
        )
        for rank, name in enumerate(order, start=1):
            ranks[name].append(rank)
            means[name].append(float(fold[result_key][name][value_key]))
    summary = {}
    for name in all_names:
        fold_means = np.asarray(means[name], dtype=float)
        summary[name] = {
            "mean_ap_drop_across_folds": float(fold_means.mean()),
            "std_ap_drop_across_folds": float(fold_means.std(ddof=1)),
            "mean_rank": float(np.mean(ranks[name])),
            "top_5_fold_count": int(sum(rank <= 5 for rank in ranks[name])),
            "positive_fold_count": int((fold_means > 0).sum()),
            "fold_count": int(len(fold_means)),
        }
    return dict(sorted(summary.items(), key=lambda item: (-item[1]["mean_ap_drop_across_folds"], item[0])))


def _coefficient_summary(coefficient_records: list[dict[str, Any]]) -> dict[str, Any]:
    features = sorted(
        {name for record in coefficient_records for name in record["standardized_coefficients"]}
    )
    summary = {}
    for feature in features:
        values = np.asarray(
            [record["standardized_coefficients"][feature] for record in coefficient_records],
            dtype=float,
        )
        positive = int((values > 0).sum())
        negative = int((values < 0).sum())
        sign = "positive" if positive > negative else "negative" if negative > positive else "tie"
        summary[feature] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "positive_fold_count": positive,
            "negative_fold_count": negative,
            "zero_fold_count": int((values == 0).sum()),
            "majority_sign": sign,
            "fold_count": int(len(values)),
        }
    return summary


def analyze(
    project_root: Path,
    run_root: Path,
    phase2c_run_directory: Path,
    protocol_path: Path,
) -> Path:
    project_root = project_root.resolve()
    phase2c_run_directory = phase2c_run_directory.resolve()
    protocol_path = protocol_path.resolve()
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 2F protocol does not exist: {protocol_path}")
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != PROTOCOL_SHA256:
        raise ValueError("Phase 2F protocol hash differs from the frozen registration.")
    phase2c_manifest, phase2c_outputs = _validate_phase2c_run(phase2c_run_directory)
    data_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    historical_report = project_root / "reports" / "public-disease-model-comparison.json"
    X_train, y_train, groups_train, training_metadata = _load_training_partition(
        data_dir,
        models_dir,
        historical_report,
    )
    if training_metadata["historical_split_index_sha256"] != PHASE_2C_SPLIT_HASHES:
        raise ValueError("Reconstructed historical training indexes differ from Phase 2C.")
    if len(X_train) != 132 or len(X_train.columns) != 22 or len(y_train) != 132:
        raise ValueError("Reconstructed Parkinson training partition differs from protocol v1.")
    if set(FEATURE_FAMILIES) == set() or set(X_train.columns) != {
        name for columns in FEATURE_FAMILIES.values() for name in columns
    }:
        raise ValueError("Predeclared feature families do not partition the 22 model predictors.")

    fold_plan = _build_fold_plan(X_train, y_train, groups_train)
    fold_plan_metadata = _public_fold_plan(fold_plan)
    if fold_plan_metadata != _read_json(phase2c_outputs["fold_plan.json"]):
        raise ValueError("Reconstructed grouped folds differ from the saved Phase 2C fold plan.")

    input_artifacts = {
        "phase2c_manifest": phase2c_run_directory / "manifest.final.json",
        "phase2c_protocol": phase2c_outputs["protocol.snapshot.md"],
        "phase2c_fold_plan": phase2c_outputs["fold_plan.json"],
        "phase2c_fold_metrics": phase2c_outputs["fold_metrics.json"],
        "phase2c_outer_oof_predictions": phase2c_outputs["outer_oof_predictions.csv"],
        "prepared_input": phase2c_manifest["input_artifact_paths"]["prepared_input"],
        "historical_comparison_report": historical_report,
        "phase2c_evaluator": project_root / "src" / "training" / "evaluate_parkinsons.py",
        "phase2f_analyzer": Path(__file__).resolve(),
        "phase2f_protocol": protocol_path,
    }
    for model in MODELS:
        for seed in OUTER_SEEDS:
            for fold_number in range(1, OUTER_FOLDS + 1):
                relative = (
                    f"model_artifacts/{model}/seed-{seed}-outer-{fold_number}.joblib"
                )
                input_artifacts[f"pipeline_{model}_{seed}_{fold_number}"] = phase2c_outputs[relative]

    run = VersionedRun(
        root=run_root,
        experiment_id=EXPERIMENT_ID,
        workflow_type="training_only_parkinsons_explanation_stability",
        dataset_id="uci_parkinsons",
        input_artifacts={key: Path(path) for key, path in input_artifacts.items()},
        output_artifact_paths={
            "fold_plan": "fold_plan.json",
            "fold_replay": "fold_replay.json",
            "explanations": "explanations.json",
            "summary": "summary.json",
            "protocol_snapshot": "protocol.snapshot.md",
        },
        metadata={
            "protocol_sha256": protocol_hash,
            "phase2c_manifest_sha256": PHASE_2C_MANIFEST_SHA256,
            "historical_split_index_sha256": training_metadata[
                "historical_split_index_sha256"
            ],
            "training_rows": len(X_train),
            "training_groups": int(groups_train.nunique()),
            "model_families": list(MODELS),
            "outer_seeds": list(OUTER_SEEDS),
            "outer_folds": OUTER_FOLDS,
            "permutation_repeats": PERMUTATION_REPEATS,
            "probability_replay_absolute_tolerance": PROBABILITY_REPLAY_ATOL,
            "model_fits": 0,
            "historical_validation_or_test_rows_used": False,
            "historical_validation_or_test_scored": False,
            "production_model_selected": False,
        },
    )
    try:
        run.output_path("protocol.snapshot.md").write_bytes(protocol_path.read_bytes())
        _write_json(run.output_path("fold_plan.json"), fold_plan_metadata)
        saved_oof = pd.read_csv(phase2c_outputs["outer_oof_predictions.csv"])
        saved_metrics = _read_json(phase2c_outputs["fold_metrics.json"])
        metrics_by_key = {
            (int(record["seed"]), int(record["outer_fold"]), record["model"]): record
            for record in saved_metrics
        }
        fold_replay: list[dict[str, Any]] = []
        fold_explanations: list[dict[str, Any]] = []
        coefficient_records: list[dict[str, Any]] = []

        for fold in fold_plan:
            seed = int(fold["seed"])
            fold_number = int(fold["outer_fold"])
            score_positions = np.asarray(fold["score_positions"], dtype=int)
            X_score = X_train.iloc[score_positions]
            y_score = y_train.iloc[score_positions]
            for model in MODELS:
                model_path = phase2c_outputs[
                    f"model_artifacts/{model}/seed-{seed}-outer-{fold_number}.joblib"
                ]
                estimator = joblib.load(model_path)
                probabilities = _positive_probability(estimator, X_score)
                baseline_ap = float(average_precision_score(y_score, probabilities))
                archived_rows = saved_oof[
                    (saved_oof["seed"] == seed)
                    & (saved_oof["outer_fold"] == fold_number)
                    & (saved_oof["model"] == model)
                ].set_index("row_index")
                expected_rows = X_score.index
                if len(archived_rows) != len(expected_rows) or set(archived_rows.index) != set(expected_rows):
                    raise ValueError(f"Saved OOF row identities differ: {model}, seed={seed}, fold={fold_number}.")
                archived_rows = archived_rows.loc[expected_rows]
                archived_probabilities = archived_rows["probability"].to_numpy(dtype=float)
                if not _probabilities_match(probabilities, archived_probabilities):
                    raise ValueError(f"Saved OOF probabilities differ: {model}, seed={seed}, fold={fold_number}.")
                if not np.array_equal(archived_rows["target"].to_numpy(dtype=int), y_score.to_numpy(dtype=int)):
                    raise ValueError(f"Saved OOF targets differ: {model}, seed={seed}, fold={fold_number}.")
                archived_metric = metrics_by_key[(seed, fold_number, model)]["metrics"]["average_precision"]
                if baseline_ap != float(archived_metric):
                    raise ValueError(f"Saved OOF AP differs: {model}, seed={seed}, fold={fold_number}.")
                fold_replay.append(
                    {
                        "seed": seed,
                        "outer_fold": fold_number,
                        "model": model,
                        "rows": int(len(y_score)),
                        "average_precision": baseline_ap,
                        "probabilities_within_registered_tolerance": True,
                        "targets_exactly_replayed": True,
                        "saved_metric_exactly_replayed": True,
                    }
                )

                feature_importances = {}
                for feature_index, feature in enumerate(X_train.columns):
                    random_seed = seed * 100_000 + fold_number * 1_000 + MODEL_SEED_CODES[model] * 100 + feature_index
                    drops = _permutation_drops(
                        estimator,
                        X_score,
                        y_score,
                        (feature,),
                        random_seed,
                    )
                    feature_importances[feature] = _distribution(drops)
                family_importances = {}
                for family_index, (family, columns) in enumerate(FEATURE_FAMILIES.items()):
                    random_seed = (
                        seed * 100_000
                        + fold_number * 1_000
                        + MODEL_SEED_CODES[model] * 100
                        + 50
                        + family_index
                    )
                    drops = _permutation_drops(
                        estimator,
                        X_score,
                        y_score,
                        columns,
                        random_seed,
                    )
                    family_importances[family] = _distribution(drops)
                fold_explanations.append(
                    {
                        "seed": seed,
                        "outer_fold": fold_number,
                        "model": model,
                        "rows": int(len(y_score)),
                        "baseline_average_precision": baseline_ap,
                        "individual_feature_importance": feature_importances,
                        "feature_family_importance": family_importances,
                    }
                )

                if model == "logistic_regression":
                    named_steps = getattr(estimator, "named_steps", {})
                    if "scaler" not in named_steps or "model" not in named_steps:
                        raise ValueError("Saved Logistic Regression pipeline lacks scaler/model steps.")
                    coefficients = np.asarray(named_steps["model"].coef_, dtype=float)
                    if coefficients.shape != (1, len(X_train.columns)):
                        raise ValueError("Saved Logistic Regression coefficient schema differs from predictors.")
                    selected_parameters = metrics_by_key[(seed, fold_number, model)][
                        "selected_parameters"
                    ]
                    coefficient_records.append(
                        {
                            "seed": seed,
                            "outer_fold": fold_number,
                            "selected_C": float(selected_parameters["model__C"]),
                            "standardized_coefficients": {
                                feature: float(value)
                                for feature, value in zip(X_train.columns, coefficients[0])
                            },
                        }
                    )

        model_summaries = {}
        for model in MODELS:
            model_folds = [item for item in fold_explanations if item["model"] == model]
            if len(model_folds) != OUTER_FOLDS * len(OUTER_SEEDS):
                raise ValueError(f"Unexpected number of explained folds for {model}.")
            model_summaries[model] = {
                "fold_count": len(model_folds),
                "feature_importance": _rank_summary(
                    [
                        {
                            "individual": fold["individual_feature_importance"]
                        }
                        for fold in model_folds
                    ],
                    "individual",
                    "mean_ap_drop",
                ),
                "feature_family_importance": _rank_summary(
                    [
                        {
                            "families": fold["feature_family_importance"]
                        }
                        for fold in model_folds
                    ],
                    "families",
                    "mean_ap_drop",
                ),
            }
        _write_json(run.output_path("fold_replay.json"), fold_replay)
        _write_json(
            run.output_path("explanations.json"),
            {
                "folds": fold_explanations,
                "logistic_coefficients_by_fold": coefficient_records,
            },
        )
        _write_json(
            run.output_path("summary.json"),
            {
                "models": model_summaries,
                "logistic_coefficient_stability": _coefficient_summary(coefficient_records),
                "method": {
                    "permutation_repeats_per_feature_or_family_per_fold": PERMUTATION_REPEATS,
                    "permutation_importance": "baseline AP minus shuffled AP",
                    "feature_families": {
                        family: list(columns) for family, columns in FEATURE_FAMILIES.items()
                    },
                    "folds_are_grouped_by_parsed_recording_prefix": True,
                    "fold_results_are_descriptive_not_independent": True,
                },
                "limitations": [
                    "Explanations use small outer scoring folds from the already-used historical training partition.",
                    "Correlated voice measures can substitute for each other; individual permutation can understate shared information.",
                    "Permutation importance and coefficients are not causal effects.",
                    "Parsed recording prefixes are not verified participant identities.",
                    "No confidence intervals, p-values, model refits, or historical validation/test scoring were performed.",
                ],
            },
        )
        run.update(
            {
                "execution_status": "completed",
                "quality_gate": "PASS",
                "fold_replay_count": len(fold_replay),
                "permuted_feature_fold_count": len(fold_explanations) * len(X_train.columns),
                "permuted_family_fold_count": len(fold_explanations) * len(FEATURE_FAMILIES),
                "historical_validation_or_test_rows_used": False,
                "historical_validation_or_test_scored": False,
                "model_fits": 0,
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
    parser.add_argument("--phase2c-run-directory", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    arguments = parser.parse_args(argv)
    manifest_path = analyze(
        arguments.project_root,
        arguments.run_root,
        arguments.phase2c_run_directory,
        arguments.protocol,
    )
    print(f"Completed Phase 2F explanation analysis: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
