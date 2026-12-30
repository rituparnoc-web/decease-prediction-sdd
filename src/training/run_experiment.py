"""Run supported research workflows in a newly reserved output directory."""

import argparse
import json
from pathlib import Path
from typing import Any

from src.training.config import DATASET_CONFIGS, PUBLIC_BENCHMARK_DATASET_NAMES, get_input_path
from src.training.experiment_safety import VersionedRun, contained_path
from src.training.logistic_baseline import TrainingSettings, train_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _populate_training(manifest: dict[str, Any], directory: Path, dataset: str) -> None:
    model_dir = contained_path(directory, f"models/{dataset}")
    config = json.loads((model_dir / "train_config.json").read_text(encoding="utf-8"))
    schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest.update({
        "prepared_input_checksum": config["input_sha256"],
        "feature_schema": schema["feature_columns"],
        "excluded_features": schema["dropped_columns"],
        "split_strategy": config["split_strategy"],
        "split_fingerprints": config["split_index_sha256"],
        "hyperparameters": {"settings": config["settings"], "selected": metrics["best_params"]},
        "selection_metric": config["model_selection"],
        "calibration_configuration": {"method": "none"},
        "classification_threshold": config["decision_thresholds"],
    })


def _populate_comparison(manifest: dict[str, Any], report: dict[str, Any]) -> bool:
    task = report["results"][0]
    metadata = task["metadata"]
    models = task["models"]
    manifest.update({
        "prepared_input_checksum": metadata["input_sha256"],
        "feature_schema": metadata["feature_columns"],
        "excluded_features": metadata["dropped_columns"],
        "split_strategy": metadata["split_strategy"],
        "split_fingerprints": metadata["split_index_sha256"],
        "random_seed": metadata["settings"]["random_state"],
        "model_family": list(models),
        "hyperparameters": {name: result.get("parameters") for name, result in models.items()},
        "selection_metric": task["selection_metric"],
        "calibration_configuration": {"method": "none"},
        "classification_threshold": {
            name: result.get("metrics", {}).get("selected_threshold")
            for name, result in models.items()
        },
    })
    return bool(task["selected_model"]) and all(
        result.get("status") == "completed" and result.get("test_status") == "completed"
        for result in models.values()
    )


def _validate(args: argparse.Namespace) -> None:
    root = args.experiment_root.resolve()
    protected = [PROJECT_ROOT / name for name in ("data", "models", "reports", "docs")]
    protected.extend([args.data_dir, args.models_dir])
    for location in protected:
        location = location.resolve()
        if root == location or root.is_relative_to(location):
            raise ValueError(f"Experiment root must be outside protected input and artifact directories: {location}")
    input_path = get_input_path(args.data_dir, args.dataset)
    if not input_path.is_file():
        raise FileNotFoundError(f"Prepared input does not exist: {input_path}")
    if args.workflow == "train" and args.max_iter <= 0:
        raise ValueError("--max-iter must be positive.")
    if args.workflow == "compare":
        reference = args.models_dir / args.dataset / "train_config.json"
        if args.dataset not in PUBLIC_BENCHMARK_DATASET_NAMES and not reference.is_file():
            raise FileNotFoundError(f"Reference training config does not exist: {reference}")


def run(args: argparse.Namespace) -> Path:
    _validate(args)
    dataset_config = DATASET_CONFIGS[args.dataset]
    input_artifacts = {"prepared_dataset": get_input_path(args.data_dir, args.dataset)}
    paths: dict[str, Any] = {
        "models": "models",
        "model_pipeline": f"models/{args.dataset}/logistic_pipeline.joblib" if args.workflow == "train" else f"models/{args.dataset}/",
        "metrics": f"models/{args.dataset}/metrics.json" if args.workflow == "train" else "comparison.json",
        "feature_schema": f"models/{args.dataset}/feature_schema.json" if args.workflow == "train" else None,
        "training_config": f"models/{args.dataset}/train_config.json" if args.workflow == "train" else None,
    }
    if args.workflow == "compare":
        input_artifacts["reference_training_config"] = args.models_dir / args.dataset / "train_config.json"
        paths.update({"json": "comparison.json", "markdown": "comparison.md", "chart": "comparison.png"})
    paths = {key: value for key, value in paths.items() if value is not None}
    config = dataset_config
    versioned_run = VersionedRun(
        args.experiment_root, args.experiment_id, f"{args.workflow}_{'logistic_training' if args.workflow == 'train' else 'model_comparison'}",
        args.dataset, input_artifacts, paths,
        metadata={
            "target_definition": {"column": config.target_column, "semantics": None},
            "random_seed": args.random_state if args.workflow == "train" else None,
            "model_family": "logistic_regression" if args.workflow == "train" else None,
            "field_status": {
                "source_dataset_version": "unavailable",
                "source_checksum": "unavailable",
                "prepared_input_checksum": "available_in_input_artifact_hashes",
                "target_definition": "available_column_semantics_unavailable",
                "random_seed": "available" if args.workflow == "train" else "available_in_reference_config",
                "model_family": "available" if args.workflow == "train" else "available_in_comparison_result",
            },
            "unknown_reasons": {
                "source_dataset_version": "Exact source release is not recorded for this prepared dataset.",
                "source_checksum": "Original source file is not tracked by this workflow.",
                "target_definition": "The configured target column is known; original source semantics require provenance.",
            },
        },
        protected_input_directories=[args.data_dir, args.models_dir]
        if args.workflow == "compare" else [args.data_dir],
    )
    directory = versioned_run.directory
    output_models_dir = versioned_run.output_path("models")
    try:
        if args.workflow == "train":
            settings = TrainingSettings(random_state=args.random_state, max_iter=args.max_iter)
            train_datasets([args.dataset], args.data_dir, output_models_dir, settings)
            _populate_training(versioned_run.manifest, directory, args.dataset)
            success = True
        else:
            from src.training.compare_models import run_comparison

            report = run_comparison(
                [args.dataset], data_dir=args.data_dir, models_dir=args.models_dir,
                candidate_dir=output_models_dir,
                output_path=versioned_run.output_path("comparison.json"),
                markdown_path=versioned_run.output_path("comparison.md"),
                chart_path=versioned_run.output_path("comparison.png"),
            )
            success = _populate_comparison(versioned_run.manifest, report)
        versioned_run.verify_inputs_unchanged()
        if not success:
            raise RuntimeError("One or more candidates or test evaluations failed; inspect comparison.json.")
        versioned_run.finalize("completed")
    except Exception as error:
        versioned_run.finalize("failed", error)
        raise
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("train", "compare"))
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_CONFIGS))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path,
                        help="Reference configs for comparison; never an output directory.")
    parser.add_argument("--random-state", type=int)
    parser.add_argument("--max-iter", type=int)
    args = parser.parse_args()
    if args.workflow == "train" and args.models_dir is not None:
        parser.error("--models-dir is only a comparison input; training output is always inside the experiment.")
    if args.models_dir is None:
        args.models_dir = Path("models")
    if args.workflow == "compare" and (args.random_state is not None or args.max_iter is not None):
        parser.error("Comparison settings come from reference configs; --random-state and --max-iter do not apply.")
    if args.random_state is None:
        args.random_state = 42
    if args.max_iter is None:
        args.max_iter = 2000
    print(f"Experiment completed: {run(args)}")


if __name__ == "__main__":
    main()
