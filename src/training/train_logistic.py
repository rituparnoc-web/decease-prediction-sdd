import argparse
import json
from pathlib import Path

from src.training.config import BRFSS_DATASET_NAMES, DATASET_CONFIGS, LEGACY_DATASET_NAMES
from src.training.logistic_baseline import TrainingSettings, train_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train logistic regression baselines.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "brfss-all", *DATASET_CONFIGS.keys()],
        help="Dataset to train. 'all' keeps the original three datasets; use 'brfss-all' for the three BRFSS tasks.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing encoded dataset CSV files.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory where model artifacts will be saved.",
    )
    parser.add_argument("--random-state", default=42, type=int, help="Random seed for all splits.")
    parser.add_argument("--max-iter", default=2000, type=int, help="Maximum optimizer iterations.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dataset == "all":
        datasets = list(LEGACY_DATASET_NAMES)
    elif args.dataset == "brfss-all":
        datasets = list(BRFSS_DATASET_NAMES)
    else:
        datasets = [args.dataset]

    settings = TrainingSettings(random_state=args.random_state, max_iter=args.max_iter)
    result = train_datasets(
        dataset_names=datasets,
        data_dir=Path(args.data_dir),
        models_dir=Path(args.models_dir),
        settings=settings,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
