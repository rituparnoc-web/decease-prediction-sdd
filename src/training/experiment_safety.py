"""Opt-in safeguards for separately versioned research experiments."""

import json
import platform
import re
import sys
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import pandas as pd

from src.file_utils import sha256_file


MANIFEST_FIELDS: dict[str, Any] = {
    "workflow_type": None,
    "experiment_id": None,
    "dataset_id": None,
    "source_dataset_version": None,
    "source_checksum": None,
    "prepared_input_checksum": None,
    "target_definition": None,
    "feature_schema": None,
    "excluded_features": None,
    "split_strategy": None,
    "split_fingerprints": None,
    "random_seed": None,
    "model_family": None,
    "hyperparameters": None,
    "selection_metric": None,
    "calibration_configuration": None,
    "classification_threshold": None,
    "python_version": platform.python_version(),
    "dependency_versions": {},
    "execution_command": list(sys.orig_argv),
    "input_artifact_paths": [],
    "input_artifact_hashes": {},
    "output_artifact_paths": {},
    "output_artifact_hashes": {},
    "execution_status": "planned",
    "failure_details": None,
    "field_status": {},
}


def group_predictor_profiles(features: pd.DataFrame, target: pd.Series) -> pd.Series:
    """Group identical predictor rows, rejecting conflicting or missing targets."""
    if features.empty or features.columns.has_duplicates:
        raise ValueError("Predictor profiles require rows and uniquely named feature columns.")
    if not features.index.equals(target.index):
        raise ValueError("Features and target must have the same ordered index.")
    if target.isna().any():
        raise ValueError("Predictor-profile grouping requires non-missing targets.")

    profiles = pd.MultiIndex.from_frame(features)
    codes, _ = pd.factorize(profiles, sort=False)
    groups = pd.Series(codes, index=features.index, name="profile_group")
    labels = pd.DataFrame({"group": codes, "target": target.to_numpy()})
    if (labels.groupby("group")["target"].nunique() > 1).any():
        raise ValueError("Identical predictor profiles have conflicting target labels.")
    return groups


def reserve_experiment_directory(root: Path, experiment_id: str) -> Path:
    """Atomically reserve a new experiment directory under an existing root."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", experiment_id, flags=re.ASCII):
        raise ValueError("Experiment ID must be 1-64 lowercase ASCII letters, digits, hyphens or underscores.")
    if re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])", experiment_id):
        raise ValueError("Experiment ID must not be a reserved Windows device name.")
    if not root.is_dir():
        raise FileNotFoundError(f"Experiment root directory does not exist: {root}")
    path = root / experiment_id
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"Experiment directory already exists: {path}. Choose a new experiment ID.") from error
    return path


def contained_path(directory: Path, relative_path: str) -> Path:
    """Resolve a workflow output path and reject paths outside its run directory."""
    root = directory.resolve()
    path = (root / relative_path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"Experiment output must be inside {root}: {relative_path}")
    return path


class VersionedRun:
    """Reserve one fresh run directory and write planned/final provenance manifests."""

    def __init__(
        self,
        root: Path,
        experiment_id: str,
        workflow_type: str,
        dataset_id: str | list[str] | None,
        input_artifacts: dict[str, Path],
        output_artifact_paths: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        protected_input_directories: list[Path] | None = None,
    ) -> None:
        resolved_root = root.resolve()
        candidate = (resolved_root / experiment_id).resolve()
        project_root = Path(__file__).resolve().parents[2]
        protected = [project_root / name for name in ("data", "models", "reports", "docs")]
        for path in protected:
            protected_path = path.resolve()
            if candidate.is_relative_to(protected_path) or protected_path.is_relative_to(candidate):
                raise ValueError(f"Experiment output must not overlap protected project artifacts: {protected_path}")
        inputs: dict[str, dict[str, str]] = {}
        input_directories: set[Path] = set()
        for role, path in input_artifacts.items():
            resolved = path.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"Required {role} input artifact was not found: {resolved}")
            input_directories.add(resolved.parent)
            inputs[role] = {"path": str(resolved), "sha256": sha256_file(resolved)}
        for input_directory in input_directories:
            if candidate.is_relative_to(input_directory):
                raise ValueError(f"Experiment output must be outside input artifact directories: {input_directory}")
        for directory in protected_input_directories or []:
            protected_input = directory.resolve()
            if candidate.is_relative_to(protected_input) or protected_input.is_relative_to(candidate):
                raise ValueError(f"Experiment output must not overlap protected input directories: {protected_input}")

        self.directory = reserve_experiment_directory(resolved_root, experiment_id)
        self.manifest: dict[str, Any] = {
            "schema_version": 2,
            **MANIFEST_FIELDS,
            "dependency_versions": dict(sorted(
                (dist.metadata["Name"], dist.version) for dist in distributions()
                if dist.metadata.get("Name")
            )),
            "workflow_type": workflow_type,
            "experiment_id": experiment_id,
            "dataset_id": dataset_id,
            "input_artifact_paths": {key: value["path"] for key, value in inputs.items()},
            "input_artifact_hashes": {key: value["sha256"] for key, value in inputs.items()},
            "output_artifact_paths": output_artifact_paths,
            "field_status": {},
            "unknown_reasons": {},
        }
        self.manifest["source_dataset_version"] = None
        self.manifest["source_checksum"] = None
        self.manifest["prepared_input_checksum"] = None
        self.manifest["target_definition"] = None
        self.manifest["feature_schema"] = None
        self.manifest["excluded_features"] = None
        self.manifest["split_strategy"] = None
        self.manifest["split_fingerprints"] = None
        self.manifest["random_seed"] = None
        self.manifest["model_family"] = None
        self.manifest["hyperparameters"] = None
        self.manifest["selection_metric"] = None
        self.manifest["calibration_configuration"] = None
        self.manifest["classification_threshold"] = None
        self.manifest["field_status"] = {
            key: "unknown" for key in MANIFEST_FIELDS if key not in {
                "workflow_type", "experiment_id", "dataset_id", "python_version",
                "dependency_versions", "execution_command", "input_artifact_paths",
                "input_artifact_hashes", "output_artifact_paths", "output_artifact_hashes",
                "execution_status", "failure_details", "field_status",
            }
        }
        self.manifest["unknown_reasons"] = {
            key: "Not available from the workflow inputs or saved configuration."
            for key, value in self.manifest.items()
            if value is None and key in self.manifest["field_status"]
        }
        self.manifest.update(metadata or {})
        for key, value in self.manifest["field_status"].copy().items():
            if value == "unknown" and self.manifest.get(key) is not None:
                self.manifest["field_status"][key] = "available"
        for key, status in self.manifest["field_status"].items():
            if status == "not_applicable" or status == "available" or status.startswith("available_"):
                self.manifest["unknown_reasons"].pop(key, None)
            elif key not in self.manifest["unknown_reasons"]:
                self.manifest["unknown_reasons"][key] = (
                    "The value is known to be unavailable."
                    if status == "unavailable"
                    else "The value is not available from the workflow inputs or saved configuration."
                )
        self.planned_manifest = contained_path(self.directory, "manifest.planned.json")
        self.final_manifest = contained_path(self.directory, "manifest.final.json")
        self._write_exclusive(self.planned_manifest, self.manifest)

    @staticmethod
    def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    def output_path(self, relative_path: str) -> Path:
        return contained_path(self.directory, relative_path)

    def update(self, metadata: dict[str, Any]) -> None:
        self.manifest.update(metadata)

    def verify_inputs_unchanged(self) -> None:
        for role, path in self.manifest["input_artifact_paths"].items():
            resolved = Path(path)
            actual_hash = sha256_file(resolved)
            expected_hash = self.manifest["input_artifact_hashes"][role]
            if actual_hash != expected_hash:
                raise RuntimeError(f"Input artifact changed during {self.manifest['workflow_type']}: {resolved}")

    def _hash_outputs(self) -> dict[str, str]:
        hashes = {}
        for path in sorted(self.directory.rglob("*")):
            if path.name in {"manifest.planned.json", "manifest.final.json"}:
                continue
            if path.is_file():
                resolved = contained_path(self.directory, str(path.relative_to(self.directory)))
                hashes[path.relative_to(self.directory).as_posix()] = sha256_file(resolved)
        return hashes

    def finalize(self, status: str, error: BaseException | None = None) -> Path:
        if status not in {"completed", "failed"}:
            raise ValueError("Final execution status must be completed or failed.")
        self.manifest["execution_status"] = status
        self.manifest["output_artifact_hashes"] = self._hash_outputs()
        self.manifest["failure_details"] = (
            {"type": type(error).__name__, "message": str(error)} if error is not None else None
        )
        self._write_exclusive(self.final_manifest, self.manifest)
        return self.final_manifest
