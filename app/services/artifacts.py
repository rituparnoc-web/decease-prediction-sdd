"""Read-only access to saved serving artifacts, with path-free status reporting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.errors import TaskStatus
from app.services.tasks import REPO_ROOT, TaskDefinition
from src.inference.predict import _build_model_paths, _resolve_model_path
from src.training.config import DATASET_CONFIGS

STATUS_MISSING_ARTIFACT = "missing_artifact"
STATUS_SCHEMA_MISMATCH = "schema_mismatch"


@dataclass(frozen=True)
class ArtifactPaths:
    model: Path
    schema: Path
    metrics: Path
    train_config: Path


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class ArtifactStore:
    """Locates serving artifacts using the same resolution rules as the inference CLI."""

    def __init__(self, models_dir: Path | None = None, data_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else REPO_ROOT / "models"
        self.data_dir = Path(data_dir) if data_dir else REPO_ROOT / "data" / "processed"
        self._hash_cache: dict[Path, tuple[int, int, str]] = {}
        self._stats_cache: dict[str, tuple[int, int, dict[str, dict[str, Any]]]] = {}

    def paths(self, task: TaskDefinition) -> ArtifactPaths:
        model_dir, default_model, schema, metrics, train_config = _build_model_paths(
            task.dataset_name, self.models_dir
        )
        model = _resolve_model_path(model_dir, default_model, _read_json(train_config))
        return ArtifactPaths(model=model, schema=schema, metrics=metrics, train_config=train_config)

    def status(self, task: TaskDefinition) -> TaskStatus:
        paths = self.paths(task)
        if not paths.model.is_file() or not paths.schema.is_file():
            return TaskStatus(
                available=False,
                reason=STATUS_MISSING_ARTIFACT,
                message="The saved model or feature schema for this task is not available.",
            )
        try:
            columns = (_read_json(paths.schema) or {}).get("feature_columns", [])
        except (OSError, ValueError):
            columns = []
        if list(columns) != list(task.features):
            return TaskStatus(
                available=False,
                reason=STATUS_SCHEMA_MISMATCH,
                message="The saved feature schema does not match the input form definition for this task.",
            )
        return TaskStatus(available=True)

    def schema(self, task: TaskDefinition) -> dict[str, Any]:
        return _read_json(self.paths(task).schema) or {}

    def metrics(self, task: TaskDefinition) -> dict[str, Any] | None:
        return _read_json(self.paths(task).metrics)

    def train_config(self, task: TaskDefinition) -> dict[str, Any] | None:
        return _read_json(self.paths(task).train_config)

    def sha256(self, path: Path) -> str:
        stat = path.stat()
        cached = self._hash_cache.get(path)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self._hash_cache[path] = (stat.st_mtime_ns, stat.st_size, digest)
        return digest

    def observed_stats(self, task: TaskDefinition) -> dict[str, dict[str, Any]]:
        """Observed min/max/zero counts in the training file for features that opt in."""

        wanted = [name for name, spec in task.features.items() if spec.observed_stats]
        if not wanted:
            return {}
        path = self.data_dir / DATASET_CONFIGS[task.dataset_name].input_file
        if not path.is_file():
            return {}
        stat = path.stat()
        cached = self._stats_cache.get(task.dataset_name)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]

        frame = pd.read_csv(path, usecols=lambda column: column in wanted)
        stats: dict[str, dict[str, Any]] = {}
        for name in wanted:
            if name not in frame:
                continue
            values = pd.to_numeric(frame[name], errors="coerce")
            present = values.dropna()
            if present.empty:
                continue
            stats[name] = {
                "min": float(present.min()),
                "max": float(present.max()),
                "zero_count": int((present == 0).sum()),
                "rows": int(len(present)),
                "missing_count": int(values.isna().sum()),
            }
        self._stats_cache[task.dataset_name] = (stat.st_mtime_ns, stat.st_size, stats)
        return stats
