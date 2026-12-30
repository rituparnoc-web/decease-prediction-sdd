"""Orchestration of schema, metadata, and prediction requests for the playground API."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.services.artifacts import STATUS_SCHEMA_MISMATCH, ArtifactStore
from app.services.errors import (
    InputValidationError,
    MissingArtifactError,
    SchemaMismatchError,
    UnknownTaskError,
)
from app.services.presenters import (
    build_evaluation_context,
    build_metadata,
    build_schema,
    class_entries,
    model_family_id,
    model_family_label,
    serving_threshold,
    task_full_name,
)
from app.services.tasks import DISCLAIMER, FAMILIES, TASKS, TaskDefinition
from app.services.validation import validate_features
from src.inference.predict import CLASS_LABEL_MAPS, HEART_BASELINE_WARNING, _load_reference_frame, run_prediction

logger = logging.getLogger("playground")

API_VERSION = "1.0"
_WARNING_PATTERN = re.compile(r"^(?P<field>[^:]+): (?P<message>.+)$")


def _classify_warning(message: str) -> tuple[str, str]:
    if "missing or empty value" in message:
        return "missing_value", "info"
    if "not observed in encoded training data" in message:
        return "unobserved_category", "warning"
    if "suspicious" in message:
        return "suspicious_value", "warning"
    return "unexpected_value", "warning"


class PlaygroundService:
    def __init__(self, models_dir: Path | None = None, data_dir: Path | None = None) -> None:
        self.store = ArtifactStore(models_dir=models_dir, data_dir=data_dir)

    # ------------------------------------------------------------ lookup
    def _task(self, task_id: str) -> TaskDefinition:
        task = TASKS.get(task_id)
        if task is None:
            raise UnknownTaskError("The requested task is not one of the supported serving tasks.")
        return task

    def _available_task(self, task_id: str) -> TaskDefinition:
        task = self._task(task_id)
        status = self.store.status(task)
        if not status.available:
            if status.reason == STATUS_SCHEMA_MISMATCH:
                raise SchemaMismatchError(status.message or "The saved feature schema does not match this task.")
            raise MissingArtifactError(status.message or "The saved model for this task is not available.")
        return task

    # ------------------------------------------------------------- views
    def health(self) -> dict[str, Any]:
        statuses = [(task, self.store.status(task)) for task in TASKS.values()]
        all_ok = all(status.available for _, status in statuses)
        return {
            "status": "ok" if all_ok else "degraded",
            "service": "Disease Classification Research Playground",
            "api_version": API_VERSION,
            "tasks": [
                {"id": task.id, "available": status.available, "reason": status.reason}
                for task, status in statuses
            ],
        }

    def list_tasks(self) -> dict[str, Any]:
        tasks = []
        for task in TASKS.values():
            status = self.store.status(task)
            family_id = model_family_id(self.store.metrics(task)) if status.available else None
            tasks.append(
                {
                    "id": task.id,
                    "name": task.name,
                    "full_name": task_full_name(task),
                    "family": task.family,
                    "family_label": FAMILIES[task.family].label,
                    "dataset_name": task.dataset_name,
                    "summary": task.summary,
                    "target_definition": task.target_definition,
                    "population_note": task.population_note,
                    "input_semantics": task.input_semantics,
                    "feature_count": len(task.features),
                    "classes": class_entries(task),
                    "model_family": family_id,
                    "model_family_label": model_family_label(family_id),
                    "uses_decision_threshold": task.positive_class is not None,
                    "caveats": list(task.research_notes),
                    "available": status.available,
                    "unavailable_reason": status.reason,
                    "unavailable_message": status.message,
                }
            )
        return {
            "families": [
                {
                    "id": family.id,
                    "label": family.label,
                    "description": family.description,
                    "task_ids": [task.id for task in TASKS.values() if task.family == family.id],
                }
                for family in FAMILIES.values()
            ],
            "tasks": tasks,
            "disclaimer": DISCLAIMER,
        }

    def get_schema(self, task_id: str) -> dict[str, Any]:
        return build_schema(self._available_task(task_id), self.store)

    def get_metadata(self, task_id: str) -> dict[str, Any]:
        return build_metadata(self._available_task(task_id), self.store)

    # -------------------------------------------------------- prediction
    def predict(self, task_id: str, features: Mapping[str, Any]) -> dict[str, Any]:
        task = self._available_task(task_id)
        issues = validate_features(task, features)
        if issues:
            raise InputValidationError("Some inputs are missing or invalid. Review the highlighted fields.", issues)

        record = {name: features[name] for name in task.features}
        try:
            raw = run_prediction(
                task.dataset_name,
                record,
                models_dir=self.store.models_dir,
                data_dir=self.store.data_dir,
            )
        except FileNotFoundError as error:
            logger.error("Artifact missing for task %s (%s)", task.id, type(error).__name__)
            raise MissingArtifactError("The saved model for this task is not available.") from error
        except ValueError as error:
            logger.error("Pipeline rejected validated input for task %s (%s)", task.id, type(error).__name__)
            raise InputValidationError("The saved pipeline rejected this input.") from error

        return self._build_response(task, raw["results"][0], raw["pipeline_type"])

    def _build_response(self, task: TaskDefinition, result: Mapping[str, Any], pipeline_type: str) -> dict[str, Any]:
        paths = self.store.paths(task)
        raw_metrics = self.store.metrics(task)
        train_config = self.store.train_config(task)
        labels = CLASS_LABEL_MAPS[task.dataset_name]
        class_id = int(result["predicted_class"])

        probabilities = []
        for key, probability in sorted((result.get("class_probabilities") or {}).items(), key=lambda i: int(i[0])):
            probabilities.append(
                {
                    "class_id": int(key),
                    "label": labels[int(key)],
                    "display_label": task.class_display[int(key)],
                    "probability": float(probability),
                }
            )

        threshold_value = serving_threshold(task, train_config)
        threshold = None
        interpretation: list[str]
        if threshold_value is not None and task.positive_class is not None:
            positive = next(p for p in probabilities if p["class_id"] == task.positive_class)
            rule = ((train_config or {}).get("decision_thresholds") or {}).get("selected", {}).get("selection_rule")
            threshold = {
                "value": threshold_value,
                "rule": rule,
                "positive_class": task.positive_class,
                "positive_probability": positive["probability"],
                "meets_threshold": positive["probability"] >= threshold_value,
            }
            interpretation = [
                f"Class {task.positive_class} is predicted when its estimated probability is at least "
                f"{threshold_value:.4f}, a threshold selected on validation data.",
            ]
            if threshold_value < 0.5:
                interpretation.append(
                    "Because this threshold is below 0.5, class 1 can be predicted even when class 0 has the "
                    "higher estimated probability."
                )
            interpretation.append("Probabilities are sigmoid-calibrated model scores, not clinical risk.")
        else:
            interpretation = [
                "The predicted class follows the saved pipeline's default prediction rule.",
                "Probabilities are raw model scores from a logistic regression; no calibration analysis is recorded.",
            ]

        warnings: list[dict[str, Any]] = []
        for message in result.get("validation_warnings", []):
            if message == HEART_BASELINE_WARNING:
                continue
            match = _WARNING_PATTERN.match(message)
            field = match.group("field") if match and match.group("field") in task.features else None
            text = match.group("message") if field else message
            code, severity = _classify_warning(message)
            warnings.append(
                {
                    "scope": "input",
                    "severity": severity,
                    "code": code,
                    "field": field,
                    "message": text[:1].upper() + text[1:],
                }
            )
        model_warning = result.get("model_warning")
        if model_warning:
            warnings.append(
                {"scope": "model", "severity": "warning", "code": "model_limitation", "field": None, "message": model_warning}
            )

        family_id = model_family_id(raw_metrics)
        schema_hash = self.store.sha256(paths.schema)
        return {
            "task": {
                "id": task.id,
                "name": task.name,
                "full_name": task_full_name(task),
                "family": task.family,
                "family_label": FAMILIES[task.family].label,
                "dataset_name": task.dataset_name,
                "target_definition": task.target_definition,
            },
            "prediction": {
                "class_id": class_id,
                "label": labels[class_id],
                "display_label": task.class_display[class_id],
            },
            "probabilities": probabilities,
            "top_probability": result.get("top_class_probability"),
            "threshold": threshold,
            "interpretation": interpretation,
            "warnings": warnings,
            "research_notes": list(task.research_notes),
            "disclaimer": DISCLAIMER,
            "model": {
                "artifact_name": paths.model.name,
                "artifact_sha256": self.store.sha256(paths.model),
                "pipeline_type": pipeline_type,
                "model_family": family_id,
                "model_family_label": model_family_label(family_id),
                "feature_count": len(task.features),
                "schema_sha256": schema_hash,
            },
            "evaluation_context": build_evaluation_context(task, self.store),
        }

    # ----------------------------------------------------------- startup
    def warm_up(self) -> None:
        """Pre-load the large BRFSS reference files so the first prediction is not slow."""

        def _load() -> None:
            for task in TASKS.values():
                if task.positive_class is not None:
                    try:
                        _load_reference_frame(task.dataset_name, str(self.store.data_dir))
                    except Exception as error:  # noqa: BLE001 - warm-up must never stop the server
                        logger.warning("Warm-up skipped for %s (%s)", task.id, type(error).__name__)

        threading.Thread(target=_load, name="playground-warmup", daemon=True).start()
