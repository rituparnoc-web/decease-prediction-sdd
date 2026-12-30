"""Strict validation of submitted features against a task's input definition."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from app.services.errors import FieldIssue
from app.services.feature_specs import FeatureSpec
from app.services.tasks import TaskDefinition


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _check_value(spec: FeatureSpec, value: Any) -> FieldIssue | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return FieldIssue(spec.name, "invalid_type", "Enter a number, or leave this value blank.")
    if not math.isfinite(value):
        return FieldIssue(spec.name, "not_finite", "Enter a finite number.")

    if spec.kind == "choice":
        if float(value) not in {float(option) for option in spec.option_values()}:
            allowed = ", ".join(str(option) for option in spec.option_values())
            return FieldIssue(spec.name, "invalid_choice", f"Choose one of the listed option codes ({allowed}).")
        return None

    if spec.integer and not float(value).is_integer():
        return FieldIssue(spec.name, "non_integer", "Enter a whole number.")
    if spec.enforce_bounds:
        below = spec.minimum is not None and value < spec.minimum
        above = spec.maximum is not None and value > spec.maximum
        if below or above:
            return FieldIssue(
                spec.name,
                "out_of_range",
                f"Enter a value between {_format_number(spec.minimum)} and {_format_number(spec.maximum)}, or leave it blank.",
            )
    return None


def validate_features(task: TaskDefinition, features: Mapping[str, Any]) -> list[FieldIssue]:
    """Return one issue per invalid, missing, or unknown feature (empty when the input is valid).

    Every schema feature must be present. A null value means "missing" and is handled by the saved
    pipeline's imputer, matching the inference CLI. Unknown features are rejected rather than ignored.
    """

    issues: list[FieldIssue] = []
    for name in features:
        if name not in task.features:
            issues.append(FieldIssue(str(name)[:80], "unknown_feature", "This is not an input of the selected model."))

    for name, spec in task.features.items():
        if name not in features:
            issues.append(FieldIssue(name, "missing_feature", "Provide a value, or send null to leave it blank."))
            continue
        issue = _check_value(spec, features[name])
        if issue is not None:
            issues.append(issue)
    return issues
