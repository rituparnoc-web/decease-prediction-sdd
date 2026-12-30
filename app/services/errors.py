"""Structured, path-free errors raised by the playground service layer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldIssue:
    field: str | None
    code: str
    message: str


class PlaygroundError(Exception):
    """Base class: carries an HTTP status, a stable error code, and a user-safe message."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, fields: list[FieldIssue] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fields = fields or []


class UnknownTaskError(PlaygroundError):
    status_code = 404
    code = "unknown_task"


class InputValidationError(PlaygroundError):
    status_code = 422
    code = "validation_error"


class MissingArtifactError(PlaygroundError):
    status_code = 503
    code = "missing_artifact"


class SchemaMismatchError(PlaygroundError):
    status_code = 503
    code = "schema_mismatch"


@dataclass(frozen=True)
class TaskStatus:
    available: bool
    reason: str | None = None
    message: str | None = None
