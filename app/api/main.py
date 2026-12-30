"""FastAPI application for the local research inference playground.

The API is a thin layer over the existing inference utilities. It binds to
localhost by default, enables no cross-origin access, never persists or logs
submitted records, and returns structured errors without filesystem paths or
stack traces.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Path as PathParam, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.routing import Match, Mount
from starlette.types import Scope

from app.api.schemas import (
    ErrorResponse,
    HealthResponse,
    MetadataResponse,
    PredictRequest,
    PredictResponse,
    SchemaResponse,
    TaskListResponse,
)
from app.services.errors import PlaygroundError
from app.services.playground import API_VERSION, PlaygroundService
from app.services.tasks import REPO_ROOT

logger = logging.getLogger("playground")

DEFAULT_STATIC_DIR = REPO_ROOT / "app" / "web" / "dist"
DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1")
MAX_BODY_BYTES = 16 * 1024
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}

TaskId = PathParam(min_length=1, max_length=64, description="Serving task identifier.")


class _WebMount(Mount):
    """Serve the built frontend for every path except the API namespace.

    A plain mount at "/" fully matches API paths too, which would turn a wrong
    method on a real endpoint (for example GET /api/predict) into a 404 instead
    of a 405 once the frontend has been built.
    """

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        path = scope.get("path", "")
        if path == "/api" or path.startswith("/api/"):
            return Match.NONE, {}
        return super().matches(scope)

_NOT_BUILT_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Research Playground API</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem;color:#1f2a3d}
code{background:#eef2f7;padding:.1rem .35rem;border-radius:4px}</style></head>
<body><h1>Disease Classification Research Playground</h1>
<p>The API is running, but the web interface has not been built yet.</p>
<p>Build it with <code>npm install</code> and <code>npm run build</code> inside <code>app/web</code>,
or start everything with <code>scripts/start-playground.ps1</code>.</p>
<p>API health: <a href="/api/health"><code>/api/health</code></a>. Research use only; not a clinical tool.</p>
</body></html>"""


def _error_response(
    status_code: int,
    code: str,
    message: str,
    fields: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "fields": fields or []}},
    )


def _request_error_fields(error: RequestValidationError) -> list[dict[str, Any]]:
    """Summarize schema errors by field without echoing any submitted value."""
    fields: list[dict[str, Any]] = []
    seen: set[str | None] = set()
    for item in error.errors():
        location = [str(part) for part in item.get("loc", ()) if part != "body"]
        if len(location) > 1 and location[0] == "features":
            field: str | None = location[1]
            message = "Enter a number, or leave this value blank."
            code = "invalid_type"
        elif location and not location[0].isdigit():
            field = location[0]
            message = "This value is required." if item.get("type") == "missing" else "This value is not valid."
            code = "missing_field" if item.get("type") == "missing" else "invalid_request"
        else:
            field = None
            message = "The request body is not valid JSON in the expected format."
            code = "invalid_request"
        if field not in seen:
            seen.add(field)
            fields.append({"field": field, "code": code, "message": message})
    return fields


def create_app(
    models_dir: Path | None = None,
    data_dir: Path | None = None,
    static_dir: Path | None = None,
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS,
    warm_up: bool = True,
) -> FastAPI:
    service = PlaygroundService(models_dir=models_dir, data_dir=data_dir)
    web_root = Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if warm_up:
            service.warm_up()
        yield

    app = FastAPI(
        title="Disease Classification Research Playground API",
        version=API_VERSION,
        description="Local, research-only inference over the saved serving models. Not a clinical tool.",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.service = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware("http")
    async def protect_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None or not length.isdigit():
                return _error_response(411, "length_required", "A Content-Length header is required.")
            if int(length) > MAX_BODY_BYTES:
                return _error_response(413, "payload_too_large", "The request body is too large.")
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
        return response

    @app.exception_handler(PlaygroundError)
    async def handle_playground_error(_: Request, error: PlaygroundError) -> JSONResponse:
        fields = [{"field": issue.field, "code": issue.code, "message": issue.message} for issue in error.fields]
        return _error_response(error.status_code, error.code, error.message, fields)

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(_: Request, error: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "validation_error",
            "The request is not valid. Review the highlighted fields.",
            _request_error_fields(error),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_: Request, error: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "http_error")
        message = {404: "The requested resource was not found.", 405: "This method is not allowed here."}.get(
            error.status_code, "The request could not be completed."
        )
        return _error_response(error.status_code, code, message)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, error: Exception) -> JSONResponse:
        logger.error("Unhandled error (%s)", type(error).__name__)
        return _error_response(500, "internal_error", "An unexpected error occurred. Try again.")

    @app.get("/api/health", response_model=HealthResponse, tags=["service"])
    def get_health() -> dict[str, Any]:
        return service.health()

    @app.get("/api/tasks", response_model=TaskListResponse, tags=["tasks"])
    def get_tasks() -> dict[str, Any]:
        return service.list_tasks()

    @app.get("/api/tasks/{task_id}/schema", response_model=SchemaResponse, responses=ERROR_RESPONSES, tags=["tasks"])
    def get_task_schema(task_id: str = TaskId) -> dict[str, Any]:
        return service.get_schema(task_id)

    @app.get(
        "/api/tasks/{task_id}/metadata", response_model=MetadataResponse, responses=ERROR_RESPONSES, tags=["tasks"]
    )
    def get_task_metadata(task_id: str = TaskId) -> dict[str, Any]:
        return service.get_metadata(task_id)

    @app.post("/api/predict", response_model=PredictResponse, responses=ERROR_RESPONSES, tags=["inference"])
    def post_predict(request: PredictRequest) -> dict[str, Any]:
        try:
            return service.predict(request.task_id, request.features)
        except PlaygroundError:
            raise
        except Exception as error:  # noqa: BLE001 - never surface or log submitted values
            logger.error("Prediction failed for task %s (%s)", request.task_id[:64], type(error).__name__)
            raise PlaygroundError("The model could not produce a result. Try again.") from None

    if (web_root / "index.html").is_file():
        app.router.routes.append(_WebMount("/", app=StaticFiles(directory=web_root, html=True), name="web"))
    else:

        @app.get("/", include_in_schema=False)
        def web_not_built() -> HTMLResponse:
            return HTMLResponse(_NOT_BUILT_PAGE)

    return app


app = create_app()
