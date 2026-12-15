"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from bayyina import __version__
from bayyina.api.middleware import RequestContextMiddleware
from bayyina.api.routes import documents, health, search, workflows
from bayyina.common.errors import BayyinaError
from bayyina.config.settings import Settings, get_settings
from bayyina.observability.logging import configure_logging, get_logger
from bayyina.services import Services

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    services_factory: Callable[[Settings], Services] = Services,
) -> FastAPI:
    resolved = settings or get_settings()
    configure_logging(resolved.log_level, json_logs=resolved.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services = services_factory(resolved)
        app.state.services = services
        logger.info(
            "application_started",
            environment=resolved.environment,
            database=str(resolved.database_path),
            collection=resolved.vectorstore.collection,
        )
        try:
            yield
        finally:
            services.close()
            app.state.services = None

    app = FastAPI(
        title="Bayyina",
        version=__version__,
        description="Arabic and English document intelligence with hybrid retrieval.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    if resolved.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved.api.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(BayyinaError)
    async def handle_application_error(_request: Request, exc: BayyinaError) -> JSONResponse:
        logger.warning("application_error", code=exc.code, error=exc.message)
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "request validation failed",
                    "details": {"errors": _jsonable(exc.errors())},
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "an unexpected error occurred",
                }
            },
        )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(workflows.router)
    return app


def _jsonable(value: Any) -> Any:
    """Make validation error details JSON serialisable (context may hold exceptions)."""
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
