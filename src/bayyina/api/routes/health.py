"""Liveness, readiness and metrics."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query, Response

from bayyina.api.deps import ServicesDep
from bayyina.api.schemas import HealthOut
from bayyina.observability.metrics import render_metrics

router = APIRouter(tags=["health"])


@router.get("/health/live", response_model=HealthOut)
def live() -> HealthOut:
    return HealthOut(status="ok")


@router.get("/health/ready", response_model=HealthOut)
def ready(
    services: ServicesDep,
    deep: Annotated[bool, Query(description="also probe the vector store")] = False,
) -> HealthOut:
    checks: dict[str, Any] = {}
    healthy = True

    database_ok = services.database.ping()
    checks["database"] = "ok" if database_ok else "unavailable"
    healthy = healthy and database_ok

    storage_ok = services.storage.root.exists() and services.storage.root.is_dir()
    checks["storage"] = "ok" if storage_ok else "unavailable"
    healthy = healthy and storage_ok

    vector_store = getattr(services, "vector_store", None)
    if deep and vector_store is not None:
        vector_ok = vector_store.ping()
        checks["vector_store"] = "ok" if vector_ok else "unavailable"
        healthy = healthy and vector_ok

    return HealthOut(status="ok" if healthy else "degraded", checks=checks)


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)
