"""Request context, access logging and metrics."""

from __future__ import annotations

import time

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from bayyina.observability import metrics
from bayyina.observability.logging import get_logger
from bayyina.observability.request_context import bind_request_context, new_request_id

logger = get_logger("bayyina.request")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("X-Request-ID") or new_request_id()
        bind_request_context(request_id)
        started = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - started
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        metrics.HTTP_REQUESTS.labels(
            method=request.method, route=route_path, status=str(response.status_code)
        ).inc()
        metrics.HTTP_LATENCY.labels(method=request.method, route=route_path).observe(duration)
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(duration * 1000, 2),
        )
        response.headers["X-Request-ID"] = request_id
        return response
