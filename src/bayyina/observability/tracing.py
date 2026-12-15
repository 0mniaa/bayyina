"""OpenTelemetry tracing.

Off unless configured: a tracing backend that is not there should not change behaviour. When
enabled, spans wrap retrieval and the workflow stages, so the stage rows the inspector shows
and the traces in the collector describe the same execution.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from bayyina.observability.logging import get_logger

logger = get_logger(__name__)

_tracer: Any | None = None
_enabled = False


def configure_tracing(
    *, enabled: bool, service_name: str = "bayyina", console_exporter: bool = False
) -> bool:
    """Set up the tracer. Returns True when tracing is active."""
    global _tracer, _enabled
    if not enabled:
        _enabled = False
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("tracing_unavailable", error=str(exc))
        _enabled = False
        return False

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if console_exporter:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)
    _enabled = True
    logger.info("tracing_enabled", service=service_name, console_exporter=console_exporter)
    return True


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[None]:
    """No-op when tracing is off; a real span when it is on."""
    if not _enabled or _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name) as current:
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(
                    key, value if isinstance(value, (str, int, float, bool)) else str(value)
                )
        yield
