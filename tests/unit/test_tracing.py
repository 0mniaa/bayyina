from __future__ import annotations

from bayyina.observability import tracing


def test_tracing_is_off_by_default_and_spans_are_noops() -> None:
    assert tracing.configure_tracing(enabled=False) is False
    with tracing.span("retrieval", query="q"):
        pass  # must not raise


def test_tracing_can_be_enabled_and_spans_still_run() -> None:
    assert tracing.configure_tracing(enabled=True, service_name="bayyina-test") is True
    with tracing.span("retrieval", query="q", candidates=3):
        pass
    tracing.configure_tracing(enabled=False)
