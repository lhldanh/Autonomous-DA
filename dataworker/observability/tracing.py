"""Thin OpenTelemetry wrapper: no-op by default, zero behavior change when off.

Spans carry ids, node/tool names, token counts, durations and status only. Never pass prompt,
result, SQL or argument content as an attribute. Exporters are wired by the caller through
``init_tracing(exporter=...)``; with only ``OTEL_ENABLED=1`` spans are recorded but not exported.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode, Tracer

_TRUE = {"1", "true", "yes", "on"}
_provider: TracerProvider | None = None
_tracer: Tracer | None = None


class Span:
    """Handle yielded by ``span``; every method is a no-op when tracing is off."""

    __slots__ = ("_span",)

    def __init__(self, inner: Any = None) -> None:
        self._span = inner

    def set(self, **attrs: str | int | float | bool | None) -> None:
        if self._span is None:
            return
        for key, value in attrs.items():
            if value is not None:
                self._span.set_attribute(key, value)

    def status(self, ok: bool, description: str | None = None) -> None:
        if self._span is None:
            return
        self._span.set_attribute("status", "ok" if ok else "error")
        if not ok:
            self._span.set_status(Status(StatusCode.ERROR, description))


_NOOP = Span()


def tracing_enabled() -> bool:
    return _tracer is not None


def init_tracing(exporter: SpanExporter | None = None, *, force: bool = False) -> bool:
    """Turn tracing on if ``OTEL_ENABLED`` is truthy (or ``force``/an exporter is given).

    Uses a private provider, not the global one. Returns whether tracing is now on.
    """
    global _provider, _tracer
    wanted = force or exporter is not None or os.environ.get("OTEL_ENABLED", "").lower() in _TRUE
    if not wanted:
        return False
    shutdown_tracing()
    _provider = TracerProvider()
    if exporter is not None:
        _provider.add_span_processor(SimpleSpanProcessor(exporter))
    _tracer = _provider.get_tracer("dataworker")
    return True


def shutdown_tracing() -> None:
    global _provider, _tracer
    if _provider is not None:
        _provider.shutdown()
    _provider = None
    _tracer = None


@contextmanager
def span(name: str, **attrs: str | int | float | bool | None) -> Iterator[Span]:
    """Span around a block. Exceptions mark it errored (type name only) and propagate."""
    tracer = _tracer
    if tracer is None:
        yield _NOOP
        return
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as s:
        handle = Span(s)
        handle.set(**attrs)
        try:
            yield handle
        except BaseException as exc:
            handle.status(False, type(exc).__name__)
            raise
