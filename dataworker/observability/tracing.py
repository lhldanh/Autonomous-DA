"""Thin OpenTelemetry wrapper: no-op by default, zero behavior change when off.

Spans carry ids, node/tool names, token counts, durations and status only. Never pass prompt,
result, SQL or argument content as an attribute. Exporters are wired by the caller through
``init_tracing(exporter=...)``; with only ``OTEL_ENABLED=1`` spans are recorded but not exported.
"""

from __future__ import annotations

import base64
import hashlib
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
    Tracer,
)

_TRUE = {"1", "true", "yes", "on"}
_provider: TracerProvider | None = None
_tracer: Tracer | None = None


def trace_id_for_run(run_id: str) -> str:
    """The 32-hex trace id of a run: sha256 of the run id, first 16 bytes. Deterministic, so a
    run's trace can be found from its id alone (the run page links to it)."""
    return hashlib.sha256(run_id.encode()).digest()[:16].hex()


def _root_context(run_id: str) -> otel_context.Context:
    """A context whose parent span carries the run's trace id (used when nothing is active)."""
    parent = SpanContext(
        trace_id=int(trace_id_for_run(run_id), 16),
        span_id=int.from_bytes(hashlib.sha256(b"root:" + run_id.encode()).digest()[:8], "big") or 1,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return otel_trace.set_span_in_context(NonRecordingSpan(parent))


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


def langfuse_otlp_config(env: Mapping[str, str] | None = None) -> tuple[str, dict[str, str]] | None:
    """``(traces url, headers)`` for Langfuse's OTLP endpoint, or None unless both keys are set.

    ``LANGFUSE_OTEL_BASE_URL`` (how the exporter reaches Langfuse, e.g. a Compose service name)
    wins over ``LANGFUSE_BASE_URL`` (what a browser opens).
    """
    e = os.environ if env is None else env
    pub, sec = e.get("LANGFUSE_PUBLIC_KEY", ""), e.get("LANGFUSE_SECRET_KEY", "")
    base = (e.get("LANGFUSE_OTEL_BASE_URL") or e.get("LANGFUSE_BASE_URL") or "").rstrip("/")
    if not (pub and sec and base):
        return None
    token = base64.b64encode(f"{pub}:{sec}".encode()).decode()
    return f"{base}/api/public/otel/v1/traces", {"Authorization": f"Basic {token}"}


def init_tracing_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Start tracing from the environment: ``OTEL_ENABLED`` plus the Langfuse keys export OTLP to
    Langfuse; ``OTEL_ENABLED`` alone records spans without exporting. Needs the ``otel`` extra
    for the exporter. Returns whether tracing is on."""
    e = os.environ if env is None else env
    if e.get("OTEL_ENABLED", "").lower() not in _TRUE:
        return False
    cfg = langfuse_otlp_config(e)
    if cfg is None:
        return init_tracing(force=True)
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    global _provider, _tracer
    url, headers = cfg
    shutdown_tracing()
    _provider = TracerProvider()
    _provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=url, headers=headers, timeout=10))
    )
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
    # a span of a run with no active parent (a new thread, the first span) joins the run's trace
    run_id = attrs.get("run_id")
    ctx = None
    if (
        isinstance(run_id, str)
        and run_id
        and not otel_trace.get_current_span().get_span_context().is_valid
    ):
        ctx = _root_context(run_id)
    with tracer.start_as_current_span(
        name, context=ctx, record_exception=False, set_status_on_exception=False
    ) as s:
        handle = Span(s)
        handle.set(**attrs)
        try:
            yield handle
        except BaseException as exc:
            handle.status(False, type(exc).__name__)
            raise
