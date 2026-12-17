"""Optional OpenTelemetry tracing. Off unless ``OTEL_ENABLED`` is set; see ``tracing``."""

from dataworker.observability.tracing import (
    Span,
    init_tracing,
    shutdown_tracing,
    span,
    tracing_enabled,
)

__all__ = ["Span", "init_tracing", "shutdown_tracing", "span", "tracing_enabled"]
