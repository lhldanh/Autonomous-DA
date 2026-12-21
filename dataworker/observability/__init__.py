"""Optional OpenTelemetry tracing. Off unless ``OTEL_ENABLED`` is set; see ``tracing``."""

from dataworker.observability.tracing import (
    Span,
    init_tracing,
    init_tracing_from_env,
    langfuse_otlp_config,
    shutdown_tracing,
    span,
    trace_id_for_run,
    tracing_enabled,
)

__all__ = [
    "Span",
    "init_tracing",
    "init_tracing_from_env",
    "langfuse_otlp_config",
    "shutdown_tracing",
    "span",
    "trace_id_for_run",
    "tracing_enabled",
]
