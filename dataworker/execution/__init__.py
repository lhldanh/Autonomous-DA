"""Safe SQL execution: validated, time-limited, row-capped, persisted as artifacts."""

from dataworker.execution.artifacts import (
    ArtifactRef,
    ArtifactStore,
    LocalArtifactStore,
    Provenance,
)
from dataworker.execution.cache import CacheStats, SqlResultCache, connector_fingerprint
from dataworker.execution.cost import CostGate, PlanStatsCostGate
from dataworker.execution.errors import (
    ExecutionError,
    ExecutionErrorCode,
    ExecutionErrorInfo,
)
from dataworker.execution.executor import (
    EXECUTOR_VERSION,
    ColumnSummary,
    ExecutionLimits,
    ExecutionResult,
    ResultSummary,
    SafeExecutor,
)

__all__ = [
    "EXECUTOR_VERSION",
    "ArtifactRef",
    "ArtifactStore",
    "CacheStats",
    "ColumnSummary",
    "CostGate",
    "ExecutionError",
    "ExecutionErrorCode",
    "ExecutionErrorInfo",
    "ExecutionLimits",
    "ExecutionResult",
    "LocalArtifactStore",
    "PlanStatsCostGate",
    "Provenance",
    "ResultSummary",
    "SafeExecutor",
    "SqlResultCache",
    "connector_fingerprint",
]
