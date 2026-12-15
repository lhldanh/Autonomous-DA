"""Typed executor errors: what went wrong, whether to retry, and how to repair the SQL."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from dataworker.connectors.base import ConnectorError, ErrorKind
from dataworker.sql.validator import ValidationIssue


class ExecutionErrorCode(StrEnum):
    VALIDATION_FAILED = "validation_failed"
    INVALID_QUERY = "invalid_query"  # the database rejected it (analysis/runtime error)
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    COST_LIMIT_EXCEEDED = "cost_limit_exceeded"
    SOURCE_UNAVAILABLE = "source_unavailable"
    ARTIFACT_WRITE_FAILED = "artifact_write_failed"
    INTERNAL = "internal"


class ExecutionErrorInfo(BaseModel):
    """Serializable error for the agent. Never contains credentials or stack traces."""

    code: ExecutionErrorCode
    message: str
    # The same request may succeed unchanged (transient failure).
    retryable: bool = False
    # A different (repaired) query may succeed; ``message`` says how.
    repairable: bool = False
    issues: list[ValidationIssue] = Field(default_factory=list)


class ExecutionError(Exception):
    def __init__(self, info: ExecutionErrorInfo) -> None:
        super().__init__(info.message)
        self.info = info

    @property
    def code(self) -> ExecutionErrorCode:
        return self.info.code


_MAP: dict[ErrorKind, tuple[ExecutionErrorCode, bool, bool, str]] = {
    ErrorKind.INVALID_QUERY: (
        ExecutionErrorCode.INVALID_QUERY,
        False,
        True,
        "Fix the SQL using the error above and try again.",
    ),
    ErrorKind.READ_ONLY_VIOLATION: (
        ExecutionErrorCode.VALIDATION_FAILED,
        False,
        True,
        "Only a single read-only SELECT is allowed.",
    ),
    ErrorKind.NOT_FOUND: (
        ExecutionErrorCode.NOT_FOUND,
        False,
        True,
        "List the available tables and use one of those.",
    ),
    ErrorKind.TIMEOUT: (
        ExecutionErrorCode.TIMEOUT,
        False,
        True,
        "Make the query cheaper: filter earlier, select fewer columns, aggregate before joining.",
    ),
    ErrorKind.CANCELLED: (ExecutionErrorCode.CANCELLED, False, False, "The query was cancelled."),
    ErrorKind.SOURCE_UNAVAILABLE: (
        ExecutionErrorCode.SOURCE_UNAVAILABLE,
        True,
        False,
        "The data source is unavailable; retry later.",
    ),
    ErrorKind.UNSUPPORTED: (
        ExecutionErrorCode.INVALID_QUERY,
        False,
        True,
        "This feature is not supported; rewrite the query without it.",
    ),
}


def from_connector_error(exc: ConnectorError) -> ExecutionError:
    code, retryable, repairable, advice = _MAP.get(
        exc.kind, (ExecutionErrorCode.INTERNAL, exc.info.retryable, False, "")
    )
    return ExecutionError(
        ExecutionErrorInfo(
            code=code,
            message=f"{exc.info.message}. {advice}".strip(),
            retryable=retryable or exc.info.retryable,
            repairable=repairable,
        )
    )
