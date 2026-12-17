"""Connector protocol, capability descriptor and typed results (ADA-29).

Connectors return bounded, typed data: never unbounded rows. Credentials stay inside the
connector and never appear in results, errors or logs.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ErrorKind(StrEnum):
    INVALID_QUERY = "invalid_query"  # parse/analysis error: repairable by the SQL generator
    READ_ONLY_VIOLATION = "read_only_violation"  # rejected by the SELECT-only allowlist
    TIMEOUT = "timeout"  # exceeded the time limit; the query was cancelled
    CANCELLED = "cancelled"  # cancelled by cancel_query
    NOT_FOUND = "not_found"  # unknown table
    SOURCE_UNAVAILABLE = "source_unavailable"  # missing file/mount, JDBC connection failure
    UNSUPPORTED = "unsupported"
    INTERNAL = "internal"


class ErrorInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ErrorKind
    message: str
    retryable: bool = False


class ConnectorError(Exception):
    """The single error type connectors raise. ``info`` is safe to show to the agent."""

    def __init__(self, kind: ErrorKind, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.info = ErrorInfo(kind=kind, message=message, retryable=retryable)

    @property
    def kind(self) -> ErrorKind:
        return self.info.kind


class ConnectorCapabilities(BaseModel):
    """What a connector can do; the policy gateway and agent plan around these, not the kind."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["files", "jdbc", "other"]
    dialect: str = "spark"
    # EXPLAIN-based estimate available via explain_query. Always approximate: Spark has no
    # true dry run.
    supports_dry_run: bool = False
    # A running query can be cancelled (cancel_query) and a timeout actually stops it.
    supports_cancellation: bool = False
    # Hard cap on rows returned inline by any call, whatever the caller asks for.
    max_rows: int = Field(default=10_000, ge=1)
    # TableInfo carries partition columns, file count and size without scanning data.
    supports_partition_stats: bool = False
    # The connector can only read. Must be True for every connector in the MVP.
    read_only: bool = True


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool = True


class TableInfo(BaseModel):
    name: str
    columns: list[ColumnInfo]
    partition_columns: list[str] = Field(default_factory=list)
    file_count: int | None = None
    size_bytes: int | None = None


class PartitionStat(BaseModel):
    """One hive partition directory: its key=value pairs (as strings) and what it holds."""

    values: dict[str, str]
    files: int
    size_bytes: int


class ColumnProfile(BaseModel):
    name: str
    data_type: str
    null_count: int
    approx_distinct: int | None = None
    min: Any | None = None
    max: Any | None = None


class TableProfile(BaseModel):
    table: str
    row_count: int
    columns: list[ColumnProfile]


class ColumnScale(BaseModel):
    """Per-column facts read from file metadata (Parquet footers), never from the data."""

    name: str
    data_type: str
    min: Any | None = None  # JSON-safe; None when the writer stored no statistics
    max: Any | None = None
    null_count: int | None = None
    has_stats: bool = False  # True only when every row group carried min/max for this column


class TableScale(BaseModel):
    """How big a table is, from metadata only (ADA-164)."""

    table: str
    row_count: int | None = None  # None when the format has no row count in metadata (CSV)
    file_count: int
    size_bytes: int
    row_group_count: int = 0
    columns: list[ColumnScale] = Field(default_factory=list)
    partition_columns: list[str] = Field(default_factory=list)
    exact: bool = True  # False when only some files were read and the counts are extrapolated


class QueryResult(BaseModel):
    """Bounded inline preview of a read-only query result."""

    columns: list[ColumnInfo]
    rows: list[list[Any]]  # JSON-safe values, at most the effective row cap
    row_count: int  # len(rows)
    truncated: bool  # more rows existed than were returned
    elapsed_ms: int
    query_id: str


class ExplainResult(BaseModel):
    plan: str
    approximate: bool = True


@runtime_checkable
class PartitionStatsProvider(Protocol):
    """Optional connector extension: per-partition sizes without reading data (file sources)."""

    def partition_stats(self, name: str) -> list[PartitionStat]: ...


@runtime_checkable
class ScaleStatsProvider(Protocol):
    """Optional connector extension: row counts, sizes and min/max from file metadata."""

    def table_scale(self, name: str) -> TableScale: ...


@runtime_checkable
class DataFingerprintProvider(Protocol):
    """Optional connector extension: a cheap id of the data being read. It changes whenever the
    underlying files change, so cached results keyed on it cannot outlive their data (ADA-172)."""

    def data_fingerprint(self) -> str: ...


@runtime_checkable
class Connector(Protocol):
    """Blocking interface; async callers wrap calls with ``asyncio.to_thread``."""

    @property
    def capabilities(self) -> ConnectorCapabilities: ...

    def list_tables(self) -> list[str]: ...

    def describe_table(self, name: str) -> TableInfo: ...

    def sample_data(self, name: str, limit: int = 20) -> QueryResult: ...

    def profile_data(self, name: str) -> TableProfile: ...

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult: ...

    def explain_query(self, sql: str) -> ExplainResult: ...

    def cancel_query(self, query_id: str) -> bool: ...

    def close(self) -> None: ...
