"""SafeExecutor: validate -> (cost gate) -> run with timeout -> cap -> summarize -> persist.

Security model: the executor is the only path the agent has to data. It never returns
unbounded rows; the agent gets a summary, a small head and an ``artifact_id``. It adds no
write capability: results are written by this trusted code with polars, never by the engine.
It does not replace the lower layers (read-only DB role, connector mounts); see
``docs/sql-safety.md``.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import time
import uuid
from decimal import Decimal
from typing import Any

import polars as pl
from pydantic import BaseModel, Field

from dataworker.connectors.base import Connector, ConnectorError, QueryResult
from dataworker.connectors.typing import coerce_rows, column_kind, decimal_spec
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution.artifacts import ArtifactStore, Provenance
from dataworker.execution.cache import SqlResultCache
from dataworker.execution.cancel import Cancelled, CancelReason, current_token
from dataworker.execution.cost import CostGate
from dataworker.execution.errors import (
    ExecutionError,
    ExecutionErrorCode,
    ExecutionErrorInfo,
    from_connector_error,
)
from dataworker.sql import SchemaCatalog, validate_sql

EXECUTOR_VERSION = "1"
EVENT_SQL_CACHE_HIT = "sql_cache_hit"


class ExecutionLimits(BaseModel):
    row_cap: int = Field(
        default=10_000, ge=1
    )  # rows kept in the artifact (also clipped by connector)
    head_rows: int = Field(default=20, ge=0)  # rows returned inline to the LLM
    head_cell_chars: int = Field(default=200, ge=10)
    preview_limit: int = Field(default=100, ge=1)  # LIMIT injected in preview mode
    timeout_s: float = Field(default=60.0, gt=0)  # default and ceiling for per-call timeouts


class ColumnSummary(BaseModel):
    name: str
    data_type: str
    null_count: int
    distinct_count: int
    min: Any | None = None
    max: Any | None = None


class ResultSummary(BaseModel):
    """Stats over the retained (capped) rows. If ``truncated``, the real total is larger."""

    row_count: int
    truncated: bool
    row_cap: int
    columns: list[ColumnSummary]


class ExecutionResult(BaseModel):
    summary: ResultSummary
    columns: list[str]
    head: list[list[Any]]  # first K rows, JSON-safe, cells clipped
    artifact_id: str
    provenance: Provenance


_POLARS_TYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    "tinyint": pl.Int64,
    "smallint": pl.Int64,
    "int": pl.Int64,
    "integer": pl.Int64,
    "bigint": pl.Int64,
    "long": pl.Int64,
    "float": pl.Float64,
    "double": pl.Float64,
    "boolean": pl.Boolean,
}


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def to_frame(result: QueryResult) -> pl.DataFrame:
    """Typed frame from a JSON-safe result; the one place cells become typed values.

    Cells are coerced by the column's declared ``data_type`` (``dataworker.connectors.typing``):
    ``decimal(p<=15, s)`` -> Float64, ``decimal(15<p<=38, s)`` -> exact ``Decimal(p, s)``
    (Parquet decimal128), integer types given as strings -> Int64. Strings (even digit-only ones
    like a zip code), dates and timestamps stay as they are; nested types are stored as JSON text.
    Duplicate column names get ``_2``, ``_3`` suffixes.
    """
    names = _unique_names([c.name for c in result.columns])
    coerced = coerce_rows(result.columns, result.rows)
    series = []
    for i, (name, col) in enumerate(zip(names, result.columns, strict=True)):
        values = [row[i] for row in coerced]
        dtype = _frame_dtype(col.data_type)
        if dtype is None:
            values = [
                json.dumps(v, default=str) if isinstance(v, (list, dict)) else v for v in values
            ]
            dtype = pl.String
        try:
            series.append(pl.Series(name, values, dtype=dtype, strict=False))
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            series.append(
                pl.Series(name, [None if v is None else str(v) for v in values], dtype=pl.String)
            )
    return pl.DataFrame(series)


def _frame_dtype(data_type: str) -> pl.DataType | type[pl.DataType] | None:
    kind = column_kind(data_type)
    if kind == "float":
        return pl.Float64
    if kind == "decimal":
        spec = decimal_spec(data_type)
        assert spec is not None
        return pl.Decimal(spec[0], spec[1])
    return _POLARS_TYPES.get(data_type.lower().split("(")[0])


def _head_cell(value: Any) -> Any:
    """JSON-safe head cell: exact decimals travel as their string form."""
    return str(value) if isinstance(value, Decimal) else value


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    return str(value)


def _summarize(frame: pl.DataFrame, result: QueryResult, cap: int) -> ResultSummary:
    cols = []
    for series, info in zip((frame[c] for c in frame.columns), result.columns, strict=True):
        comparable = series.dtype.is_numeric() or series.dtype in (pl.String, pl.Boolean)
        cols.append(
            ColumnSummary(
                name=series.name,
                data_type=info.data_type,
                null_count=series.null_count(),
                distinct_count=series.n_unique(),
                min=_json_scalar(series.min()) if comparable and series.len() else None,
                max=_json_scalar(series.max()) if comparable and series.len() else None,
            )
        )
    return ResultSummary(
        row_count=frame.height, truncated=result.truncated, row_cap=cap, columns=cols
    )


def _clip(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + "...[truncated]"
    return value


class SafeExecutor:
    """Run agent SQL safely. One instance per connector; thread-safe apart from the connector."""

    def __init__(
        self,
        connector: Connector,
        catalog: SchemaCatalog,
        artifact_store: ArtifactStore,
        limits: ExecutionLimits | None = None,
        *,
        cost_gate: CostGate | None = None,
        result_cache: SqlResultCache | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self.connector = connector
        self.catalog = catalog
        self.store = artifact_store
        self.limits = limits or ExecutionLimits()
        self.cost_gate = cost_gate
        # Optional run-scoped cache of results (`docs/pipeline.md`): identical normalized SQL on
        # the same connector runs, and is stored as an artifact, once.
        self.result_cache = result_cache
        # Optional: one `tool_result` event (`kind: sql_cache_hit`) per answer taken from the
        # cache, `coalesced: true` when it came from waiting for a concurrent identical query.
        self.event_sink = event_sink

    def cancel(self, query_id: str) -> bool:
        """Cancel a running query started with this ``query_id`` (from another thread)."""
        return self.connector.cancel_query(query_id)

    def execute(
        self,
        sql: str,
        *,
        preview: bool = False,
        timeout_s: float | None = None,
        query_id: str | None = None,
    ) -> ExecutionResult:
        """Execute ``sql``; raises :class:`ExecutionError` (typed, repair-oriented) on failure.

        ``preview=True`` enforces ``LIMIT limits.preview_limit`` on the outermost query. Pass your
        own ``query_id`` to be able to :meth:`cancel` it. ``timeout_s`` can only lower the limit.
        """
        caps = self.connector.capabilities
        cap = min(self.limits.row_cap, caps.max_rows)
        timeout = min(timeout_s or self.limits.timeout_s, self.limits.timeout_s)
        query_id = query_id or uuid.uuid4().hex
        enforce = min(self.limits.preview_limit, cap) if preview else None

        validation = validate_sql(sql, self.catalog, enforce_limit=enforce)
        if not validation.ok or validation.normalized_sql is None:
            raise ExecutionError(
                ExecutionErrorInfo(
                    code=ExecutionErrorCode.VALIDATION_FAILED,
                    message="Query rejected before execution. Fix: " + validation.error_text(),
                    repairable=True,
                    issues=validation.errors,
                )
            )
        normalized = validation.normalized_sql

        if self.result_cache is None:
            return self._run(sql, normalized, validation, cap, timeout, query_id, enforce)
        key = self._cache_key(self.result_cache, normalized, cap)
        cache = self.result_cache
        return cache.get_or_compute(
            key,
            lambda: self._run(sql, normalized, validation, cap, timeout, query_id, enforce),
            token=current_token(),
            on_hit=lambda res, coalesced: self._emit_hit(cache, res, coalesced),
        )

    def _emit_hit(self, cache: SqlResultCache, result: ExecutionResult, coalesced: bool) -> None:
        if self.event_sink is None:
            return
        with contextlib.suppress(Exception):  # an event is a record, never a failure
            self.event_sink.emit(
                cache.run_id,
                EventType.TOOL_RESULT,
                node="execute_sql",
                payload={
                    "kind": EVENT_SQL_CACHE_HIT,
                    "coalesced": coalesced,
                    "artifact_id": result.artifact_id,
                    "normalized_sql": result.provenance.normalized_sql[:300],
                },
            )

    def _cache_key(self, cache: SqlResultCache, normalized: str, cap: int) -> tuple[Any, ...]:
        # The fingerprint covers the source data, so a changed file is a different key.
        return cache.key(
            cache.fingerprint_of(self.connector),
            normalized,
            cap,
            self.limits.head_rows,
            self.limits.head_cell_chars,
        )

    def is_cached(self, sql: str) -> bool:
        """Would :meth:`execute` (not a preview) answer ``sql`` from the result cache right now?"""
        if self.result_cache is None:
            return False
        validation = validate_sql(sql, self.catalog)
        if not validation.ok or validation.normalized_sql is None:
            return False
        cap = min(self.limits.row_cap, self.connector.capabilities.max_rows)
        key = self._cache_key(self.result_cache, validation.normalized_sql, cap)
        return self.result_cache.peek(key) is not None

    def _run(
        self,
        sql: str,
        normalized: str,
        validation: Any,
        cap: int,
        timeout: float,
        query_id: str,
        enforce: int | None,
    ) -> ExecutionResult:
        caps = self.connector.capabilities
        if self.cost_gate is not None and caps.supports_dry_run:
            self._cost_check(normalized)

        started_at = dt.datetime.now(dt.UTC)
        t0 = time.monotonic()
        token = current_token()
        try:
            # An investigator's cancel token (user cancel, timeout, budget, replan) cancels the
            # query at the connector (Spark: its job group) instead of leaving it to finish.
            with (
                token.track("sql", query_id, lambda: self.connector.cancel_query(query_id))
                if token is not None
                else contextlib.nullcontext()
            ):
                result = self.connector.execute_query(
                    normalized, max_rows=cap, timeout_s=timeout, query_id=query_id
                )
        except Cancelled:
            raise
        except ConnectorError as exc:
            if token is not None and token.cancelled:
                raise Cancelled(token.reason or CancelReason.USER, "query cancelled") from exc
            raise from_connector_error(exc) from exc
        except BaseException as exc:
            # Do not leave an orphan query running if we are interrupted or the connector broke.
            with contextlib.suppress(Exception):  # best effort
                self.connector.cancel_query(query_id)
            if isinstance(exc, Exception):
                raise ExecutionError(
                    ExecutionErrorInfo(
                        code=ExecutionErrorCode.INTERNAL,
                        message="Unexpected error while executing the query.",
                    )
                ) from exc
            raise
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        frame = to_frame(result)
        summary = _summarize(frame, result, cap)
        provenance = Provenance(
            normalized_sql=normalized,
            original_sql_sha256=hashlib.sha256(sql.encode()).hexdigest(),
            connector_kind=caps.kind,
            dialect=caps.dialect,
            tables=validation.tables,
            columns=validation.columns,
            started_at=started_at.isoformat(),
            elapsed_ms=elapsed_ms,
            row_count=result.row_count,
            row_cap=cap,
            truncated=result.truncated,
            limit_enforced=enforce,
            executor_version=EXECUTOR_VERSION,
            query_id=result.query_id or query_id,
        )
        try:
            ref = self.store.put(frame, provenance)
        except Exception as exc:
            raise ExecutionError(
                ExecutionErrorInfo(
                    code=ExecutionErrorCode.ARTIFACT_WRITE_FAILED,
                    message="The query ran but its result could not be saved; retry.",
                    retryable=True,
                )
            ) from exc
        head = [
            [_clip(_head_cell(v), self.limits.head_cell_chars) for v in row]
            for row in coerce_rows(result.columns, result.rows[: self.limits.head_rows])
        ]
        return ExecutionResult(
            summary=summary,
            columns=frame.columns,
            head=head,
            artifact_id=ref.artifact_id,
            provenance=provenance.model_copy(
                update={"artifact_id": ref.artifact_id, "parquet_sha256": ref.parquet_sha256}
            ),
        )

    def _cost_check(self, normalized: str) -> None:
        assert self.cost_gate is not None
        try:
            plan = self.connector.explain_query(normalized)
        except ConnectorError as exc:
            raise from_connector_error(exc) from exc
        reason = self.cost_gate.check(normalized, plan)
        if reason:
            raise ExecutionError(
                ExecutionErrorInfo(
                    code=ExecutionErrorCode.COST_LIMIT_EXCEEDED,
                    message=f"Query is too expensive: {reason}. Add filters, select fewer "
                    "columns, or aggregate first.",
                    repairable=True,
                )
            )
