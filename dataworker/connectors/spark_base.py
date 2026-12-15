"""Shared Spark execution: job groups, timeout, cancellation, bounded results (ADA-362).

Spark has no statement timeout. Every query runs in its own job group; a timer thread calls
``cancelJobGroup`` when the limit passes and the caller gets a typed ``TIMEOUT`` error.
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import decimal
import re
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dataworker.connectors.base import (
    ColumnInfo,
    ColumnProfile,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
    TableInfo,
    TableProfile,
)
from dataworker.connectors.spark_session import DEFAULT_POOL, get_spark_session
from dataworker.connectors.sql_guard import validate_select_only

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession  # pyright: ignore[reportMissingImports]

_SECRET = re.compile(r"(?i)(password|pwd|secret|token)\s*[=:]\s*[^\s&;,)]+")
_COMPLEX_TYPES = ("array", "map", "struct")


def _redact(message: str) -> str:
    return _SECRET.sub(r"\1=***", message)


def quote_ident(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def to_json_value(value: Any) -> Any:
    """Convert Spark/Python values to JSON-safe ones (exact decimals become strings)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(bytes(value)).decode()
    if isinstance(value, dict):
        return {str(k): to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):  # includes pyspark Row (a tuple)
        as_dict = getattr(value, "asDict", None)
        if as_dict is not None:
            return {k: to_json_value(v) for k, v in as_dict().items()}
        return [to_json_value(v) for v in value]
    return str(value)


@dataclass
class _Running:
    group_id: str
    timed_out: bool = False
    cancelled: bool = False
    finished: bool = False
    timer: threading.Timer | None = field(default=None, repr=False)


class SparkConnectorBase:
    """Base for connectors that expose registered Spark views and run Spark SQL on them."""

    _capabilities: ConnectorCapabilities

    def __init__(self, *, pool: str = DEFAULT_POOL, spark: SparkSession | None = None) -> None:
        self._spark = spark
        self._pool = pool
        self._tables: set[str] = set()
        self._running: dict[str, _Running] = {}
        self._lock = threading.Lock()

    # -- plumbing -----------------------------------------------------------------------
    @property
    def spark(self) -> SparkSession:
        if self._spark is None:
            self._spark = get_spark_session()
        return self._spark

    @property
    def capabilities(self) -> ConnectorCapabilities:
        return self._capabilities

    def _register(self, name: str, df: DataFrame) -> None:
        df.createOrReplaceTempView(name)
        self._tables.add(name)

    def _ensure_ready(self) -> None:
        """Hook: register views lazily so constructing a connector never starts the JVM."""

    def _check_table(self, name: str) -> None:
        self._ensure_ready()
        if name not in self._tables:
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")

    # -- catalog ------------------------------------------------------------------------
    def list_tables(self) -> list[str]:
        return sorted(self._tables)

    def describe_table(self, name: str) -> TableInfo:
        self._check_table(name)
        try:
            schema = self.spark.table(quote_ident(name)).schema
        except Exception as exc:
            raise self._map_error(exc) from exc
        return TableInfo(name=name, columns=_columns(schema))

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        self._check_table(name)
        limit = max(1, min(limit, self._capabilities.max_rows))
        return self.execute_query(
            f"SELECT * FROM {quote_ident(name)} LIMIT {limit}", max_rows=limit
        )

    def profile_data(self, name: str, *, timeout_s: float = 120.0) -> TableProfile:
        self._check_table(name)
        cols = self.describe_table(name).columns
        exprs = ["count(*) AS _rows"]
        for i, c in enumerate(cols):
            q = quote_ident(c.name)
            exprs.append(f"sum(CASE WHEN {q} IS NULL THEN 1 ELSE 0 END) AS n{i}")
            if not c.data_type.startswith(_COMPLEX_TYPES):
                exprs.append(f"approx_count_distinct({q}) AS d{i}")
                exprs.append(f"min({q}) AS lo{i}")
                exprs.append(f"max({q}) AS hi{i}")
        result = self.execute_query(
            f"SELECT {', '.join(exprs)} FROM {quote_ident(name)}",
            max_rows=1,
            timeout_s=timeout_s,
        )
        row = dict(zip((c.name for c in result.columns), result.rows[0], strict=True))
        profiles = [
            ColumnProfile(
                name=c.name,
                data_type=c.data_type,
                null_count=int(row[f"n{i}"] or 0),
                approx_distinct=row.get(f"d{i}"),
                min=row.get(f"lo{i}"),
                max=row.get(f"hi{i}"),
            )
            for i, c in enumerate(cols)
        ]
        return TableProfile(table=name, row_count=int(row["_rows"]), columns=profiles)

    # -- execution ----------------------------------------------------------------------
    def explain_query(self, sql: str) -> ExplainResult:
        self._ensure_ready()
        normalized = validate_select_only(sql, allowed_tables=self._tables)
        try:
            rows = self.spark.sql(f"EXPLAIN FORMATTED {normalized}").collect()
        except Exception as exc:
            raise self._map_error(exc) from exc
        return ExplainResult(plan=str(rows[0][0]) if rows else "")

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        self._ensure_ready()
        normalized = validate_select_only(sql, allowed_tables=self._tables)
        cap = max(1, min(max_rows, self._capabilities.max_rows))
        query_id = query_id or uuid.uuid4().hex
        state = _Running(group_id=f"dw-{query_id}")
        with self._lock:
            if query_id in self._running:
                raise ConnectorError(ErrorKind.INVALID_QUERY, f"query_id {query_id} is running")
            self._running[query_id] = state

        sc = self.spark.sparkContext
        started = time.monotonic()
        state.timer = threading.Timer(timeout_s, self._expire, args=(state,))
        state.timer.daemon = True
        try:
            # Job group and pool are thread-local properties: set them on this thread.
            sc.setJobGroup(state.group_id, f"dataworker {query_id}", interruptOnCancel=True)
            sc.setLocalProperty("spark.scheduler.pool", self._pool)
            state.timer.start()
            if state.timed_out:  # expired/cancelled before any job existed
                raise ConnectorError(
                    ErrorKind.TIMEOUT, f"query exceeded {timeout_s:g}s and was cancelled"
                )
            if state.cancelled:
                raise ConnectorError(ErrorKind.CANCELLED, "query was cancelled")
            df = self.spark.sql(normalized)
            schema = df.schema
            rows = df.limit(cap + 1).collect()
            truncated = len(rows) > cap
            rows = rows[:cap]
            return QueryResult(
                columns=_columns(schema),
                rows=[[to_json_value(v) for v in r] for r in rows],
                row_count=len(rows),
                truncated=truncated,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                query_id=query_id,
            )
        except ConnectorError:
            raise
        except Exception as exc:
            if state.timed_out:
                raise ConnectorError(
                    ErrorKind.TIMEOUT,
                    f"query exceeded {timeout_s:g}s and was cancelled",
                    retryable=False,
                ) from exc
            if state.cancelled:
                raise ConnectorError(ErrorKind.CANCELLED, "query was cancelled") from exc
            raise self._map_error(exc) from exc
        finally:
            state.finished = True
            if state.timer is not None:
                state.timer.cancel()
            with self._lock:
                self._running.pop(query_id, None)
            sc.setLocalProperty("spark.jobGroup.id", None)  # pyright: ignore[reportArgumentType]
            sc.setLocalProperty("spark.scheduler.pool", None)  # pyright: ignore[reportArgumentType]

    def _expire(self, state: _Running) -> None:
        state.timed_out = True
        self._cancel_until_done(state)

    def _cancel_group(self, group_id: str) -> None:
        with contextlib.suppress(Exception):  # best effort from a timer thread
            self.spark.sparkContext.cancelJobGroup(group_id)

    def _cancel_until_done(self, state: _Running) -> None:
        """Cancel the job group now and keep retrying until the query ends.

        ``cancelJobGroup`` only reaches jobs that already exist. A cancel that arrives between
        registering the query and Spark submitting its job would be lost and the query would
        run to its timeout, so retry briefly (the query also checks ``cancelled`` before
        starting, see ``execute_query``).
        """
        self._cancel_group(state.group_id)

        def retry() -> None:
            deadline = time.monotonic() + 10
            while not state.finished and time.monotonic() < deadline:
                time.sleep(0.1)
                if not state.finished:
                    self._cancel_group(state.group_id)

        threading.Thread(target=retry, daemon=True).start()

    def cancel_query(self, query_id: str) -> bool:
        with self._lock:
            state = self._running.get(query_id)
        if state is None:
            return False
        state.cancelled = True
        self._cancel_until_done(state)
        return True

    def close(self) -> None:
        """Cancel running queries and drop this connector's views. The shared session stays."""
        with self._lock:
            running = list(self._running.values())
        for state in running:
            state.cancelled = True
            self._cancel_until_done(state)
        if self._spark is not None:
            for name in self._tables:
                self._spark.catalog.dropTempView(name)
        self._tables.clear()

    # -- errors -------------------------------------------------------------------------
    def _map_error(self, exc: Exception) -> ConnectorError:
        return map_spark_error(exc)


def _columns(schema: Any) -> list[ColumnInfo]:
    return [
        ColumnInfo(name=f.name, data_type=f.dataType.simpleString(), nullable=f.nullable)
        for f in schema.fields
    ]


def iter_partition_columns(root: Path, files: Iterable[Path]) -> list[str]:
    """Hive partition column names (key=value dirs) from the first data file's path."""
    for f in files:
        keys = [p.split("=", 1)[0] for p in f.relative_to(root).parts[:-1] if "=" in p]
        return keys
    return []


# Spark error conditions (stable across 3.5/4.x) that the SQL generator can repair.
_INVALID_QUERY_CONDITIONS = (
    "PARSE_SYNTAX_ERROR",
    "UNRESOLVED_COLUMN",
    "UNRESOLVED_ROUTINE",
    "UNRESOLVED_USING_COLUMN",
    "AMBIGUOUS_REFERENCE",
    "DATATYPE_MISMATCH",
    "UNSUPPORTED_GENERATOR",
    "MISSING_GROUP_BY",
    "GROUP_BY_AGGREGATE",
    "NOT_A_PARTITION_COLUMN",
    "INVALID_",
    "DIVIDE_BY_ZERO",
    "CAST_INVALID_INPUT",
    "CAST_OVERFLOW",
    "ARITHMETIC_OVERFLOW",
    "NUMERIC_VALUE_OUT_OF_RANGE",
    "INCOMPATIBLE_",
)
_NOT_FOUND_CONDITIONS = ("TABLE_OR_VIEW_NOT_FOUND", "SCHEMA_NOT_FOUND", "TABLE_NOT_FOUND")


def _error_condition(exc: BaseException) -> str:
    """Spark's stable error class (e.g. UNRESOLVED_COLUMN.WITH_SUGGESTION), '' if none."""
    for attr in ("getCondition", "getErrorClass"):
        fn = getattr(exc, attr, None)
        if callable(fn):
            try:
                value = fn()
            except Exception:
                continue
            if value:
                return str(value)
    return ""


def map_spark_error(exc: BaseException) -> ConnectorError:
    """Map Spark/Py4J/JDBC errors to a typed ``ConnectorError``.

    Order: Spark error condition (stable) -> exception class -> message fragments (fallback).
    """
    name = type(exc).__name__
    text = _redact(str(exc)).strip()
    message = text[:1000] or name
    cond = _error_condition(exc)
    low = text.lower()

    if cond.startswith(_NOT_FOUND_CONDITIONS):
        return ConnectorError(ErrorKind.NOT_FOUND, message)
    if cond.startswith("JDBC_EXTERNAL_ENGINE_SYNTAX_ERROR") or "JDBC_EXTERNAL_ENGINE" in text:
        # The remote database rejected the pushed-down query.
        if "does not exist" in low:
            return ConnectorError(ErrorKind.NOT_FOUND, message)
        if "permission denied" in low:
            return ConnectorError(ErrorKind.READ_ONLY_VIOLATION, message)
        return ConnectorError(ErrorKind.INVALID_QUERY, message)
    if cond.startswith(_INVALID_QUERY_CONDITIONS) or name in {
        "AnalysisException",
        "ParseException",
    }:
        return ConnectorError(ErrorKind.INVALID_QUERY, message)
    if "[PARSE_SYNTAX_ERROR]" in text:
        return ConnectorError(ErrorKind.INVALID_QUERY, message)
    if "read-only transaction" in low or "permission denied" in low:
        return ConnectorError(ErrorKind.READ_ONLY_VIOLATION, message)
    if "classnotfoundexception" in low and "driver" in low:
        return ConnectorError(
            ErrorKind.INTERNAL,
            "JDBC driver is not on the Spark classpath; create the session with "
            "init_spark_session() at startup (SparkSettings.packages/jars)",
        )
    if (
        ("connection" in low and ("refused" in low or "timed out" in low or "reset" in low))
        or "unknownhostexception" in low
        or "the connection attempt failed" in low
        or "too many connections" in low
        or "terminating connection" in low
    ):
        return ConnectorError(ErrorKind.SOURCE_UNAVAILABLE, message, retryable=True)
    if "authentication failed" in low or "password authentication" in low:
        return ConnectorError(ErrorKind.SOURCE_UNAVAILABLE, message)
    if "filenotfoundexception" in low or "PATH_NOT_FOUND" in text or "does not exist" in low:
        return ConnectorError(ErrorKind.SOURCE_UNAVAILABLE, message)
    if "outofmemory" in low:
        return ConnectorError(ErrorKind.INTERNAL, "engine ran out of memory; narrow the query")
    return ConnectorError(ErrorKind.INTERNAL, message)
