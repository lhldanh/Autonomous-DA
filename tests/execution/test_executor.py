from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from dataworker.connectors import (
    ColumnInfo,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
)
from dataworker.execution import (
    ExecutionError,
    ExecutionErrorCode,
    ExecutionLimits,
    LocalArtifactStore,
    PlanStatsCostGate,
    SafeExecutor,
)
from dataworker.sql import SchemaCatalog
from tests.connectors.fake import FakeConnector

CATALOG = SchemaCatalog({"orders": ["order_id", "status"]})


class Scripted:
    """Connector whose execute_query returns/raises what the test says and records calls."""

    capabilities = ConnectorCapabilities(kind="other", supports_dry_run=True, max_rows=50)

    def __init__(self, result: QueryResult | Exception, plan: str = "") -> None:
        self.result = result
        self.plan = plan
        self.calls: list[dict[str, Any]] = []
        self.cancelled: list[str] = []

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        self.calls.append({"sql": sql, **kw})
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def explain_query(self, sql: str) -> ExplainResult:
        return ExplainResult(plan=self.plan)

    def cancel_query(self, query_id: str) -> bool:
        self.cancelled.append(query_id)
        return True


def make_result(rows: list[list[Any]], truncated: bool = False) -> QueryResult:
    return QueryResult(
        columns=[
            ColumnInfo(name="order_id", data_type="int"),
            ColumnInfo(name="status", data_type="string"),
        ],
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        elapsed_ms=1,
        query_id="q",
    )


@pytest.fixture
def store(tmp_path: Path) -> LocalArtifactStore:
    return LocalArtifactStore(tmp_path / "artifacts")


def executor(conn: Any, store: LocalArtifactStore, **kw: Any) -> SafeExecutor:
    limits = kw.pop("limits", None)
    return SafeExecutor(conn, CATALOG, store, limits, **kw)


def test_happy_path_with_fake_connector(store: LocalArtifactStore) -> None:
    res = executor(FakeConnector(), store, limits=ExecutionLimits(head_rows=2)).execute(
        "SELECT * FROM orders"
    )
    assert res.summary.row_count == 4 and not res.summary.truncated
    assert res.head == [[1, "a"], [2, "b"]]
    assert res.columns == ["order_id", "status"]
    by_name = {c.name: c for c in res.summary.columns}
    assert by_name["order_id"].min == 1 and by_name["order_id"].max == 4
    assert by_name["status"].distinct_count == 4 and by_name["status"].null_count == 0
    table = store.read_table(res.artifact_id)
    assert table.height == 4
    assert table["order_id"].to_list() == [1, 2, 3, 4]


def test_provenance(store: LocalArtifactStore) -> None:
    sql = "select * from orders"
    res = executor(FakeConnector(), store).execute(sql, preview=True)
    p = res.provenance
    assert p.normalized_sql == "SELECT * FROM orders LIMIT 50"
    assert p.original_sql_sha256 == hashlib.sha256(sql.encode()).hexdigest()
    assert p.connector_kind == "other" and p.dialect == "spark"
    assert p.tables == ["orders"] and p.limit_enforced == 50  # clipped to connector max_rows
    assert p.artifact_id == res.artifact_id and p.executor_version
    assert p.started_at.endswith("+00:00") and p.row_count == 4 and not p.truncated
    assert store.read_provenance(res.artifact_id) == p


def test_preview_injects_limit_and_non_preview_does_not(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([[1, "a"]]))
    ex = executor(conn, store, limits=ExecutionLimits(preview_limit=7))
    ex.execute("SELECT order_id, status FROM orders", preview=True)
    ex.execute("SELECT order_id, status FROM orders")
    assert conn.calls[0]["sql"].endswith("LIMIT 7")
    assert "LIMIT" not in conn.calls[1]["sql"]


def test_row_cap_passed_and_truncation_reported(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([[i, "x"] for i in range(3)], truncated=True))
    res = executor(conn, store, limits=ExecutionLimits(row_cap=3)).execute(
        "SELECT order_id, status FROM orders"
    )
    assert conn.calls[0]["max_rows"] == 3
    assert res.summary.truncated and res.provenance.truncated and res.summary.row_cap == 3
    assert store.read_table(res.artifact_id).height == 3


def test_head_is_small_and_cells_clipped(store: LocalArtifactStore) -> None:
    rows = [[i, "y" * 1000] for i in range(100)]
    conn = Scripted(make_result(rows))
    res = executor(conn, store, limits=ExecutionLimits(head_rows=5, head_cell_chars=20)).execute(
        "SELECT order_id, status FROM orders"
    )
    assert len(res.head) == 5
    assert len(res.head[0][1]) < 50
    assert store.read_table(res.artifact_id)["status"][0] == "y" * 1000  # artifact is unclipped


def test_nulls_and_empty_result(store: LocalArtifactStore) -> None:
    res = executor(Scripted(make_result([[1, None], [None, "a"]])), store).execute(
        "SELECT order_id, status FROM orders"
    )
    assert {c.name: c.null_count for c in res.summary.columns} == {"order_id": 1, "status": 1}
    empty = executor(Scripted(make_result([])), store).execute(
        "SELECT order_id, status FROM orders WHERE 1 = 0"
    )
    assert empty.summary.row_count == 0 and empty.head == []
    assert store.read_table(empty.artifact_id).columns == ["order_id", "status"]


def test_duplicate_column_names_and_nested_values(store: LocalArtifactStore) -> None:
    result = QueryResult(
        columns=[
            ColumnInfo(name="a", data_type="int"),
            ColumnInfo(name="a", data_type="array<int>"),
        ],
        rows=[[1, [1, 2]]],
        row_count=1,
        truncated=False,
        elapsed_ms=0,
        query_id="q",
    )
    res = executor(Scripted(result), store).execute(
        "SELECT order_id AS a, order_id AS a FROM orders"
    )
    assert store.read_table(res.artifact_id).columns == ["a", "a_2"]


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * FROM secrets",
        "SELECT nope FROM orders",
        "SELECT pg_sleep(5)",
    ],
)
def test_validation_failures_never_reach_the_connector(sql: str, store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([]))
    with pytest.raises(ExecutionError) as exc:
        executor(conn, store).execute(sql)
    assert exc.value.code == ExecutionErrorCode.VALIDATION_FAILED
    assert exc.value.info.repairable and exc.value.info.issues
    assert conn.calls == []


def test_unknown_column_message_is_repair_oriented(store: LocalArtifactStore) -> None:
    with pytest.raises(ExecutionError) as exc:
        executor(Scripted(make_result([])), store).execute("SELECT statu FROM orders")
    assert "status" in exc.value.info.message


@pytest.mark.parametrize(
    ("kind", "code", "retryable", "repairable"),
    [
        (ErrorKind.TIMEOUT, ExecutionErrorCode.TIMEOUT, False, True),
        (ErrorKind.CANCELLED, ExecutionErrorCode.CANCELLED, False, False),
        (ErrorKind.SOURCE_UNAVAILABLE, ExecutionErrorCode.SOURCE_UNAVAILABLE, True, False),
        (ErrorKind.INVALID_QUERY, ExecutionErrorCode.INVALID_QUERY, False, True),
        (ErrorKind.INTERNAL, ExecutionErrorCode.INTERNAL, False, False),
    ],
)
def test_connector_errors_are_mapped(
    kind: ErrorKind,
    code: ExecutionErrorCode,
    retryable: bool,
    repairable: bool,
    store: LocalArtifactStore,
) -> None:
    conn = Scripted(ConnectorError(kind, "boom"))
    with pytest.raises(ExecutionError) as exc:
        executor(conn, store).execute("SELECT order_id FROM orders")
    info = exc.value.info
    assert (info.code, info.retryable, info.repairable) == (code, retryable, repairable)
    assert "boom" in info.message


def test_timeout_is_passed_and_can_only_be_lowered(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([]))
    ex = executor(conn, store, limits=ExecutionLimits(timeout_s=30))
    ex.execute("SELECT order_id FROM orders", timeout_s=5)
    ex.execute("SELECT order_id FROM orders", timeout_s=999)
    assert [c["timeout_s"] for c in conn.calls] == [5, 30]


def test_unexpected_exception_cancels_query(store: LocalArtifactStore) -> None:
    conn = Scripted(RuntimeError("secret-password=hunter2"))
    with pytest.raises(ExecutionError) as exc:
        executor(conn, store).execute("SELECT order_id FROM orders", query_id="qq")
    assert exc.value.code == ExecutionErrorCode.INTERNAL
    assert "hunter2" not in exc.value.info.message
    assert conn.cancelled == ["qq"]


def test_cancel_delegates_to_connector(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([]))
    assert executor(conn, store).cancel("abc") is True
    assert conn.cancelled == ["abc"]


def test_cost_gate_blocks_before_execution(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([]), plan="Statistics(sizeInBytes=2.0 GiB, rowCount=5000000)")
    ex = executor(conn, store, cost_gate=PlanStatsCostGate(max_rows=1_000_000))
    with pytest.raises(ExecutionError) as exc:
        ex.execute("SELECT order_id FROM orders")
    assert exc.value.code == ExecutionErrorCode.COST_LIMIT_EXCEEDED
    assert conn.calls == []


@pytest.mark.parametrize(
    ("plan", "blocked"),
    [
        ("Statistics(sizeInBytes=2.0 GiB, rowCount=10)", True),
        ("Statistics(sizeInBytes=10.0 KiB, rowCount=10)", False),
        ("no statistics here", False),
    ],
)
def test_plan_stats_gate_bytes(plan: str, blocked: bool) -> None:
    gate = PlanStatsCostGate(max_bytes=1 << 20)
    assert (gate.check("x", ExplainResult(plan=plan)) is not None) is blocked


def test_cost_gate_ignored_when_connector_cannot_explain(store: LocalArtifactStore) -> None:
    conn = Scripted(make_result([]), plan="rowCount=999999999")
    conn.capabilities = ConnectorCapabilities(kind="other", supports_dry_run=False)
    ex = executor(conn, store, cost_gate=PlanStatsCostGate(max_rows=1))
    ex.execute("SELECT order_id FROM orders")
    assert len(conn.calls) == 1


def test_artifact_write_failure_is_typed(store: LocalArtifactStore) -> None:
    class Broken(LocalArtifactStore):
        def put(self, table: pl.DataFrame, provenance: Any) -> Any:
            raise OSError("disk full")

    conn: Any = Scripted(make_result([]))
    ex = SafeExecutor(conn, CATALOG, Broken(store.root))
    with pytest.raises(ExecutionError) as exc:
        ex.execute("SELECT order_id FROM orders")
    assert exc.value.code == ExecutionErrorCode.ARTIFACT_WRITE_FAILED and exc.value.info.retryable


def test_result_is_json_serializable(store: LocalArtifactStore) -> None:
    res = executor(FakeConnector(), store).execute("SELECT * FROM orders")
    assert res.model_dump_json()
