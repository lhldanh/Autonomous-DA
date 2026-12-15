"""estimate_query_cost and the scan budget hook, with fake connectors (no Spark)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict, Field

from dataworker.connectors import (
    ColumnInfo,
    Connector,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    PartitionStat,
    TableInfo,
)
from dataworker.connectors.files import collect_partition_stats
from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.tools import Agent, Phase, PolicyGateway, RunContext, ToolError, ToolResult
from dataworker.tools.cost import (
    Confidence,
    ScanBudget,
    ScanBudgetHook,
    estimate_query_cost,
)
from tests.tools.helpers import EchoResult, make_registry, make_spec

MB = 1 << 20


def conn(c: Any) -> Connector:
    return cast(Connector, c)


class FileLike:
    """Hive-partitioned table `trips` (year x month) + unpartitioned `zones`."""

    capabilities = ConnectorCapabilities(kind="files", supports_partition_stats=True)

    def __init__(self) -> None:
        self.parts = [
            PartitionStat(
                values={"year": str(y), "month": f"{m:02d}"}, files=2, size_bytes=100 * MB
            )
            for y in (2023, 2024)
            for m in range(1, 13)
        ]

    def list_tables(self) -> list[str]:
        return ["trips", "zones"]

    def describe_table(self, name: str) -> TableInfo:
        if name == "trips":
            return TableInfo(
                name=name,
                columns=[ColumnInfo(name="fare", data_type="double")],
                partition_columns=["year", "month"],
                file_count=48,
                size_bytes=2400 * MB,
            )
        if name == "zones":
            return TableInfo(name=name, columns=[], file_count=1, size_bytes=MB)
        raise ConnectorError(ErrorKind.NOT_FOUND, name)

    def partition_stats(self, name: str) -> list[PartitionStat]:
        return self.parts if name == "trips" else []

    def explain_query(self, sql: str) -> ExplainResult:
        raise AssertionError("not dry-run capable")


class Jdbc:
    capabilities = ConnectorCapabilities(kind="jdbc", supports_dry_run=True)

    def __init__(self, plan: str = "== Physical Plan ==") -> None:
        self.plan = plan

    def list_tables(self) -> list[str]:
        return ["orders"]

    def describe_table(self, name: str) -> TableInfo:
        return TableInfo(name=name, columns=[])

    def explain_query(self, sql: str) -> ExplainResult:
        return ExplainResult(plan=self.plan)


def est(sql: str) -> Any:
    return estimate_query_cost(FileLike(), sql)  # type: ignore[arg-type]


def test_full_scan_uses_partition_listing() -> None:
    e = est("SELECT avg(fare) FROM trips")
    assert e.scan_bytes == 24 * 100 * MB and e.partitions == 24 and e.files == 48
    assert e.method == "partition_listing" and e.confidence == Confidence.MEDIUM
    assert e.approximate


@pytest.mark.parametrize(
    ("where", "partitions"),
    [
        ("year = 2024", 12),
        ("year = 2024 AND month = '03'", 1),
        ("year = 2024 AND month = 3", 1),  # numeric compare of '03' and 3
        ("year IN (2023, 2024) AND month BETWEEN 1 AND 6", 12),
        ("year >= 2024 AND month <= 2", 2),
        ("2024 = year AND 6 > month", 5),  # reversed operands
        ("year <> 2023", 12),
        ("t.year = 2023", 12),
        ("fare > 10", 24),  # non-partition predicate prunes nothing
        ("year = 2024 OR month = 1", 24),  # OR is not analysed: conservative
        ("year = 1999", 0),
    ],
)
def test_partition_pruning(where: str, partitions: int) -> None:
    e = est(f"SELECT count(*) FROM trips t WHERE {where}")
    assert e.partitions == partitions, e
    assert e.scan_bytes == partitions * 100 * MB
    if 0 < partitions < 24:
        assert e.method == "partition_pruning"
        assert e.tables[0].pruned_by


def test_date_literal_and_subquery_scope() -> None:
    e = est("SELECT * FROM (SELECT * FROM trips WHERE year = 2024) s WHERE fare > 1")
    assert e.partitions == 12
    e = est("WITH x AS (SELECT * FROM trips WHERE month = '01') SELECT * FROM x")
    assert e.partitions == 2  # the CTE name itself is not a table


def test_join_sums_tables_and_self_join_counts_twice() -> None:
    e = est("SELECT 1 FROM trips t JOIN zones z ON 1=1 WHERE t.year = 2024 AND t.month = '01'")
    assert e.scan_bytes == 100 * MB + MB
    assert {s.table for s in e.tables} == {"trips", "zones"}
    e = est("SELECT 1 FROM trips a JOIN trips b ON a.fare = b.fare WHERE a.year = 2024")
    assert e.partitions == 12 + 24  # unqualified/other-alias pruning is not assumed for b


def test_unknown_table_and_unparsable_sql() -> None:
    e = est("SELECT * FROM ghosts")
    assert e.scan_bytes is None and e.confidence == Confidence.UNKNOWN
    assert e.unknown_tables == ["ghosts"]
    e = est("SELEC FROM WHERE (")
    assert e.method == "unparsed" and e.scan_bytes is None
    e = est("SELECT 1")
    assert e.scan_bytes == 0 and e.method == "no_tables"


def test_table_size_without_partition_provider() -> None:
    class NoParts(FileLike):
        partition_stats = None  # type: ignore[assignment]

    e = estimate_query_cost(NoParts(), "SELECT * FROM trips WHERE year = 2024")  # type: ignore[arg-type]
    assert e.method == "table_size" and e.scan_bytes == 2400 * MB
    assert e.confidence == Confidence.LOW
    assert any("upper bound" in n for n in e.notes)


def test_jdbc_uses_plan_statistics_when_present() -> None:
    plan = "Statistics(sizeInBytes=2.0 GiB, rowCount=5.0E+7)"
    e = estimate_query_cost(Jdbc(plan), "SELECT * FROM orders")  # type: ignore[arg-type]
    assert e.scan_bytes == 2 * (1 << 30) and e.est_rows == 50_000_000
    assert e.method == "explain_stats" and e.confidence == Confidence.LOW


def test_jdbc_without_statistics_is_unknown_heuristic() -> None:
    e = estimate_query_cost(Jdbc(), "SELECT * FROM orders WHERE id = 1")  # type: ignore[arg-type]
    assert e.scan_bytes is None and e.method == "jdbc_heuristic"
    assert e.confidence == Confidence.UNKNOWN and e.notes


def test_collect_partition_stats_from_real_files(tmp_path: Path) -> None:
    for y, m, n in ((2024, "01", 5), (2024, "02", 7), (2023, "01", 3)):
        d = tmp_path / f"year={y}" / f"month={m}"
        d.mkdir(parents=True)
        (d / "part-0.parquet").write_bytes(b"x" * n)
        (d / "part-1.parquet").write_bytes(b"x" * n)
    files = sorted(tmp_path.rglob("*.parquet"))
    stats = {tuple(p.values.items()): p for p in collect_partition_stats(tmp_path, files)}
    assert len(stats) == 3
    p = stats[(("year", "2024"), ("month", "02"))]
    assert p.files == 2 and p.size_bytes == 14
    assert collect_partition_stats(files[0], [files[0]]) == []


# -- budget hook through the gateway -----------------------------------------------------------


class SqlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(description="SQL.")


class SqlResult(BaseModel):
    summary: dict[str, Any]
    bytes_scanned: int | None = None


def gateway(
    budget: ScanBudget, *, measured: int | None = None, connector: Any = None
) -> tuple[PolicyGateway, InMemoryEventSink, ScanBudgetHook]:
    def handler(args: SqlArgs, ctx: Any) -> SqlResult:
        return SqlResult(summary={"row_count": 3, "truncated": False}, bytes_scanned=measured)

    spec = make_spec("execute_sql", args_model=SqlArgs, result_model=SqlResult, handler=handler)
    sink = InMemoryEventSink()
    hook = ScanBudgetHook(conn(connector or FileLike()), budget)
    gw = PolicyGateway(make_registry(spec), sink, hooks=[hook], observers=[hook.observe])
    return gw, sink, hook


def run(gw: PolicyGateway, sql: str, ctx: RunContext, cid: str = "c") -> Any:
    return gw.call(Agent.INVESTIGATOR, Phase.EXPLORE, "execute_sql", {"sql": sql}, ctx, call_id=cid)


def test_over_query_budget_is_denied_with_repair_hint() -> None:
    gw, sink, _ = gateway(ScanBudget(max_bytes_per_query=500 * MB))
    ctx = RunContext("r")
    out = run(gw, "SELECT avg(fare) FROM trips", ctx)
    assert isinstance(out, ToolError)
    assert out.code == "scan_budget_exceeded" and out.repairable
    assert out.hint and "partition column" in out.hint and "year, month" in out.hint
    assert "2,400.0 MiB" in out.message or "2.3 GiB" in out.message
    err = next(e for e in sink.list_events("r") if e.event_type == EventType.ERROR)
    assert err.payload["scan"]["estimate"]["scan_bytes"] == 2400 * MB
    assert err.payload["scan"]["executed"] is False


def test_pruned_query_runs_and_event_has_estimate_and_actual() -> None:
    gw, sink, hook = gateway(ScanBudget(max_bytes_per_query=500 * MB), measured=150 * MB)
    ctx = RunContext("r")
    out = run(gw, "SELECT avg(fare) FROM trips WHERE year = 2024 AND month = '01'", ctx)
    assert isinstance(out, ToolResult)
    ev = next(e for e in sink.list_events("r") if e.event_type == EventType.TOOL_RESULT)
    scan = ev.payload["scan"]
    assert scan["estimate"]["scan_bytes"] == 100 * MB and scan["executed"] is True
    assert scan["actual"]["bytes_scanned"] == 150 * MB
    assert scan["actual"]["estimate_ratio"] == 1.5
    assert scan["actual"]["rows_returned"] == 3
    assert hook.used_bytes("r") == 150 * MB  # trued up to the measurement


def test_run_budget_accumulates_then_exhausts() -> None:
    gw, _, hook = gateway(ScanBudget(max_bytes_per_query=None, max_bytes_per_run=250 * MB))
    ctx = RunContext("r")
    q = "SELECT * FROM trips WHERE year = 2024 AND month = '0{}'"
    assert isinstance(run(gw, q.format(1), ctx, "a"), ToolResult)
    assert isinstance(run(gw, q.format(2), ctx, "b"), ToolResult)
    assert hook.used_bytes("r") == 200 * MB
    out = run(gw, q.format(3), ctx, "c")
    assert isinstance(out, ToolError) and out.code == "scan_budget_exhausted"
    assert out.repairable and "50.0 MiB" in (out.hint or "")
    assert hook.used_bytes("r") == 200 * MB  # a refusal reserves nothing
    other = RunContext("other")
    assert isinstance(run(gw, q.format(1), other, "d"), ToolResult)  # budgets are per run


def test_exhausted_run_budget_is_not_repairable() -> None:
    gw, _, _ = gateway(ScanBudget(max_bytes_per_query=None, max_bytes_per_run=100 * MB))
    ctx = RunContext("r")
    q = "SELECT * FROM trips WHERE year = 2024 AND month = '01'"
    assert isinstance(run(gw, q, ctx, "a"), ToolResult)
    out = run(gw, q, ctx, "b")
    assert isinstance(out, ToolError) and not out.repairable
    assert "finish" in (out.hint or "")


def test_unknown_estimate_allowed_unless_deny_unknown() -> None:
    gw, _, _ = gateway(ScanBudget(), connector=Jdbc())
    assert isinstance(run(gw, "SELECT * FROM orders", RunContext("r")), ToolResult)
    gw, _, _ = gateway(ScanBudget(deny_unknown=True), connector=Jdbc())
    out = run(gw, "SELECT * FROM orders", RunContext("r"))
    assert isinstance(out, ToolError) and out.code == "scan_budget_unknown" and out.repairable


def test_other_tools_are_ignored_and_refused_call_refunds_reservation() -> None:
    gw, _, hook = gateway(ScanBudget())
    ctx = RunContext("r")
    # A call that fails at argument validation never reaches the hook or the observer.
    out = gw.call(Agent.INVESTIGATOR, Phase.EXPLORE, "execute_sql", {"nope": 1}, ctx)
    assert isinstance(out, ToolError) and out.code == "invalid_arguments"
    assert hook.used_bytes("r") == 0
    # Another hook refusing after ours returns the reservation.
    refuse = lambda spec, args, c: "no"  # noqa: E731
    hook2 = ScanBudgetHook(conn(FileLike()), ScanBudget())
    spec = make_spec("execute_sql", args_model=SqlArgs, result_model=EchoResult)
    gw2 = PolicyGateway(
        make_registry(spec), InMemoryEventSink(), hooks=[hook2, refuse], observers=[hook2.observe]
    )
    out = run(gw2, "SELECT * FROM trips", RunContext("r2"))
    assert isinstance(out, ToolError) and out.code == "budget_exceeded"
    assert hook2.used_bytes("r2") == 0
