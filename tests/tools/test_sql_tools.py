"""End to end: gateway -> sql tools -> SafeExecutor -> fake connector -> artifact store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.execution import ExecutionLimits, LocalArtifactStore, SafeExecutor
from dataworker.sql import SchemaCatalog
from dataworker.tools import (
    Agent,
    Phase,
    PolicyGateway,
    RunContext,
    ToolError,
    ToolRegistry,
    ToolResult,
)
from dataworker.tools.sql_tools import register_sql_tools
from tests.connectors.fake import FakeConnector


class Env:
    def __init__(self, tmp_path: Path, limits: ExecutionLimits | None = None) -> None:
        self.connector = FakeConnector()
        self.store = LocalArtifactStore(tmp_path / "artifacts")
        catalog = SchemaCatalog.from_connector(self.connector)
        executor = SafeExecutor(self.connector, catalog, self.store, limits)
        self.registry = ToolRegistry()
        register_sql_tools(self.registry, executor)
        self.sink = InMemoryEventSink()
        self.gateway = PolicyGateway(self.registry, self.sink)
        self.ctx = RunContext("run-sql")

    def call(self, tool: str, args: object, agent: str = Agent.INVESTIGATOR, phase=Phase.EXPLORE):
        return self.gateway.call(agent, phase, tool, args, self.ctx)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_execute_sql_full_path(env: Env) -> None:
    out = env.call("execute_sql", {"sql": "SELECT * FROM orders", "purpose": "count all orders"})
    assert isinstance(out, ToolResult), out
    assert out.data["summary"]["row_count"] == 4
    assert out.data["columns"] == ["order_id", "status"]
    assert len(out.data["head"]) == 4
    [artifact_id] = out.artifact_ids
    assert artifact_id == out.data["artifact_id"]
    # the full result is in the artifact store, provenance links it back to the query
    assert env.store.read_table(artifact_id).height == 4
    assert env.store.read_provenance(artifact_id).query_id == f"run-sql-{out.call_id}"
    types = [e.event_type for e in env.sink.list_events("run-sql")]
    assert types == [EventType.TOOL_CALL, EventType.TOOL_RESULT]


def test_execute_sql_max_rows_caps_artifact_and_flags_truncation(env: Env) -> None:
    out = env.call(
        "execute_sql", {"sql": "SELECT * FROM orders", "purpose": "see a few", "max_rows": 2}
    )
    assert isinstance(out, ToolResult)
    assert out.data["summary"]["row_count"] == 2 and out.data["summary"]["truncated"] is True
    assert len(out.data["head"]) == 2


def test_execute_sql_preview_enforces_limit(env: Env) -> None:
    out = env.call(
        "execute_sql", {"sql": "SELECT * FROM orders", "purpose": "peek at rows", "preview": True}
    )
    assert isinstance(out, ToolResult)
    assert out.data["provenance"]["limit_enforced"] == 50  # min(preview_limit, connector cap)


@pytest.mark.parametrize(
    "sql", ["DELETE FROM orders", "DROP TABLE orders", "INSERT INTO orders VALUES (1, 'x')"]
)
def test_write_statement_rejected_end_to_end_with_validator_hint(env: Env, sql: str) -> None:
    out = env.call("execute_sql", {"sql": sql, "purpose": "try to modify data"})
    assert isinstance(out, ToolError)
    assert out.code == "validation_failed" and out.repairable and not out.retryable
    assert "not_select" in out.message and "only SELECT is allowed" in out.message
    assert out.hint and "read-only" in out.hint
    # rejected before reaching the engine: nothing was stored
    assert not list((env.store.root).glob("*.parquet"))
    assert env.sink.list_events("run-sql")[-1].event_type == EventType.ERROR


def test_unknown_table_error_keeps_close_match_hint(env: Env) -> None:
    out = env.call("execute_sql", {"sql": "SELECT * FROM ordres", "purpose": "typo in table"})
    assert isinstance(out, ToolError)
    assert "Did you mean: orders" in out.message and "orders" in (out.hint or "")


def test_list_tables_and_describe_schema(env: Env) -> None:
    listed = env.call("list_tables", {})
    assert isinstance(listed, ToolResult) and listed.data["tables"] == ["orders"]
    desc = env.call("describe_schema", {"table": "ORDERS"})
    assert isinstance(desc, ToolResult)
    assert desc.data["table"] == "orders"
    assert [c["name"] for c in desc.data["columns"]] == ["order_id", "status"]


def test_describe_schema_unknown_table_and_injection_shaped_name(env: Env) -> None:
    bad = env.call("describe_schema", {"table": "ordres"})
    assert isinstance(bad, ToolError) and bad.code == "not_found" and "orders" in (bad.hint or "")
    evil = env.call("describe_schema", {"table": "orders; DROP TABLE orders"})
    assert isinstance(evil, ToolError) and evil.code == "invalid_arguments"
    qualified = env.call("sample_table", {"table": "other.orders"})
    assert isinstance(qualified, ToolError) and qualified.code == "invalid_arguments"


def test_sample_table(env: Env) -> None:
    out = env.call("sample_table", {"table": "orders", "limit": 3}, phase=Phase.VERIFY)
    assert isinstance(out, ToolResult)
    assert out.data["summary"]["row_count"] == 3 and out.artifact_ids
    over = env.call("sample_table", {"table": "orders", "limit": 21})
    assert isinstance(over, ToolError) and over.code == "invalid_arguments"


def test_phase_and_agent_allowlists(env: Env) -> None:
    g = env.gateway

    def names(agent: str, phase: Phase) -> list[str]:
        return sorted(s.name for s in g.visible_tools(agent, phase))

    all_four = ["describe_schema", "execute_sql", "list_tables", "sample_table"]
    for phase in (Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY):
        assert names(Agent.INVESTIGATOR, phase) == all_four
    assert names(Agent.INVESTIGATOR, Phase.PLAN) == ["describe_schema", "list_tables"]
    assert names(Agent.INVESTIGATOR, Phase.REPORT) == []
    assert names(Agent.PLANNER, Phase.PLAN) == ["describe_schema", "list_tables"]
    assert names(Agent.PLANNER, Phase.EXPLORE) == ["describe_schema", "list_tables"]
    assert names(Agent.REPORTER, Phase.REPORT) == []

    # the planner cannot run SQL even if it asks for the tool by name
    out = env.call(
        "execute_sql",
        {"sql": "SELECT * FROM orders", "purpose": "planner sneaks a query"},
        agent=Agent.PLANNER,
        phase=Phase.PLAN,
    )
    assert isinstance(out, ToolError) and out.code == "not_allowed"
    # and the investigator cannot run SQL while only planning
    out = env.call(
        "execute_sql",
        {"sql": "SELECT * FROM orders", "purpose": "query during plan"},
        phase=Phase.PLAN,
    )
    assert isinstance(out, ToolError) and out.code == "not_allowed"


def test_schemas_shown_to_the_model_are_strict(env: Env) -> None:
    schemas = env.gateway.visible_schemas(Agent.INVESTIGATOR, Phase.EXPLORE)
    by_name = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
    assert all(p["additionalProperties"] is False for p in by_name.values())
    assert set(by_name["execute_sql"]["properties"]) == {"sql", "purpose", "preview", "max_rows"}
    json.dumps(schemas)


def test_execute_sql_argument_validation(env: Env) -> None:
    for args in (
        {"sql": "SELECT 1"},  # purpose missing
        {"sql": "", "purpose": "empty sql here"},
        {"sql": "SELECT * FROM orders", "purpose": "hi"},  # purpose too short
        {"sql": "SELECT * FROM orders", "purpose": "valid purpose", "max_rows": 10**9},
        {"sql": "SELECT * FROM orders", "purpose": "valid purpose", "dry_run": True},
        {"sql": "x" * 9000, "purpose": "oversize sql statement"},
    ):
        out = env.call("execute_sql", args)
        assert isinstance(out, ToolError) and out.code == "invalid_arguments", args


def test_result_to_the_llm_stays_small_with_wide_output(tmp_path: Path) -> None:
    env = Env(tmp_path, ExecutionLimits(head_rows=20, head_cell_chars=10_000))
    env.connector.rows = [[i, "s" * 5000] for i in range(50)]
    out = env.call("execute_sql", {"sql": "SELECT * FROM orders", "purpose": "wide rows"})
    assert isinstance(out, ToolResult) and out.truncated
    assert len(out.render().encode()) <= env.gateway.max_result_bytes
    assert "note" in out.data
