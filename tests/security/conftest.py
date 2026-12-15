"""Shared fixtures for the security suite: offline, deterministic, no network, no LLM."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from dataworker.events import InMemoryEventSink
from dataworker.execution import ExecutionLimits, LocalArtifactStore, SafeExecutor
from dataworker.execution.artifacts import Provenance
from dataworker.investigator import InMemoryFindingsLedger, register_finding_tools
from dataworker.sql import SchemaCatalog
from dataworker.tools import Phase, PolicyGateway, RunContext, ToolRegistry
from dataworker.tools.sql_tools import register_sql_tools
from dataworker.tools.stats_tools import register_stats_tools
from tests.api.conftest import env  # noqa: F401  (fixture reused by the API abuse tests)
from tests.connectors.fake import FakeConnector
from tests.replay.conftest import clock, demo_store  # noqa: F401
from tests.replay.test_api import server  # noqa: F401
from tests.tools.helpers import make_spec


@pytest.fixture(autouse=True)
def _quiet_logs() -> None:
    logging.getLogger("sqlglot").setLevel(logging.CRITICAL)


def provenance(run_id: str, tag: str = "q") -> Provenance:
    return Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="other",
        dialect="spark",
        tables=[],
        columns=[],
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_ms=1,
        row_count=3,
        row_cap=100,
        truncated=False,
        limit_enforced=None,
        executor_version="1",
        query_id=f"{run_id}-{tag}",
    )


@dataclass
class ToolEnv:
    """The real registry (sql, stats, findings) behind the real gateway, over a fake connector."""

    tmp_path: Path
    rows: list[list[Any]] | None = None
    ctx: RunContext = field(default_factory=lambda: RunContext("run-a"))

    def __post_init__(self) -> None:
        connector = FakeConnector()
        if self.rows is not None:
            connector.rows = self.rows
        self.connector = connector
        self.store = LocalArtifactStore(self.tmp_path / "artifacts")
        executor = SafeExecutor(
            connector,
            SchemaCatalog.from_connector(connector),
            self.store,
            ExecutionLimits(head_rows=2),
        )
        self.registry = ToolRegistry()
        register_sql_tools(self.registry, executor)
        register_stats_tools(self.registry, self.store)
        self.ledger = InMemoryFindingsLedger()
        register_finding_tools(self.registry, self.ledger, self.store)
        self.handler_calls: list[str] = []
        self.registry.register(
            make_spec(
                "plan_only_tool",
                phases=frozenset({Phase.PLAN}),
                agents=frozenset({"planner"}),
            )
        )
        self.sink = InMemoryEventSink()
        self.gateway = PolicyGateway(self.registry, self.sink)

    def put(self, run_id: str, tag: str = "q") -> str:
        df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 7.0]})
        return self.store.put(df, provenance(run_id, tag)).artifact_id

    def call(
        self,
        tool: Any,
        args: Any,
        *,
        agent: Any = "investigator",
        phase: Any = Phase.EXECUTE,
        **kw: Any,
    ):
        return self.gateway.call(agent, phase, tool, args, self.ctx, **kw)


@pytest.fixture
def tool_env(tmp_path: Path) -> ToolEnv:
    return ToolEnv(tmp_path)
