"""A full toolset over the in-memory sqlite connector and the in-memory artifact store."""

from __future__ import annotations

from typing import Any

from dataworker.catalog.profile import profile_database
from dataworker.catalog.relationships import discover_relationships
from dataworker.connectors import ColumnInfo, QueryResult
from dataworker.events import InMemoryEventSink
from dataworker.execution import SafeExecutor
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.orchestrator.phases import Phase
from dataworker.sandbox import FakeSandbox
from dataworker.sql import SchemaCatalog
from dataworker.text2sql.semantic import SemanticLayer
from dataworker.tools import Agent, PolicyGateway, RunContext, ToolOutcome, ToolResult
from dataworker.tools.memory_store import InMemoryArtifactStore
from dataworker.tools.toolset import (
    PHASE_ORDER,
    ToolsetDeps,
    build_registry,
    toolset_budget,
)
from tests.catalog.sqlite_fake import SCHEMA, MultiSqliteConnector


class TypedSqlite(MultiSqliteConnector):
    """The profiling fake, but result columns carry types inferred from the values."""

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        res = super().execute_query(sql, **kw)
        cols = []
        for i, c in enumerate(res.columns):
            vals = [r[i] for r in res.rows if r[i] is not None]
            if vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
                kind = "bigint"
            elif vals and all(isinstance(v, int | float) for v in vals):
                kind = "double"
            else:
                kind = "string"
            cols.append(ColumnInfo(name=c.name, data_type=kind))
        return res.model_copy(update={"columns": cols})


def make_connector() -> TypedSqlite:
    return TypedSqlite(SCHEMA)


class Toolset:
    def __init__(self, **deps: Any) -> None:
        self.conn: TypedSqlite = make_connector()
        self.catalog = SchemaCatalog.from_connector(self.conn)
        self.store = InMemoryArtifactStore()
        self.executor = SafeExecutor(self.conn, self.catalog, self.store)
        self.ledger = InMemoryFindingsLedger()
        deps.setdefault("relationships", discover_relationships(profile_database(self.conn)))
        deps.setdefault("semantic", SemanticLayer.load())
        deps.setdefault("sandbox", FakeSandbox())  # the documented registry has execute_python
        self.deps = ToolsetDeps(self.executor, ledger=self.ledger, **deps)
        self.registry = build_registry(self.deps)
        self.sink = InMemoryEventSink()
        self.gateway = PolicyGateway(self.registry, self.sink)
        self.ctx = RunContext("run-t", budget=toolset_budget())

    def call(
        self,
        tool: str,
        args: object,
        agent: str = Agent.INVESTIGATOR,
        phase: Phase | None = None,
        ctx: RunContext | None = None,
    ) -> ToolOutcome:
        spec = self.registry.get(tool)
        if phase is None:
            phase = next(p for p in PHASE_ORDER if spec.allows(agent, p))
        return self.gateway.call(agent, phase, tool, args, ctx or self.ctx)

    def ok(self, tool: str, args: object, **kw: Any) -> ToolResult:
        out = self.call(tool, args, **kw)
        assert isinstance(out, ToolResult), out
        return out

    def sql(self, sql: str = "SELECT * FROM orders", **kw: Any) -> str:
        out = self.ok("execute_sql", {"sql": sql, "purpose": "test fixture query"}, **kw)
        return out.data["artifact_id"]


def put_frame(ts: Toolset, df: Any, call_id: str, run_id: str = "run-t", truncated: bool = False):
    """Store ``df`` as an artifact of ``run_id`` (as if a tool call produced it)."""
    from dataworker.tools.artifact_tools import ArtifactAccess
    from dataworker.tools.spec import ToolCallContext

    ctx = ToolCallContext(run_id, call_id, Agent.INVESTIGATOR, Phase.EXECUTE, 30.0)
    acc = ArtifactAccess(ts.store)
    ref = acc.derive(ctx, df, op="fixture", parents=[], spec={}, truncated=truncated, started=0.0)
    return ref.artifact_id
