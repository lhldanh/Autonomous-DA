"""Offline demo wiring for the API: ``python -m dataworker.api --demo-fake``.

No Postgres, Spark or model key. A tiny in-memory sqlite table stands in for the data and a
scripted chat model stands in for the LLM, behind the *real* pipeline, run manager, event log and
HTTP API. Everything it answers is a scripted sample: the plan, the SQL and the numbers are the
same for every question (only the clarification, which asks about "revenue", depends on the
text). Do not read anything it prints as an analysis of real data.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from dataworker.api.memory import InMemoryRunManager
from dataworker.api.models import RunOptions
from dataworker.api.service import ApiDeps
from dataworker.connectors import (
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
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, build_pipeline
from dataworker.runs import memory_checkpointer
from dataworker.text2sql.semantic import default_layer

LABEL = "scripted sample"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
ORDERS = [
    (1, "c1", "delivered", 120.0, "2017-01-05"),
    (2, "c2", "delivered", 80.0, "2017-01-09"),
    (3, "c1", "shipped", 45.5, "2017-02-01"),
    (4, "c3", "canceled", 10.0, "2017-02-03"),
    (5, "c2", "delivered", 200.0, "2017-03-11"),
]


class SampleConnector:
    """Read-only `Connector` over an in-memory sqlite `orders` table."""

    capabilities = ConnectorCapabilities(kind="other", max_rows=1000)

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE orders (order_id INTEGER, customer_id TEXT, status TEXT, "
            "amount REAL, created_at TEXT)"
        )
        self.conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", ORDERS)
        self.conn.commit()
        self.conn.execute("PRAGMA query_only = ON")

    def list_tables(self) -> list[str]:
        return ["orders"]

    def describe_table(self, name: str) -> TableInfo:
        rows = self.conn.execute(f"PRAGMA table_info({name})").fetchall()
        if not rows:
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")
        kinds = {"INTEGER": "int", "REAL": "double", "TEXT": "string"}
        return TableInfo(
            name=name,
            columns=[ColumnInfo(name=r[1], data_type=kinds.get(r[2], "string")) for r in rows],
        )

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        return self.execute_query(f"SELECT * FROM {name} LIMIT {limit}", max_rows=limit)

    def profile_data(self, name: str) -> TableProfile:
        info = self.describe_table(name)
        n = self.conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        return TableProfile(
            table=name,
            row_count=n,
            columns=[
                ColumnProfile(name=c.name, data_type=c.data_type, null_count=0)
                for c in info.columns
            ],
        )

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        t0 = time.monotonic()
        try:
            cur = self.conn.execute(sql)
            cap = min(max_rows, self.capabilities.max_rows)
            fetched = cur.fetchmany(cap + 1)
        except sqlite3.Error as exc:
            raise ConnectorError(ErrorKind.INVALID_QUERY, str(exc)) from exc
        rows = [list(r) for r in fetched[:cap]]
        cols = [
            ColumnInfo(name=d[0], data_type=_type_of(rows, i))
            for i, d in enumerate(cur.description or [])
        ]
        return QueryResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=len(fetched) > cap,
            elapsed_ms=int((time.monotonic() - t0) * 1000),
            query_id=query_id or "q",
        )

    def explain_query(self, sql: str) -> ExplainResult:
        return ExplainResult(plan="")

    def cancel_query(self, query_id: str) -> bool:
        return False

    def close(self) -> None:
        self.conn.close()


def _type_of(rows: list[list[Any]], i: int) -> str:
    for row in rows:
        v = row[i]
        if v is None:
            continue
        if isinstance(v, int) and not isinstance(v, bool):
            return "bigint"
        return "double" if isinstance(v, float) else "string"
    return "string"


def _plan_reply() -> str:
    body = {
        "hypotheses": [
            {"id": "h1", "statement": f"Orders are concentrated in a few statuses ({LABEL})"}
        ],
        "steps": [
            {
                "id": sid,
                "hypothesis_id": "h1",
                "description": f"{desc} ({LABEL})",
                "tool_hint": "run_sql",
                "intent": "aggregate",
                "depends_on": deps,
                "expected_evidence": "a clear ranking",
            }
            for sid, desc, deps in (
                ("s1", "Count orders per status", []),
                ("s2", "Total order amount per status", ["s1"]),
            )
        ],
    }
    return "```json\n" + json.dumps(body) + "\n```"


class ScriptedModel(BaseChatModel):
    """Answers by role (the planner or Text-to-SQL system prompt); never exhausts its script."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    routes: dict[str, list[str]]

    KEYS: ClassVar[dict[str, str]] = {
        "plan": "planner of an autonomous data analyst",
        "repair": "You repair Spark SQL",
        "generate": "expert data analyst who writes Spark SQL",
    }

    @property
    def _llm_type(self) -> str:
        return "scripted-demo"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        system = str(messages[0].content)
        route = next((r for r, key in self.KEYS.items() if key in system), None)
        queue = self.routes.get(route or "", [])
        if not queue:
            raise RuntimeError(f"the demo script has no reply for this prompt ({route})")
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        msg = AIMessage(
            content=text,
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        raise NotImplementedError


def new_model() -> ScriptedModel:
    sql = [
        f"```sql\n{s}\n```\nRationale: {desc} ({LABEL})."
        for s, desc in ((COUNT_SQL, "Counts orders per status"), (AMOUNT_SQL, "Sums amounts"))
    ]
    return ScriptedModel(routes={"plan": [_plan_reply()], "generate": sql})


def build_demo_deps(artifacts_dir: Path | None = None) -> ApiDeps:
    """`ApiDeps` over in-memory events and run rows, sqlite data and the scripted model."""
    sink = InMemoryEventSink()
    runs = InMemoryRunManager(sink)
    artifacts = LocalArtifactStore(
        artifacts_dir or Path(tempfile.mkdtemp(prefix="dataworker-demo-"))
    )
    connector = SampleConnector()
    saver = memory_checkpointer()  # shared, so an answer finds the paused run

    def factory(run_id: str, options: RunOptions) -> Pipeline:
        model = new_model()
        return build_pipeline(
            run_id=run_id,
            connector=connector,
            chat_model_factory=lambda _caller: model,
            artifact_store=artifacts,
            sink=sink,
            checkpointer=saver,
            budgets=BudgetConfig(**options.model_dump(exclude_none=True)),
            semantic=default_layer(),
            clarification=True,
            interactive=True,
            cancel_check=runs.is_cancel_requested,
        )

    return ApiDeps(pipeline_factory=factory, runs=runs, sink=sink, artifacts=artifacts)
