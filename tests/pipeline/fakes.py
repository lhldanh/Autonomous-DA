"""Offline fakes for the pipeline: an in-memory sqlite connector and a prompt-routed chat model."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Sequence
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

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

ORDERS = [
    (1, "c1", "delivered", 120.0, "2017-01-05"),
    (2, "c2", "delivered", 80.0, "2017-01-09"),
    (3, "c1", "shipped", 45.5, "2017-02-01"),
    (4, "c3", "canceled", 10.0, "2017-02-03"),
    (5, "c2", "delivered", 200.0, "2017-03-11"),
]


class SqliteConnector:
    """Read-only `Connector` over an in-memory sqlite database (no Spark, no files)."""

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
        self.sqls: list[str] = []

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
        self.sqls.append(sql)
        t0 = time.monotonic()
        try:
            cur = self.conn.execute(sql)
            fetched = cur.fetchmany(min(max_rows, self.capabilities.max_rows) + 1)
        except sqlite3.Error as exc:
            raise ConnectorError(ErrorKind.INVALID_QUERY, str(exc)) from exc
        cap = min(max_rows, self.capabilities.max_rows)
        rows = [list(r) for r in fetched[:cap]]
        names = [d[0] for d in cur.description or []]
        cols = [ColumnInfo(name=n, data_type=_type_of(rows, i)) for i, n in enumerate(names)]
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
        if isinstance(v, bool):
            return "boolean"
        if isinstance(v, int):
            return "bigint"
        if isinstance(v, float):
            return "double"
        return "string"
    return "string"


class RoutedChatModel(BaseChatModel):
    """Replies by role: the route whose key appears in the SYSTEM prompt supplies the next
    scripted reply. Routes: `plan`, `generate` (Text-to-SQL), `repair`, `reflect`, `plan_critic`,
    `synthesize`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    routes: dict[str, list[str]]
    seen: list[str] = []  # noqa: RUF012  (route name of each call, in order)
    prompts: list[tuple[str, str]] = []  # noqa: RUF012  (route, user prompt text)
    systems: list[tuple[str, str]] = []  # noqa: RUF012  (route, system prompt text)

    KEYS: ClassVar[dict[str, str]] = {
        "plan": "planner of an autonomous data analyst",
        "repair": "You repair Spark SQL",
        "generate": "expert data analyst who writes Spark SQL",
        "reflect": "reflection step of an autonomous data analyst",
        "plan_critic": "review the plan of an autonomous data analyst",
        "synthesize": "write the ANSWER section of a data-analysis report",
    }

    @property
    def _llm_type(self) -> str:
        return "routed-fake"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        system = str(messages[0].content)
        route = next((r for r, key in self.KEYS.items() if key in system), None)
        if route is None:
            raise AssertionError(f"no route for system prompt: {system[:80]!r}")
        queue = self.routes.get(route, [])
        if not queue:
            raise AssertionError(f"script for route {route!r} is exhausted")
        self.seen.append(route)
        self.prompts.append((route, "\n".join(str(m.content) for m in messages[1:])))
        self.systems.append((route, system))
        msg = AIMessage(
            content=queue.pop(0),
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        raise NotImplementedError


def new_model(**routes: list[str]) -> RoutedChatModel:
    return RoutedChatModel(routes=dict(routes), seen=[], prompts=[], systems=[])


def plan_reply(*steps: tuple[str, str, list[str]]) -> str:
    """JSON plan with one hypothesis; steps are (id, description, depends_on)."""
    body = {
        "hypotheses": [{"id": "h1", "statement": "Orders are concentrated in a few statuses"}],
        "steps": [
            {
                "id": sid,
                "hypothesis_id": "h1",
                "description": desc,
                "tool_hint": "run_sql",
                "intent": "aggregate",
                "depends_on": deps,
                "expected_evidence": "a clear ranking",
            }
            for sid, desc, deps in steps
        ],
    }
    return "```json\n" + json.dumps(body) + "\n```"


def sql_reply(sql: str, rationale: str = "Counts orders per status.") -> str:
    return f"```sql\n{sql}\n```\nRationale: {rationale}"
