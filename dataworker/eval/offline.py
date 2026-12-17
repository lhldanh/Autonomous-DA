"""Offline stand-ins for the single-vs-fan-out comparison (ADA-202): no database, no LLM.

* `SimConnector`: the demo sqlite `orders` table with an optional per-query latency (the slow part
  of a real Spark/JDBC query) and a lock around the shared sqlite connection.
* `SimModel`: a stateless, thread-safe chat model with an optional per-call latency. It plays
  every role of the pipeline from the prompt alone: the planner (the plan of the case whose
  objective it is given), Text-to-SQL (the SQL of the step it is asked about) and the investigator
  (execute_sql, then record_finding, then a final answer). Statelessness matters: parallel
  investigators share one instance and must not depend on call order.
* `OFFLINE_CASES`: three gold-style tasks, each a plan of independent steps whose LAST step is
  the one the answer is taken from (as the pipeline solver does). Two steps of a case run the
  same SQL on purpose, which is what the shared cache is for.

Everything here is a fake: numbers say nothing about a real model, only about the pipeline's
concurrency and bookkeeping.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict, PrivateAttr

from dataworker.api.demo_fake import SampleConnector
from dataworker.connectors import QueryResult, TableInfo, TableProfile
from dataworker.eval.tasks import (
    DatasetRef,
    Evidence,
    GoldTask,
    ScalarAnswer,
    TableAnswer,
)


class SimConnector(SampleConnector):
    """`SampleConnector` with a query latency, a statement log and a lock (sqlite connections
    are not safe to share without one)."""

    def __init__(self, *, query_latency_s: float = 0.0) -> None:
        super().__init__()
        self.query_latency_s = query_latency_s
        self.sqls: list[str] = []
        self._lock = threading.RLock()  # re-entrant: sample_data calls execute_query

    def describe_table(self, name: str) -> TableInfo:
        with self._lock:
            return super().describe_table(name)

    def profile_data(self, name: str) -> TableProfile:
        with self._lock:
            return super().profile_data(name)

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        with self._lock:
            self.sqls.append(sql)
        if self.query_latency_s:
            time.sleep(self.query_latency_s)  # outside the lock: slow queries overlap
        with self._lock:
            return super().execute_query(
                sql, max_rows=max_rows, timeout_s=timeout_s, query_id=query_id
            )


@dataclass(frozen=True)
class OfflineCase:
    task: GoldTask
    steps: tuple[tuple[str, str], ...]  # (description, sql); the last one is the answer


_COUNT = "SELECT COUNT(*) AS n FROM orders"
_RAW_CASES: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "offline_status_mix",
        "Which order statuses are most common?",
        (
            ("Count all orders", _COUNT),
            ("Count the total number of orders placed", _COUNT),
            (
                "Total order amount per status",
                "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders "
                "GROUP BY status ORDER BY status",
            ),
            (
                "Count orders per status",
                "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY status",
            ),
        ),
    ),
    (
        "offline_customer_spend",
        "How does spending differ between customers?",
        (
            (
                "Count distinct customers",
                "SELECT COUNT(DISTINCT customer_id) AS customers FROM orders",
            ),
            ("Average order amount", "SELECT ROUND(AVG(amount), 2) AS avg_amount FROM orders"),
            (
                "Orders per month",
                "SELECT substr(created_at, 1, 7) AS month, COUNT(*) AS n FROM orders "
                "GROUP BY substr(created_at, 1, 7) ORDER BY month",
            ),
            (
                "Total spend per customer",
                "SELECT customer_id, ROUND(SUM(amount), 2) AS spend FROM orders "
                "GROUP BY customer_id ORDER BY customer_id",
            ),
        ),
    ),
    (
        "offline_delivery_rate",
        "Is the share of delivered orders healthy?",
        (
            (
                "Count delivered orders",
                "SELECT COUNT(*) AS delivered FROM orders WHERE status = 'delivered'",
            ),
            (
                "Count canceled orders",
                "SELECT COUNT(*) AS canceled FROM orders WHERE status = 'canceled'",
            ),
            ("Count all orders for the denominator", _COUNT),
            (
                "Share of delivered orders in percent",
                "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'delivered' THEN 1 ELSE 0 END) "
                "/ COUNT(*), 1) AS delivered_pct FROM orders",
            ),
        ),
    ),
)


def _gold(task_id: str, question: str, sql: str) -> GoldTask:
    conn = SimConnector()
    try:
        res = conn.execute_query(sql)
    finally:
        conn.close()
    cols = [c.name for c in res.columns]
    answer: ScalarAnswer | TableAnswer
    if len(cols) == 1 and len(res.rows) == 1:
        answer = ScalarAnswer(value=res.rows[0][0])
    else:
        answer = TableAnswer(columns=cols, rows=[list(r) for r in res.rows])
    return GoldTask.model_validate(
        {
            "id": task_id,
            "question": question,
            "categories": ["aggregate"],
            "difficulty": "easy",
            "dataset": DatasetRef(counts_sha256="offline").model_dump(),
            "reference_sql": sql,
            "expected_answer": answer.model_dump(),
            "comparison": {"abs_tol": 0.01},
            "expected_evidence": Evidence(
                tables=["orders"], columns=["orders.status"]
            ).model_dump(),
        }
    )


OFFLINE_CASES: tuple[OfflineCase, ...] = tuple(
    OfflineCase(_gold(tid, q, steps[-1][1]), steps) for tid, q, steps in _RAW_CASES
)


def offline_tasks() -> list[GoldTask]:
    return [c.task for c in OFFLINE_CASES]


def _plan_json(case: OfflineCase) -> str:
    body = {
        "hypotheses": [
            {"id": "h1", "statement": f"The answer to '{case.task.question}' is in orders"}
        ],
        "steps": [
            {
                "id": f"s{i}",
                "hypothesis_id": "h1",
                "description": desc,
                "tool_hint": "run_sql",
                "intent": "aggregate",
                "depends_on": [],
                "expected_evidence": "a small result table",
            }
            for i, (desc, _sql) in enumerate(case.steps, 1)
        ],
    }
    return "```json\n" + json.dumps(body) + "\n```"


def _text(msg: BaseMessage) -> str:
    c = msg.content
    return c if isinstance(c, str) else json.dumps(c)


class SimModel(BaseChatModel):
    """Plays planner, Text-to-SQL and investigator for `OFFLINE_CASES`. See the module doc."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cases: tuple[OfflineCase, ...] = OFFLINE_CASES
    latency_s: float = 0.0  # simulated provider latency of every call
    # Descriptions of steps whose investigator crashes (a provider error) on its first
    # `fail_times` model calls, for failure tests.
    fail_steps: tuple[str, ...] = ()
    fail_times: int = 1
    _failed: dict[str, int] = PrivateAttr(default_factory=dict)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    # observations for tests: calls per role, concurrent calls now / at most, prompts, bound tools
    _calls: dict[str, int] = PrivateAttr(default_factory=dict)
    _inflight: int = PrivateAttr(default=0)
    _max_inflight: int = PrivateAttr(default=0)
    _prompts: list[tuple[str, str]] = PrivateAttr(default_factory=list)
    _bound: list[list[str]] = PrivateAttr(default_factory=list)

    KEYS: ClassVar[dict[str, str]] = {
        "plan": "planner of an autonomous data analyst",
        "generate": "expert data analyst who writes Spark SQL",
        "investigate": "investigator of an autonomous data analyst",
    }

    @property
    def _llm_type(self) -> str:
        return "sim-offline"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        with self._lock:
            self._bound.append(sorted(getattr(t, "name", str(t)) for t in tools))
        return self.bind()  # a RunnableBinding, as ManagedChatModel.bind_tools expects

    # -- observations ---------------------------------------------------------------------
    def calls(self, role: str | None = None) -> int:
        with self._lock:
            return sum(self._calls.values()) if role is None else self._calls.get(role, 0)

    @property
    def max_concurrent_calls(self) -> int:
        with self._lock:
            return self._max_inflight

    def prompts(self, role: str) -> list[str]:
        with self._lock:
            return [text for r, text in self._prompts if r == role]

    @property
    def bound_tools(self) -> list[list[str]]:
        with self._lock:
            return list(self._bound)

    # -- lookup -------------------------------------------------------------------------
    def _step_sql(self, text: str) -> tuple[str, str] | None:
        # The earliest mention wins: the question comes first, "findings so far" (which quote
        # other steps) after it. Longest first, so a description that contains another one wins.
        pairs = [s for c in self.cases for s in c.steps]
        hits = [(text.find(d), -len(d), d, sql) for d, sql in pairs if d in text]
        if not hits:
            return None
        _, _, desc, sql = min(hits)
        return desc, sql

    # -- roles --------------------------------------------------------------------------
    def _plan(self, messages: list[BaseMessage]) -> str:
        text = "\n".join(_text(m) for m in messages[1:])
        for case in self.cases:
            if case.task.question in text:
                return _plan_json(case)
        raise RuntimeError("the offline model has no plan for this objective")

    def _generate_sql(self, messages: list[BaseMessage]) -> str:
        found = self._step_sql("\n".join(_text(m) for m in messages[1:]))
        if found is None:
            raise RuntimeError("the offline model has no SQL for this step")
        desc, sql = found
        return f"```sql\n{sql}\n```\nRationale: {desc}."

    def _investigate(self, messages: list[BaseMessage]) -> AIMessage:
        brief = next(
            (
                _text(m)
                for m in messages[1:]
                if isinstance(m, HumanMessage) and not m.additional_kwargs.get("pinned")
            ),
            "",
        )
        found = self._step_sql(brief)
        if found is None:
            raise RuntimeError("the offline model has no SQL for this brief")
        desc, sql = found
        if desc in self.fail_steps:
            with self._lock:
                n = self._failed.get(desc, 0)
                self._failed[desc] = n + 1
            if n < self.fail_times:
                raise RuntimeError(f"simulated provider failure for {desc!r}")
        tools = [m for m in messages if isinstance(m, ToolMessage)]
        if not tools:
            return _call("execute_sql", {"sql": sql, "purpose": f"{desc}."}, "c1")
        last = tools[-1]
        if last.name == "execute_sql" and last.status != "error":
            data = json.loads(str(last.content))["data"]
            head = "; ".join(", ".join(str(v) for v in row) for row in data["head"][:5])
            claim = f"{desc}: {head}"[:300]
            return _call(
                "record_finding",
                {
                    "claim": claim,
                    "evidence_artifact_ids": [data["artifact_id"]],
                    "confidence": "medium",
                },
                "c2",
            )
        return AIMessage(content=f"Finished: {desc}.")

    # -- chat model ---------------------------------------------------------------------
    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        system = _text(messages[0])
        role = next((r for r, key in self.KEYS.items() if key in system), None)
        with self._lock:
            self._calls[role or "?"] = self._calls.get(role or "?", 0) + 1
            self._prompts.append((role or "?", "\n".join(_text(m) for m in messages[1:])))
            self._inflight += 1
            self._max_inflight = max(self._max_inflight, self._inflight)
        try:
            return self._reply(role, system, messages)
        finally:
            with self._lock:
                self._inflight -= 1

    def _reply(self, role: str | None, system: str, messages: list[BaseMessage]) -> ChatResult:
        if self.latency_s:
            time.sleep(self.latency_s)
        if role == "plan":
            msg = AIMessage(content=self._plan(messages))
        elif role == "generate":
            msg = AIMessage(content=self._generate_sql(messages))
        elif role == "investigate":
            msg = self._investigate(messages)
        else:
            raise RuntimeError(f"the offline model has no role for: {system[:60]!r}")
        tin = sum(len(_text(m)) for m in messages) // 4 + 1
        tout = len(_text(msg)) // 4 + 1 + 20 * len(msg.tool_calls)
        msg = msg.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": tin,
                    "output_tokens": tout,
                    "total_tokens": tin + tout,
                }
            }
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


__all__ = [
    "OFFLINE_CASES",
    "OfflineCase",
    "SimConnector",
    "SimModel",
    "offline_tasks",
]
