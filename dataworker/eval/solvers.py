"""Pluggable solvers: question in, SQL (or a direct answer) out."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from langchain_core.messages import HumanMessage, SystemMessage

from dataworker.connectors import Connector
from dataworker.eval.tasks import GoldTask
from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel


@dataclass(slots=True)
class DirectAnswer:
    """A solver that does not produce SQL can return the result set itself."""

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False  # the producer capped the rows; the comparator then fails the run


@dataclass(slots=True)
class SolverOutput:
    sql: str | None = None
    answer: DirectAnswer | None = None
    raw_response: str | None = None
    error: str | None = None  # the solver itself failed (e.g. LLM error, no SQL found)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_versions: list[str] = field(default_factory=list)
    # Optional, filled by richer solvers (the full pipeline); all default to "not applicable".
    report: str | None = None  # final free-text report (input of the optional LLM judge)
    evidence: str | None = None  # markdown of the table the answer was taken from
    steps: int | None = None  # plan steps executed
    clarified: bool = False  # a clarification was asked (or, non-interactive, would have been)
    assumptions: list[str] = field(default_factory=list)  # defaults assumed instead of asking
    answer_source: str | None = None  # "artifact" | "report"
    pipeline_status: str | None = None  # succeeded | partial | paused | error


@runtime_checkable
class Solver(Protocol):
    name: str

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput: ...


_FENCE = re.compile(r"```(?:sql|spark|spark-sql)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """First fenced block, else the whole reply if it looks like a query; no trailing ';'."""
    m = _FENCE.search(text)
    candidate = (m.group(1) if m else text).strip()
    candidate = candidate.rstrip(";").strip()
    if not re.match(r"^(with|select)\b", candidate, re.IGNORECASE):
        return None
    return candidate


def render_schema(connector: Connector) -> str:
    """Whole schema as compact DDL, exactly as the connector registers the tables."""
    lines: list[str] = []
    for table in connector.list_tables():
        info = connector.describe_table(table)
        cols = ",\n".join(f"  {c.name} {c.data_type}" for c in info.columns)
        lines.append(f"CREATE TABLE {table} (\n{cols}\n);")
    return "\n\n".join(lines)


SYSTEM_PROMPT = (
    "You are a data analyst who writes Spark SQL. Answer the user's question with exactly one "
    "read-only SELECT query (a WITH clause is allowed) over the tables below. Use the table "
    "names exactly as written, without a schema prefix. Reply with only the query in a "
    "```sql code block."
)


class NaiveText2SqlSolver:
    """Baseline: whole schema in the prompt, one LLM call, take the SQL as is."""

    name = "naive"

    def __init__(
        self,
        model: ManagedChatModel,
        recorder: InMemoryUsageRecorder,
        schema_ddl: str,
    ) -> None:
        self._model = model
        self._recorder = recorder  # must be the recorder the model was built with
        self._schema = schema_ddl

    def messages(self, task: GoldTask) -> list[Any]:
        return [
            SystemMessage(content=f"{SYSTEM_PROMPT}\n\nSchema:\n{self._schema}"),
            HumanMessage(content=task.question),
        ]

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput:
        model = self._model.attributed(run_id=run_id, caller="naive_text2sql")
        out = SolverOutput()
        try:
            reply = model.invoke(self.messages(task))
        except Exception as exc:
            out.error = f"llm_error: {type(exc).__name__}: {exc}"[:500]
            self._fill_usage(out, run_id)
            return out
        self._fill_usage(out, run_id)
        text = reply.content if isinstance(reply.content, str) else str(reply.content)
        out.raw_response = text
        version = (reply.response_metadata or {}).get("model_name")
        if version:
            out.model_versions.append(str(version))
        out.sql = extract_sql(text)
        if out.sql is None:
            out.error = "no_sql_found"
        return out

    def _fill_usage(self, out: SolverOutput, run_id: str) -> None:
        totals = self._recorder.totals(run_id)
        out.llm_calls = totals.calls
        out.input_tokens = totals.input_tokens
        out.output_tokens = totals.output_tokens
