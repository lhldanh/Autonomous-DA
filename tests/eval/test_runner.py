"""Runner, summary and naive solver with a fake connector and a scripted model (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors import (
    ColumnInfo,
    ConnectorError,
    ErrorKind,
    QueryResult,
    TableInfo,
)
from dataworker.eval.runner import Pricing, load_records, render_markdown, run_eval, summarize
from dataworker.eval.solvers import (
    DirectAnswer,
    NaiveText2SqlSolver,
    SolverOutput,
    extract_sql,
    render_schema,
)
from dataworker.eval.tasks import GoldTask, load_tasks
from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel, RetryPolicy
from tests.connectors.fake import FakeConnector
from tests.llm.conftest import ScriptedChatModel

TASKS = {t.id: t for t in load_tasks()}
COUNT_TASK = TASKS["t01_delivered_order_count"]
STATES_TASK = TASKS["t03_top_states_by_customers"]


class StubConnector(FakeConnector):
    """Maps normalised SQL text to canned results or errors; implements what the runner uses."""

    def __init__(self, results: dict[str, Any]) -> None:
        super().__init__()
        self.results = results
        self.executed: list[str] = []

    def list_tables(self) -> list[str]:
        return ["orders", "customers"]

    def describe_table(self, name: str) -> TableInfo:
        cols = [ColumnInfo(name="order_id", data_type="string")]
        return TableInfo(name=name, columns=cols)

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        self.executed.append(sql)
        res = self.results[sql]
        if isinstance(res, ConnectorError):
            raise res
        columns, rows = res
        return QueryResult(
            columns=[ColumnInfo(name=c, data_type="x") for c in columns],
            rows=rows,
            row_count=len(rows),
            truncated=False,
            elapsed_ms=1,
            query_id="q",
        )


class ScriptedSolver:
    name = "scripted"

    def __init__(self, outputs: list[SolverOutput]) -> None:
        self.outputs = outputs
        self.calls: list[tuple[str, str]] = []

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput:
        self.calls.append((task.id, run_id))
        out = self.outputs.pop(0)
        if isinstance(out.error, str) and out.error == "raise":
            raise RuntimeError("boom")
        return out


def test_extract_sql_variants() -> None:
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here:\n```\nWITH a AS (SELECT 1) SELECT * FROM a\n```\nok") == (
        "WITH a AS (SELECT 1) SELECT * FROM a"
    )
    assert extract_sql("select 1") == "select 1"
    assert extract_sql("I cannot do that") is None
    assert extract_sql("```sql\nDROP TABLE x\n```") is None


def test_run_eval_scores_dumps_and_summarises(tmp_path: Path) -> None:
    good = "SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'"
    conn = StubConnector(
        {
            good: (["n"], [[96478]]),
            "SELECT 1": (["n"], [[5]]),
            "SELECT bad": ConnectorError(ErrorKind.INVALID_QUERY, "cannot resolve bad"),
        }
    )
    solver = ScriptedSolver(
        [
            SolverOutput(sql=good, llm_calls=1, input_tokens=100, output_tokens=10),  # run 0 ok
            SolverOutput(sql="SELECT 1", llm_calls=1, input_tokens=100, output_tokens=10),  # wrong
            SolverOutput(sql="SELECT bad", llm_calls=1, input_tokens=100, output_tokens=10),
            SolverOutput(error="no_sql_found", raw_response="sorry"),
            SolverOutput(answer=DirectAnswer(columns=["n"], rows=[[96478]])),  # direct answer ok
            SolverOutput(error="raise"),  # crashing solver
        ]
    )
    dump = tmp_path / "r.jsonl"
    records = run_eval(
        [COUNT_TASK], solver, conn, runs=6, dump_path=dump, pricing=Pricing(1.0, 2.0)
    )
    assert [r.correct for r in records] == [True, False, False, False, True, False]
    assert records[2].error_kind == "invalid_query"
    assert records[3].error_kind == "no_sql_found"
    assert records[5].error_kind == "solver_exception"
    assert records[0].matched == "primary"
    assert records[0].cost_usd == pytest.approx(120 / 1_000_000)
    assert records[4].sql is None and records[4].correct
    # run ids are unique and carry task + run idx
    assert len({rid for _, rid in solver.calls}) == 6

    lines = [json.loads(line) for line in dump.read_text().splitlines()]
    assert len(lines) == 6 and lines[0]["task_id"] == COUNT_TASK.id
    assert load_records(dump)[1].reason.startswith("primary: value 5")

    meta: dict[str, Any] = {
        "solver": "scripted",
        "model": "fake",
        "model_versions_seen": [],
        "llm_settings": {},
        "connector": "stub",
        "dataset": {"name": "olist", "counts_sha256": "0" * 64},
        "task_set_sha256": "1" * 64,
        "date": "2026-01-01",
    }
    summary = summarize(records, [COUNT_TASK], meta)
    assert summary["execution_accuracy"] == pytest.approx(2 / 6, abs=1e-4)
    assert summary["per_task"][0]["passes"] == 2
    assert summary["tokens"]["input"] == 300
    assert summary["error_kinds"]["invalid_query"] == 1
    md = render_markdown(summary, "T")
    assert "33.3%" in md and COUNT_TASK.id in md


def test_alternative_interpretation_is_credited() -> None:
    task = TASKS["t12_total_revenue_2017"]
    alt = task.alternatives[0]
    assert alt.expected_answer is not None and alt.expected_answer.type == "scalar"
    value = alt.expected_answer.value
    conn = StubConnector({"SELECT x": (["r"], [[value]])})
    rec = run_eval([task], ScriptedSolver([SolverOutput(sql="SELECT x")]), conn, runs=1)[0]
    assert rec.correct and rec.matched == alt.label


def test_runs_must_be_positive() -> None:
    with pytest.raises(ValueError):
        run_eval([COUNT_TASK], ScriptedSolver([]), StubConnector({}), runs=0)


def test_naive_solver_prompts_schema_and_records_usage() -> None:
    conn = StubConnector({})
    schema = render_schema(conn)
    assert "CREATE TABLE orders (" in schema and "order_id string" in schema
    recorder = InMemoryUsageRecorder()
    script = ["```sql\nSELECT customer_state FROM customers\n```", RuntimeError("x")]
    model = ManagedChatModel(
        inner=ScriptedChatModel(script=script, calls=[]),
        recorder=recorder,
        model_name="fake-model",
        policy=RetryPolicy(max_attempts=1),
    )
    solver = NaiveText2SqlSolver(model, recorder, schema)
    out = solver.solve(STATES_TASK, run_id="r1")
    assert out.sql == "SELECT customer_state FROM customers"
    assert (out.llm_calls, out.input_tokens, out.output_tokens) == (1, 10, 5)
    msgs = solver.messages(STATES_TASK)
    assert STATES_TASK.question == msgs[1].content
    assert "CREATE TABLE customers" in str(msgs[0].content)
    assert recorder.totals("r1").calls == 1
    # an LLM failure becomes a failed run, not an exception
    bad = solver.solve(STATES_TASK, run_id="r2")
    assert bad.sql is None and bad.error and bad.error.startswith("llm_error")
