"""PipelineSolver through the REAL pipeline with scripted models and in-memory sqlite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors import ColumnInfo, QueryResult
from dataworker.eval.pipeline_solver import (
    PipelineSolver,
    TypeRecordingConnector,
    artifact_answer,
    extract_report_table,
)
from dataworker.eval.runner import run_eval, summarize
from dataworker.eval.tasks import load_tasks
from dataworker.execution import LocalArtifactStore, SafeExecutor
from dataworker.planning import Hypothesis, PlanStep, PlanTree, StepStatus
from dataworker.sql import SchemaCatalog
from dataworker.text2sql.semantic import default_layer
from tests.eval.test_runner import StubConnector
from tests.pipeline.fakes import RoutedChatModel, SqliteConnector, new_model, plan_reply, sql_reply

TASKS = {t.id: t for t in load_tasks()}
COUNT = TASKS["t01_delivered_order_count"]  # expects the scalar 96478
REVENUE = TASKS["t12_total_revenue_2017"]  # ambiguous; accepts several interpretations
ONE_STEP = plan_reply(("s1", "Count delivered orders", []))
TWO_STEPS = plan_reply(("s1", "Explore", []), ("s2", "Count delivered orders", ["s1"]))


def solver_for(
    models: list[RoutedChatModel], connector: Any = None, **kw: Any
) -> tuple[PipelineSolver, list[RoutedChatModel]]:
    queue = list(models)

    def builder(run_id: str):
        model = queue.pop(0)
        return lambda _caller: model

    return PipelineSolver(connector or SqliteConnector(), builder, **kw), models


def scalar_sql(value: Any, alias: str = "n") -> str:
    return f"SELECT {value} AS {alias}"


def test_artifact_answer_is_the_last_steps_table(tmp_path: Path) -> None:
    model = new_model(
        plan=[TWO_STEPS], generate=[sql_reply(scalar_sql(5)), sql_reply(scalar_sql(96478))]
    )
    solver, _ = solver_for([model], artifacts_dir=tmp_path)
    out = solver.solve(COUNT, run_id="r1")
    assert out.error is None and out.pipeline_status == "succeeded"
    assert out.answer is not None and out.answer.rows == [[96478]]  # not the first step's 5
    assert out.answer_source == "artifact" and out.steps == 2
    assert out.sql == "SELECT 96478 AS n" or "96478" in (out.sql or "")
    assert out.report and "## Caveats" in out.report
    assert out.evidence and "96,478" in out.evidence
    # usage comes from the event log: 1 plan + 2 text2sql calls at 20/10 tokens each
    assert (out.llm_calls, out.input_tokens, out.output_tokens) == (3, 60, 30)
    assert not out.clarified and out.assumptions == []


def test_runner_scores_the_pipeline_answer_with_the_comparator() -> None:
    models = [
        new_model(plan=[ONE_STEP], generate=[sql_reply(scalar_sql(96478))]),
        new_model(plan=[ONE_STEP], generate=[sql_reply(scalar_sql(7))]),
    ]
    solver, _ = solver_for(models)
    records = run_eval([COUNT], solver, StubConnector({}), runs=2)
    assert [r.correct for r in records] == [True, False]
    assert records[0].steps == 1 and records[0].answer_source == "artifact"
    assert records[0].llm_calls == 2 and records[0].pipeline_status == "succeeded"
    assert records[0].report and records[0].evidence
    s = summarize(records, [COUNT], {})
    assert s["pipeline"]["mean_steps"] == 1.0
    assert s["statistics"]["flaky_tasks"] == [COUNT.id]


def test_decimal_cells_are_restored_from_connector_types(tmp_path: Path) -> None:
    class DecimalConnector(SqliteConnector):
        def execute_query(self, sql: str, **kw: Any) -> QueryResult:
            res = super().execute_query(sql, **kw)
            return res.model_copy(
                update={
                    "columns": [ColumnInfo(name="n", data_type="decimal(18,2)")],
                    "rows": [[str(v) for v in row] for row in res.rows],
                }
            )

    store = LocalArtifactStore(tmp_path)
    proxy = TypeRecordingConnector(DecimalConnector())
    executor = SafeExecutor(proxy, SchemaCatalog.from_connector(proxy), store)
    done = executor.execute("SELECT 7 AS n")
    tree = PlanTree(
        hypotheses=[Hypothesis(id="h1", statement="x")],
        steps=[
            PlanStep(
                id="s1",
                hypothesis_id="h1",
                description="d",
                status=StepStatus.DONE,
                artifact_ids=[done.artifact_id],
            )
        ],
    )
    # the artifact holds the decimal as text; the recorded connector type restores the number
    assert store.read_table(done.artifact_id)["n"].to_list() == ["7"]
    typed = artifact_answer(tree, store, proxy.column_types)
    assert typed is not None and typed.rows == [[7.0]]
    # without type information a string stays a string (never guessed from its look)
    untyped = artifact_answer(tree, store, {})
    assert untyped is not None and untyped.rows == [["7"]]


def test_report_source_reads_the_last_markdown_table() -> None:
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(scalar_sql(96478))])
    solver, _ = solver_for([model], answer_source="report")
    out = solver.solve(COUNT, run_id="r4")
    assert out.answer_source == "report"
    assert out.answer is not None and out.answer.columns == ["n"] and out.answer.rows == [[96478]]


def test_extract_report_table_parsing() -> None:
    md = (
        "text\n\n| a | b |\n|---|---|\n| x | 1 |\n\nmore\n\n"
        "| name | share |\n| :--- | ---: |\n| foo | 1,234.5 |\n| bar | None |\n| baz | 12% |\n\nend"
    )
    cols, rows = extract_report_table(md) or ([], [])
    assert cols == ["name", "share"]
    assert rows == [["foo", 1234.5], ["bar", None], ["baz", 12]]
    assert extract_report_table("no tables here | but a pipe") is None


def test_clarification_is_assumed_not_asked_and_counted_separately() -> None:
    value = REVENUE.alternatives[0].expected_answer.value  # type: ignore[union-attr]
    kw = {"pipeline_kwargs": {"semantic": default_layer()}}
    plan = plan_reply(("s1", "Total revenue 2017", []))
    solver, _ = solver_for(
        [new_model(plan=[plan], generate=[sql_reply(scalar_sql(value, "revenue"))])], **kw
    )
    out = solver.solve(REVENUE, run_id="r5")
    assert out.pipeline_status == "succeeded" and out.clarified
    assert out.assumptions and "revenue" in out.assumptions[0].lower()
    assert out.answer is not None and out.answer.rows == [[value]]

    solver, _ = solver_for(
        [new_model(plan=[plan], generate=[sql_reply(scalar_sql(value, "revenue"))])], **kw
    )
    records = run_eval([REVENUE], solver, StubConnector({}), runs=1)
    assert records[0].correct and records[0].clarified
    s = summarize(records, [REVENUE], {})
    c = s["clarification"]
    assert c["clarified_runs"] == 1 and c["correct_runs"] == 1 and c["clarified_and_correct"] == 1
    assert list(c["assumed_defaults"]) == records[0].assumptions


def test_clarification_ask_mode_pauses_and_is_clarified_but_not_correct() -> None:
    solver, _ = solver_for(
        [new_model(plan=[ONE_STEP], generate=[])],
        clarification="ask",
        pipeline_kwargs={"semantic": default_layer()},
    )
    out = solver.solve(REVENUE, run_id="r6")
    assert out.pipeline_status == "paused" and out.clarified and out.answer is None
    assert out.error and out.error.startswith("clarification_pending")
    rec = run_eval(
        [REVENUE], solver_for([new_model()], clarification="ask")[0], StubConnector({}), runs=1
    )[0]
    assert not rec.correct


def test_unambiguous_question_is_not_clarified() -> None:
    solver, _ = solver_for(
        [new_model(plan=[ONE_STEP], generate=[sql_reply(scalar_sql(96478))])],
        pipeline_kwargs={"semantic": default_layer()},
    )
    out = solver.solve(COUNT, run_id="r7")
    assert not out.clarified and out.assumptions == []


def test_pipeline_failures_become_failed_runs() -> None:
    class Boom(RoutedChatModel):
        def _generate(self, *a: Any, **k: Any):  # type: ignore[no-untyped-def]
            raise RuntimeError("model down")

    solver, _ = solver_for([Boom(routes={}, seen=[], prompts=[])])
    out = solver.solve(COUNT, run_id="r8")
    assert out.answer is None and out.error
    assert out.error.split(":")[0] in {"pipeline_error", "no_result_table"}
    # a factory that raises is caught too
    bad = PipelineSolver(SqliteConnector(), lambda run_id: 1 / 0)  # type: ignore[arg-type,return-value]
    out = bad.solve(COUNT, run_id="r9")
    assert out.error and out.error.startswith("pipeline_error")


def test_type_recorder_delegates_and_does_not_close_the_shared_connector() -> None:
    inner = SqliteConnector()
    proxy = TypeRecordingConnector(inner)
    res = proxy.execute_query("SELECT order_id, amount FROM orders LIMIT 1")
    assert res.row_count == 1
    assert proxy.column_types["SELECT order_id, amount FROM orders LIMIT 1"] == ["bigint", "double"]
    assert proxy.list_tables() == ["orders"]
    proxy.close()
    assert inner.execute_query("SELECT 1").row_count == 1


def test_models_and_connector_are_injected_no_global_state() -> None:
    with pytest.raises(TypeError):
        PipelineSolver()  # type: ignore[call-arg]
