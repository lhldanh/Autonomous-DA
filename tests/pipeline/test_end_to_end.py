"""objective -> report through the REAL graph, planner, repair loop and executor.

Only the chat model (scripted) and the connector (in-memory sqlite) are fakes: no network,
no Spark, no Docker.
"""

from __future__ import annotations

from dataworker.db.models import EventType
from dataworker.orchestrator import BudgetConfig
from dataworker.planning import StepStatus
from dataworker.text2sql.semantic import default_layer
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import new_model, plan_reply, sql_reply

OBJECTIVE = "Which order statuses are most common and what do they bring in?"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
TWO_STEPS = plan_reply(
    ("s1", "Count orders per status", []),
    ("s2", "Total order amount per status", ["s1"]),
)


def types(pipe, kind: EventType, node: str | None = None):
    return [
        e
        for e in pipe.sink.list_events(RUN_ID)
        if e.event_type is kind and (node is None or e.node == node)
    ]


def test_objective_to_report(make_pipeline, connector):
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    pipe = make_pipeline(model)

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded" and result.report_kind == "full"
    assert model.seen == ["plan", "generate", "generate"]  # no repair needed

    # every phase ran through the instrumented graph, in order
    starts = [e.node for e in types(pipe, EventType.NODE_START)]
    assert starts == ["understand", "explore", "plan", "execute", "verify", "report", "reflect"]
    assert len(types(pipe, EventType.NODE_END)) == len(starts)

    # both queries went through the executor and were recorded as tool events
    calls = types(pipe, EventType.TOOL_CALL, "execute")
    assert [c.payload["tool"] for c in calls] == ["run_sql", "run_sql"]
    assert [c.payload["step_id"] for c in calls] == ["r1.s1", "r1.s2"]
    results = [e for e in types(pipe, EventType.TOOL_RESULT, "execute")]
    assert [r.payload["status"] for r in results] == ["ok", "ok"]
    assert results[0].payload["rows"] == 3 and results[0].payload["columns"] == ["status", "n"]
    assert results[0].duration_ms is not None
    assert len(types(pipe, EventType.LLM_CALL)) == 3  # plan + two text2sql calls

    # the plan tree is finished and points at the artifacts
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None
    assert [s.status for s in tree.steps] == [StepStatus.DONE, StepStatus.DONE]

    # the report cites the SQL that actually ran, and the data it returned
    report = result.report or ""
    assert connector.sqls and len(connector.sqls) == 2
    for sql in connector.sqls:
        assert sql in report
    assert "```sql" in report and "## Caveats" in report
    assert "delivered" in report and "| status | n |" in report
    assert "language model" in report  # the verification caveat is always stated

    # the report is also recorded as an event (used by export-fixture)
    final = [
        e
        for e in types(pipe, EventType.TOOL_RESULT, "pipeline")
        if e.payload["kind"] == "final_report"
    ]
    assert len(final) == 1 and final[0].payload["markdown"] == report


def test_repair_loop_fixes_bad_sql_and_report_cites_the_fix(make_pipeline, connector):
    bad = "SELECT status, COUNT(*) AS n FROM orders WHERE state = 'x' GROUP BY status"
    model = new_model(
        plan=[plan_reply(("s1", "Count orders per status", []))],
        generate=[sql_reply(bad)],
        repair=[sql_reply(COUNT_SQL)],
    )
    pipe = make_pipeline(model)

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded"
    assert model.seen == ["plan", "generate", "repair"]
    outcomes = [e.payload["status"] for e in types(pipe, EventType.TOOL_RESULT, "execute")]
    assert outcomes == ["error", "ok"]
    attempts = [
        e.payload
        for e in types(pipe, EventType.TOOL_RESULT, "repair")
        if e.payload["kind"] == "repair_attempt"
    ]
    assert [a["outcome"] for a in attempts] == ["failed", "success"]
    assert connector.sqls == [connector.sqls[0]]  # the bad statement never reached the database
    assert connector.sqls[0] in (result.report or "")
    assert "state" not in (result.report or "").split("## SQL used")[1].split("## Caveats")[0]


def test_failing_run_ends_in_a_partial_report(make_pipeline):
    unfixable = "SELECT nope FROM orders"
    model = new_model(
        plan=[plan_reply(("s1", "Count orders per status", []))],
        generate=[sql_reply(unfixable)],
        repair=[sql_reply("SELECT nada FROM orders"), sql_reply("SELECT zip FROM orders")],
    )
    pipe = make_pipeline(model, budgets=BudgetConfig(max_retries_total=0))

    result = pipe.run(OBJECTIVE)

    assert result.status == "partial" and result.report_kind == "partial"
    assert "incomplete" in (result.report or "") and "replan budget" in (result.report or "")
    assert "failed steps: r1.s1" in (result.report or "")
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None and tree.steps[0].status is StepStatus.FAILED
    assert [e.node for e in types(pipe, EventType.NODE_START)][-2:] == ["partial", "reflect"]
    assert types(pipe, EventType.ERROR) == []  # a failed step is data, not a node error


def test_replan_after_total_failure_then_success(make_pipeline):
    model = new_model(
        plan=[
            plan_reply(("s1", "Count orders", [])),
            plan_reply(("s1", "Count orders per status", [])),
        ],
        generate=[sql_reply("SELECT nope FROM orders"), sql_reply(COUNT_SQL)],
        repair=[sql_reply("SELECT nada FROM orders"), sql_reply("SELECT zip FROM orders")],
    )
    pipe = make_pipeline(model)

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded"
    revisions = pipe.plan_repo.list_revisions(RUN_ID)
    assert [r.rev for r in revisions] == [1, 2]
    assert pipe.plan_repo.get_current(RUN_ID).steps[0].id == "r2.s1"  # type: ignore[union-attr]
    assert COUNT_SQL.split(" ORDER")[0] in (result.report or "")
    replans = [
        e
        for e in types(pipe, EventType.TOOL_RESULT, "plan")
        if e.payload.get("kind") == "plan_saved"
    ]
    assert [e.payload["rev"] for e in replans] == [1, 2]
    assert replans[1].payload["replan"]["trigger"] == "step_failed"


def test_a_step_that_raises_does_not_crash_the_run(make_pipeline):
    model = new_model(
        plan=[plan_reply(("s1", "Count orders", []))], generate=[]
    )  # exhausted -> raises
    pipe = make_pipeline(model, budgets=BudgetConfig(max_retries_total=0))

    result = pipe.run(OBJECTIVE)

    assert result.status == "partial"
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None and tree.steps[0].status is StepStatus.FAILED


def test_ambiguous_metric_becomes_a_caveat_not_a_pause(make_pipeline):
    model = new_model(
        plan=[plan_reply(("s1", "Total amount per status", []))], generate=[sql_reply(AMOUNT_SQL)]
    )
    pipe = make_pipeline(model, semantic=default_layer())

    result = pipe.run("What is the revenue per status?")

    assert result.status == "succeeded"  # nothing asked: the clarify node is not wired
    assert "'revenue' is ambiguous" in (result.report or "")
    assert "clarify" not in [e.node for e in types(pipe, EventType.NODE_START)]


def test_injected_clarify_pauses_and_resumes(make_pipeline):
    from dataworker.orchestrator import GraphState, NodeResult

    def understand(state: GraphState, /) -> NodeResult:
        asked = state.clarification_answer is not None
        return NodeResult(needs_clarification=not asked, clarification_question="Which period?")

    def clarify(state: GraphState, /) -> NodeResult:
        return NodeResult()

    model = new_model(
        plan=[plan_reply(("s1", "Count orders per status", []))], generate=[sql_reply(COUNT_SQL)]
    )
    pipe = make_pipeline(model, understand=understand, clarify=clarify)

    paused = pipe.run(OBJECTIVE)
    assert paused.status == "paused" and paused.question == "Which period?"
    assert model.seen == []  # nothing ran past the question

    done = pipe.answer("2017")
    assert done.status == "succeeded" and COUNT_SQL.split(" ORDER")[0] in (done.report or "")
