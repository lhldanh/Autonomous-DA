"""Clarification, verification, the audited report and numeric findings through the REAL
pipeline (scripted chat model, in-memory sqlite): see docs/pipeline.md."""

from __future__ import annotations

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from dataworker.db.models import EventType
from dataworker.planning import StepStatus
from dataworker.text2sql.semantic import default_layer
from dataworker.verification import LlmCritic
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import new_model, plan_reply, sql_reply

COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AVG_SQL = "SELECT status, ROUND(AVG(amount), 2) AS avg_amount FROM orders GROUP BY status"
EMPTY_SQL = "SELECT status, COUNT(*) AS n FROM orders WHERE status = 'lost' GROUP BY status"
ONE_STEP = plan_reply(("s1", "Count orders per status", []))
T12 = "What was the total revenue in 2017?"


def events(pipe, kind: EventType, node: str):
    return [e for e in pipe.sink.list_events(RUN_ID) if e.event_type is kind and e.node == node]


def verified_events(pipe):
    return [
        e
        for e in events(pipe, EventType.TOOL_RESULT, "verify")
        if e.payload.get("kind") == "verified"
    ]


# -- (a) the report quotes the figures -------------------------------------------------------
def test_findings_and_report_quote_the_numbers(make_pipeline):
    model = new_model(
        plan=[plan_reply(("s1", "Count orders", []), ("s2", "Average amount per status", []))],
        generate=[sql_reply(COUNT_SQL), sql_reply(AVG_SQL)],
    )
    pipe = make_pipeline(model)

    result = pipe.run("Which statuses are most common and what do they cost?")

    assert result.status == "succeeded"
    claims = [f.claim for f in pipe.state().findings]
    assert "3 rows [status, n]: (delivered, 3); (shipped, 1); (canceled, 1)" in claims[0]
    assert "(delivered, 133.33)" in claims[1] and "(canceled, 10)" in claims[1]
    assert all(len(c) <= 300 for c in claims)

    report = result.report or ""
    findings = report.split("## Findings")[1].split("## Hypotheses")[0]
    assert "(delivered, 3)" in findings and "(delivered, 133.33)" in findings
    assert "Key results:" in findings and "| status | avg_amount |" in findings
    assert "| delivered | 133.33 |" in findings
    # a figure in the findings traces to a stored result; the Run section says how well
    assert "claim coverage: " in report and "Not traced" not in report
    assert "LLM latency, plan: 1 call(s)" in report and "LLM latency, text2sql: 2 call(s)" in report


def test_large_numbers_are_formatted_and_still_trace_to_the_data(make_pipeline):
    sql = "SELECT SUM(amount) * 12345.678 AS big, COUNT(*) AS n FROM orders"
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(sql)])
    pipe = make_pipeline(model)

    result = pipe.run("How big is the total?")

    report = result.report or ""
    assert "big=5,623,456.33" in report
    assert "n=5" in report and "Not traced" not in report


def test_unsupported_figures_become_caveats(make_pipeline):
    from dataworker.investigator.ledger import Finding
    from dataworker.pipeline.report import audit_claims
    from dataworker.verification import FindingEvidence, load_artifacts

    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model)
    pipe.run("Which statuses are most common?")
    (aid,) = pipe.plan_repo.get_current(RUN_ID).steps[0].artifact_ids  # type: ignore[union-attr]
    finding = Finding(
        id=aid,
        run_id=RUN_ID,
        claim="Count orders per status: 3 rows",
        evidence_artifact_ids=[aid],
        confidence="medium",
        agent="t",
        phase="execute",
    )
    arts, _ = load_artifacts(pipe.artifact_store, [aid])
    evidence = [FindingEvidence(finding, arts)]

    good = "## Findings\n\n1. Delivered orders number 3.\n"
    bad = "## Findings\n\n1. Orders grew by 4242 percent.\n"
    assert audit_claims(good, evidence) == (
        [],
        "claim coverage: 1/1 quantitative statements trace to a stored result (100%)",
    )
    caveats, coverage = audit_claims(bad, evidence)
    assert "4242" in caveats[0] and "Orders grew" in caveats[0]
    assert coverage is not None and coverage.startswith("claim coverage: 0/1")


# -- clarification through the pipeline ------------------------------------------------------
def test_clarification_pauses_then_answer_reaches_planner_and_sql_prompts(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model, semantic=default_layer(), clarification=True)

    paused = pipe.run("What is the revenue per status?")

    assert paused.status == "paused" and paused.report is None
    assert "q1:" in (paused.question or "") and "revenue_incl_freight" in (paused.question or "")
    assert model.seen == []  # nothing ran past the question

    done = pipe.answer("revenue_incl_freight")

    assert done.status == "succeeded"
    prompts = dict.fromkeys(r for r, _ in model.prompts)
    assert list(prompts) == ["plan", "generate"]
    for route, text in model.prompts:
        assert "revenue = revenue_incl_freight" in text, route  # the Clarifications block
        assert "SUM(oi.price + oi.freight_value)" in text, route  # the pinned definition
    report = done.report or ""
    assert "Clarified with the user: revenue = revenue_incl_freight" in report
    assert "is ambiguous" not in report  # the flow replaced the generic caveat


def test_non_interactive_applies_the_layer_default_t12(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model, semantic=default_layer(), clarification=True, interactive=False)

    result = pipe.run(T12)

    assert result.status == "succeeded"  # never paused
    assert "revenue = revenue_incl_freight (assumed default)" in model.prompts[0][1]
    assert "SUM(oi.price + oi.freight_value)" in model.prompts[1][1]
    assert "Assumed revenue = revenue_incl_freight because the question was not answered." in (
        result.report or ""
    )


def test_non_interactive_default_is_configurable(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(
        model,
        semantic=default_layer(),
        clarification=True,
        interactive=False,
        clarify_defaults={"revenue": "payment_value"},
    )

    result = pipe.run(T12)

    assert "Assumed revenue = payment_value" in (result.report or "")
    assert "SUM(op.payment_value)" in model.prompts[1][1]


def test_clarification_is_off_by_default(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model, semantic=default_layer())

    result = pipe.run(T12)

    assert result.status == "succeeded" and "'revenue' is ambiguous" in (result.report or "")
    assert not [e for e in pipe.sink.list_events(RUN_ID) if e.node == "clarify"]


# -- verification ----------------------------------------------------------------------------
def test_rejected_finding_reruns_the_step_with_the_reason(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(EMPTY_SQL), sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model)

    result = pipe.run("Which statuses are most common?")

    assert result.status == "succeeded" and model.seen == ["plan", "generate", "generate"]
    second = model.prompts[2][1]
    assert "rejected by verification" in second and "row_count" in second
    verdicts = [e.payload["verdict"] for e in verified_events(pipe)]
    assert verdicts == ["retry_execute", "pass"]
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None and tree.steps[0].status is StepStatus.DONE
    report = result.report or ""
    assert "(delivered, 3)" in report  # the second, good result is what the report shows
    assert "first result was rejected by verification" in report


def test_rejection_with_nothing_to_rerun_replans(make_pipeline):
    # the critic refutes the only finding -> REPLAN (not a re-run): the planner is called again
    critic_model = FakeListChatModel(
        responses=[
            json.dumps({"verdict": "unsupported", "reasons": ["wrong grain"]}),
            json.dumps({"verdict": "supported", "reasons": ["matches the question"]}),
        ]
    )
    model = new_model(
        plan=[ONE_STEP, plan_reply(("s1", "Count orders by status again", []))],
        generate=[sql_reply(COUNT_SQL), sql_reply(COUNT_SQL + " LIMIT 10")],
    )
    pipe = make_pipeline(model, critic=LlmCritic(critic_model))

    result = pipe.run("Which statuses are most common?")

    assert model.seen == ["plan", "generate", "plan", "generate"]
    revisions = pipe.plan_repo.list_revisions(RUN_ID)
    assert [r.rev for r in revisions] == [1, 2]
    saved = [
        e.payload for e in events(pipe, EventType.TOOL_RESULT, "plan") if "replan" in e.payload
    ]
    assert saved[0]["replan"]["trigger"] == "finding_rejected"
    assert "wrong grain" in model.prompts[2][1]  # the planner is told why
    assert result.status == "succeeded"
    assert "(delivered, 3)" in (result.report or "")


def test_critic_is_off_by_default(make_pipeline):
    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model)

    pipe.run("Which statuses are most common?")

    (verified,) = verified_events(pipe)
    assert verified.payload["critic"] is False and verified.payload["verdict"] == "pass"


# -- accuracy regressions (docs/pipeline-failure-analysis.md) -------------------------------------
def test_sql_and_planner_prompts_see_the_whole_small_schema_not_a_pruned_slice(make_pipeline):
    """t16/t26/t39: the linker pruned customers/sellers and customer_unique_id/order_status away,
    so the planner declared the question unanswerable. A narrow step must still see them."""
    from dataworker.text2sql import SchemaLinker

    model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    pipe = make_pipeline(model, linker=SchemaLinker.for_olist())

    result = pipe.run("Which categories sold most to customers in SP from sellers outside SP?")

    assert result.status == "succeeded"
    for route, text in model.prompts:
        assert "customers.customer_id" in text or "CREATE TABLE customers" in text, route
        assert "customer_unique_id" in text, route
        assert "CREATE TABLE sellers" in text and "seller_state" in text, route
        assert "order_status" in text, route
