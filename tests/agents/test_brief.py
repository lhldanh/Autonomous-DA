"""Brief rendering and the budgeted investigator context, driven through the scripted model."""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from dataworker.agents import (
    AgentBudget,
    BriefContextBudget,
    InvestigatorBrief,
    MetricDefinition,
    build_investigator_context,
    render_brief,
    run_with_brief,
)
from dataworker.context import CharTokenCounter, ContextOverflow, Observation
from dataworker.investigator import Finding, InMemoryFindingsLedger
from dataworker.text2sql.linking import JoinHint, SchemaSlice, SliceColumn, SliceTable
from tests.investigator.conftest import RUN, Env, ai, script_model

COUNT = CharTokenCounter()


def _brief(**kw) -> InvestigatorBrief:
    base = {
        "question": "Did revenue drop in March because of fewer orders?",
        "hypothesis": "Order volume fell while basket size stayed flat",
        "hypothesis_id": "h1",
        "schema_slice_ids": ["orders", "customers"],
        "metric_definitions": [MetricDefinition(name="revenue", definition="sum(total) paid")],
        "constraints": ["Use calendar months", "Exclude test accounts"],
        "budget": AgentBudget(max_steps=6, max_tokens=20_000, max_sql_calls=4),
        "do_not": ["Do not look at refunds"],
        "plan_step_ids": ["s1", "s2"],
    }
    return InvestigatorBrief(**{**base, **kw})


def _schema() -> SchemaSlice:
    def table(name: str, score: float) -> SliceTable:
        return SliceTable(
            name=name,
            score=score,
            description=f"{name} table",
            columns=[SliceColumn(name="id", type="int"), SliceColumn(name="total", type="double")],
        )

    return SchemaSlice(
        tables=[table("orders", 2.0), table("customers", 1.0), table("payments", 0.5)],
        joins=[
            JoinHint(left="orders.id", right="customers.id"),
            JoinHint(left="orders.id", right="payments.id"),
        ],
    )


def _ledger(n: int = 3) -> InMemoryFindingsLedger:
    ledger = InMemoryFindingsLedger()
    for i in range(n):
        ledger.add(
            Finding(
                id=f"f-{i}",
                run_id=RUN,
                claim=f"Finding number {i} about orders",
                evidence_artifact_ids=[f"art-{i}"],
                caveat="sample only",
                confidence="medium",
                agent="investigator",
                phase="execute",
            )
        )
    return ledger


def test_render_is_compact_versioned_and_complete() -> None:
    text = render_brief(_brief())
    assert text.startswith("[brief investigator-brief-v1]")
    for part in (
        "Did revenue drop in March",
        "Hypothesis to test (h1)",
        "Plan steps: s1, s2",
        "revenue: sum(total) paid",
        "Relevant tables: orders, customers",
        "Exclude test accounts",
        "Expected output:",
        "steps: 6, tokens: 20000, sql calls: 4",
        "Do not look at refunds",
        "Do not invent numbers",  # standing rule
    ):
        assert part in text
    assert text == render_brief(_brief())  # deterministic
    minimal = render_brief(InvestigatorBrief(question="q"))
    assert "Metric definitions" not in minimal and "Constraints" not in minimal
    assert "Budget" not in minimal and "Hypothesis" not in minimal


def test_brief_is_bounded_and_roundtrips() -> None:
    b = _brief()
    assert InvestigatorBrief.from_record(b.to_record()) == b
    with pytest.raises(ValueError):
        InvestigatorBrief(question="x" * 601)
    with pytest.raises(ValueError):
        InvestigatorBrief(question="q", constraints=["c"] * 11)
    with pytest.raises(ValueError):
        InvestigatorBrief.model_validate({"question": "q", "unknown": 1})


def test_sub_budget_only_lowers_the_investigator_caps() -> None:
    cfg = _brief().investigator_config()
    assert (cfg.max_steps, cfg.max_tokens) == (6, 20_000)
    big = _brief(budget=AgentBudget(max_steps=500, max_tokens=10**9)).investigator_config()
    assert (big.max_steps, big.max_tokens) == (12, 60_000)  # defaults are the ceiling
    none = InvestigatorBrief(question="q").investigator_config()
    assert none.max_steps == 12


def test_sections_appear_in_order_within_budget() -> None:
    obs = [Observation(tool="execute_sql", artifact_ids=("art-9",), row_count=3, text="3 rows")]
    built = build_investigator_context(
        _brief(),
        _ledger(),
        [*obs, "raw tool text"],
        run_id=RUN,
        schema=_schema(),
        counter=COUNT,
    )
    [msg] = built.messages
    text = msg.content
    assert msg.role == "user"
    order = [
        text.index(x)
        for x in ("[brief", "## Schema slice", "## Findings so far", "## Recent tool results")
    ]
    assert order == sorted(order)
    assert "CREATE TABLE orders" in text and "CREATE TABLE customers" in text
    assert "payments" not in text  # not in the brief's slice ids
    assert "payments.id" not in text  # join to a table outside the slice is dropped
    assert "Finding number 2" in text and "art-2" in text
    assert "art-9" in text and "raw tool text" in text
    b = BriefContextBudget()
    rep = built.report
    assert rep.total_tokens <= b.total and not rep.dropped
    by = rep.tokens_by_section()
    assert by["brief"] <= b.brief and by["schema"] <= b.schema
    assert by["findings"] <= b.findings and by["tool_results"] <= b.tool_results


def test_small_budgets_compact_optional_sections_but_never_the_brief() -> None:
    ledger = _ledger(30)
    tools = [
        Observation(tool="execute_sql", text="x" * 500, artifact_ids=(f"a{i}",)) for i in range(8)
    ]
    budget = BriefContextBudget(total=900, brief=500, schema=150, findings=120, tool_results=120)
    built = build_investigator_context(
        _brief(), ledger, tools, run_id=RUN, schema=_schema(), budget=budget, counter=COUNT
    )
    rep = built.report
    assert rep.total_tokens <= 900
    by = rep.tokens_by_section()
    assert by["findings"] <= 120 and by["tool_results"] <= 120
    assert set(rep.compacted) | set(rep.dropped)  # something had to give
    text = built.messages[0].content
    assert render_brief(_brief()) in text  # the brief survives verbatim
    assert "Finding number 29" in text or "older findings" in text
    assert rep.to_event()["type"] == "context.built"


def test_a_brief_over_its_budget_is_a_loud_failure() -> None:
    with pytest.raises(ContextOverflow):
        build_investigator_context(
            _brief(), None, budget=BriefContextBudget(total=5_000, brief=20), counter=COUNT
        )
    with pytest.raises(ContextOverflow):
        build_investigator_context(
            _brief(), None, budget=BriefContextBudget(total=30, brief=1_000), counter=COUNT
        )


def test_missing_optional_inputs_are_skipped() -> None:
    built = build_investigator_context(InvestigatorBrief(question="q"))
    text = built.messages[0].content
    assert "## Findings so far" not in text and "## Schema slice" not in text
    assert built.report.total_tokens > 0


def test_investigator_receives_the_brief_through_the_scripted_model(env: Env) -> None:
    for f in _ledger(2).list(RUN):
        env.ledger.add(f)
    model = script_model(ai(text="nothing more to add"))
    inv = env.investigator(model, **{})
    brief = _brief()
    result = run_with_brief(
        inv,
        brief,
        run_id=RUN,
        ledger=env.ledger,
        tools=["earlier tool output"],
        schema=_schema(),
        agent_run_id="ar-1",
    )
    assert result.final_answer == "nothing more to add"
    [first] = model.seen
    assert first[0].type == "system"  # the investigator's own system prompt is unchanged
    human = [m for m in first if isinstance(m, HumanMessage)]
    assert len(human) == 1
    content = str(human[0].content)
    assert render_brief(brief) in content
    assert "CREATE TABLE orders" in content and "Finding number 1" in content
    assert "earlier tool output" in content
    assert all(e.agent_run_id == "ar-1" for e in env.sink.list_events(RUN))


def test_default_path_is_untouched(env: Env) -> None:
    model = script_model(ai(text="ok"))
    env.investigator(model).run("plain task", run_id=RUN)
    assert model.seen[0][1].content == "plain task"
