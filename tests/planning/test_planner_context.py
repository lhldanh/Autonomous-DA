"""The planner prompt through the Context Builder: byte-compatible by default."""

from __future__ import annotations

import pytest
from langchain_core.messages import SystemMessage

from dataworker.context import ContextBudgets
from dataworker.context.tokens import CharTokenCounter
from dataworker.db.models import EventType
from dataworker.events.sink import InMemoryEventSink
from dataworker.orchestrator.state import FindingRef, GraphState
from dataworker.planning import InMemoryPlanRepository, StepStatus, mark_step
from dataworker.planning.context import build_planner_context, planner_messages
from dataworker.planning.node import make_plan_node
from dataworker.planning.planner import Planner
from dataworker.planning.prompts import build_messages
from tests.planning.helpers import draft_json, small_tree
from tests.planning.test_planner import model

CASES = {
    "minimal": dict(objective="o", metrics_text="", schema_slice="", findings=[]),
    "full": dict(
        objective="why did revenue fall?",
        metrics_text="revenue = sum(price)",
        schema_slice="orders(a, b)\nitems(c)",
        findings=[FindingRef(id="f1", claim="Q2 revenue fell 12%")],
        memory_text="<memory>\nuse COUNT(DISTINCT)\n</memory>",
        replan_reason="Trigger: hypothesis_refuted.",
    ),
    "capped": dict(
        objective="o" * 50_000,
        metrics_text="m" * 50_000,
        schema_slice="s" * 50_000,
        findings=[FindingRef(id=f"f{i}", claim="c") for i in range(100)],
        replan_reason="r" * 50_000,
    ),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("replan", [False, True])
def test_default_budgets_give_the_legacy_prompt_byte_for_byte(name: str, replan: bool) -> None:
    kw = dict(CASES[name])
    previous = mark_step(small_tree(), "s3", StepStatus.RUNNING) if replan else None
    args = dict(previous=previous, max_steps=12, max_hypotheses=8)
    legacy = build_messages(**{"replan_reason": None, **kw, **args})
    built = build_planner_context(**{"replan_reason": None, **kw, **args})
    new = planner_messages(built)
    assert [(type(m), m.content) for m in new] == [(type(m), m.content) for m in legacy]
    assert built.report.compacted == () and built.report.dropped == ()


def test_each_section_follows_its_own_budget() -> None:
    built = build_planner_context(
        **{**CASES["full"], "schema_slice": "s" * 2_000},
        previous=None,
        max_steps=5,
        max_hypotheses=2,
        budgets=ContextBudgets(schema=100, objective=2_000),
        counter=CharTokenCounter(1.0),
    )
    by = {s.name: s for s in built.report.sections}
    assert by["schema"].tokens <= 100 and by["schema"].status == "compacted"
    assert by["objective"].status == "kept"
    user = built.messages[1].content
    assert "<schema_slice>" in user and "</schema_slice>" in user  # tags survive the elision
    assert "chars elided" in user


def test_findings_shrink_oldest_first_under_a_tight_budget() -> None:
    findings = [FindingRef(id=f"f{i}", claim="claim " + "z" * 100) for i in range(10)]
    built = build_planner_context(
        objective="o",
        metrics_text="",
        schema_slice="",
        findings=findings,
        previous=None,
        replan_reason=None,
        max_steps=5,
        max_hypotheses=2,
        budgets=ContextBudgets(findings=300),
        counter=CharTokenCounter(1.0),
    )
    section = next(s for s in built.report.sections if s.name == "findings")
    assert section.tokens <= 300 and section.status == "compacted"
    assert "f9:" in built.messages[1].content  # the newest finding is kept
    assert "older findings omitted" in built.messages[1].content


def test_system_prompt_is_a_system_message_and_isolation_applies() -> None:
    built = build_planner_context(
        objective="o",
        metrics_text="",
        schema_slice="",
        findings=[],
        previous=None,
        replan_reason=None,
        max_steps=3,
        max_hypotheses=2,
    )
    assert isinstance(planner_messages(built)[0], SystemMessage)
    assert built.agent == "planner" and built.excluded == ()


def test_plan_node_emits_context_built_with_section_usage() -> None:
    repo = InMemoryPlanRepository()
    sink = InMemoryEventSink()
    planner = Planner(model(draft_json(2)), budgets=ContextBudgets(objective=1_500))
    node = make_plan_node(planner, repo, run_id="r1", schema_slice="orders(a)", sink=sink)
    node(GraphState(objective="why?"))
    events = [e for e in sink.list_events("r1") if e.payload.get("kind") == "context_built"]
    [ev] = events
    assert ev.event_type is EventType.TOOL_RESULT and ev.payload["agent"] == "planner"
    names = {s["name"] for s in ev.payload["sections"]}
    assert {"system_rules", "objective", "schema", "instruction"} <= names
    assert ev.payload["total_tokens"] > 0 and ev.payload["compacted"] == []
