from __future__ import annotations

import pytest

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink, RunCancelled
from dataworker.orchestrator import (
    BudgetConfig,
    BudgetReason,
    FindingRef,
    GraphState,
    NodeResult,
    Phase,
    Verdict,
    build_graph,
    get_graph_state,
    resume_input,
)
from dataworker.runs import memory_checkpointer

from .conftest import CONFIG, RUN, Recorder, run

HAPPY = ["understand", "explore", "plan", "execute", "verify", "report", "reflect"]


def test_happy_path_to_report():
    rec = Recorder(execute=lambda s: NodeResult(findings=[FindingRef(id="f1", claim="Q4 fell 8%")]))
    _, st = run(rec)
    assert rec.calls == HAPPY
    assert st.report_kind == "full" and st.report is not None and "Q4 fell 8%" in st.report
    assert st.budget.steps == 7 and st.budget_exhausted is None
    assert st.completed_phases[-1] is Phase.REFLECT


def test_clarify_loop_pauses_then_resumes_at_understand():
    def understand(s: GraphState) -> NodeResult:
        asking = s.clarification_answer is None
        return NodeResult(
            needs_clarification=asking,
            clarification_question="Which revenue metric and period?" if asking else None,
        )

    rec = Recorder(understand=understand)
    graph = build_graph(rec.nodes(), None, memory_checkpointer())
    out = graph.invoke({"objective": "revenue?"}, CONFIG)
    assert rec.calls == ["understand", "clarify"]
    assert out["__interrupt__"][0].value == {"question": "Which revenue metric and period?"}
    assert graph.get_state(CONFIG).next == ("await_clarification",)

    graph.invoke(resume_input("net revenue, Q4"), CONFIG)
    assert rec.calls == ["understand", "clarify", "understand", *HAPPY[1:]]
    st = get_graph_state(graph, RUN)
    assert st.clarification_answer == "net revenue, Q4" and st.clarification_rounds == 1
    assert st.report_kind == "full"


def test_clarification_rounds_are_bounded():
    rec = Recorder(understand=lambda s: NodeResult(needs_clarification=True))
    graph = build_graph(rec.nodes(), BudgetConfig(max_clarifications=1), memory_checkpointer())
    graph.invoke({"objective": "x"}, CONFIG)
    graph.invoke(resume_input("still vague"), CONFIG)
    assert rec.calls.count("understand") == 2  # second ask is skipped; proceeds to explore
    assert rec.calls[-1] == "reflect" and "explore" in rec.calls


def test_verify_replans_then_passes():
    verdicts = iter([Verdict.REPLAN, Verdict.RETRY_EXECUTE, Verdict.PASS])
    rec = Recorder(verify=lambda s: NodeResult(verdict=next(verdicts)))
    _, st = run(rec)
    assert rec.calls == [
        "understand", "explore", "plan", "execute", "verify",
        "plan", "execute", "verify", "execute", "verify", "report", "reflect",
    ]  # fmt: skip
    assert st.budget.retries_by_phase == {"plan": 1, "execute": 1}
    assert st.report_kind == "full"


def test_verify_retry_is_bounded_then_partial():
    rec = Recorder(verify=lambda s: NodeResult(verdict=Verdict.REPLAN))
    _, st = run(rec, BudgetConfig(max_retries_per_phase=2, max_retries_total=10))
    assert rec.calls.count("plan") == 3 and rec.calls.count("verify") == 3
    assert rec.calls[-2:] == ["partial", "reflect"] and "report" not in rec.calls
    assert st.budget_exhausted is BudgetReason.RETRIES and st.report_kind == "partial"


def test_step_budget_exhaustion_routes_to_partial_with_findings():
    rec = Recorder(
        explore=lambda s: NodeResult(
            findings=[FindingRef(id="f1", claim="orders up")], plan_step_ids=["s1", "s2"]
        )
    )
    _, st = run(rec, BudgetConfig(max_steps=3))
    assert rec.calls == ["understand", "explore", "plan", "partial", "reflect"]
    assert st.budget_exhausted is BudgetReason.STEPS
    assert st.report is not None
    assert "orders up" in st.report and "s1, s2" in st.report and "step budget" in st.report
    assert "execute" in st.report  # listed under phases never completed


def test_token_and_time_budgets_exhaust():
    rec = Recorder(plan=lambda s: NodeResult(tokens_used=1_000))
    _, st = run(rec, BudgetConfig(max_tokens=500))
    assert st.budget_exhausted is BudgetReason.TOKENS and rec.calls[-2:] == ["partial", "reflect"]

    t = [0.0]

    def clock() -> float:
        t[0] += 5.0  # every node "takes" 5s (read at start and end)
        return t[0]

    rec = Recorder()
    _, st = run(rec, BudgetConfig(max_seconds=12), clock=clock)
    assert st.budget_exhausted is BudgetReason.TIME and rec.calls[-2:] == ["partial", "reflect"]


def test_partial_is_reported_even_when_budget_already_gone():
    rec = Recorder()
    _, st = run(rec, BudgetConfig(max_steps=1))
    assert rec.calls == ["understand", "partial", "reflect"]
    assert st.report_kind == "partial"


def test_bad_node_output_is_rejected():
    rec = Recorder(plan=lambda s: {"tool_result": [1] * 10})  # type: ignore[arg-type, return-value]
    graph = build_graph(rec.nodes(), None, memory_checkpointer())
    with pytest.raises(Exception, match="tool_result"):
        graph.invoke({"objective": "x"}, CONFIG)


def test_events_emitted_and_cancel_stops_at_next_node():
    sink = InMemoryEventSink()
    cancelled = False

    def execute(s: GraphState) -> NodeResult:
        nonlocal cancelled
        cancelled = True  # e.g. RunManager.request_cancel arrives mid-node
        return NodeResult()

    rec = Recorder(execute=execute)
    graph = build_graph(
        rec.nodes(), None, memory_checkpointer(), sink=sink, cancel_check=lambda rid: cancelled
    )
    with pytest.raises(RunCancelled):
        graph.invoke({"objective": "x"}, CONFIG)
    assert rec.calls == ["understand", "explore", "plan", "execute"]  # verify never ran
    starts = [e.node for e in sink.list_events(RUN) if e.event_type is EventType.NODE_START]
    ends = [e.node for e in sink.list_events(RUN) if e.event_type is EventType.NODE_END]
    assert starts == ends == ["understand", "explore", "plan", "execute"]


def test_resume_from_checkpoint_continues_at_right_phase():
    sink = InMemoryEventSink()
    boom = {"on": True}

    def verify(s: GraphState) -> NodeResult:
        if boom["on"]:
            raise RuntimeError("worker died")
        return NodeResult(verdict=Verdict.PASS)

    rec = Recorder(verify=verify)
    graph = build_graph(rec.nodes(), None, memory_checkpointer(), sink=sink)
    with pytest.raises(RuntimeError):
        graph.invoke({"objective": "x"}, CONFIG)
    assert graph.get_state(CONFIG).next == ("verify",)
    assert get_graph_state(graph, RUN).budget.steps == 4

    boom["on"] = False
    graph.invoke(None, CONFIG)
    # Earlier phases were not re-run: only the failed node (second verify call) and the rest.
    assert rec.calls == [
        "understand", "explore", "plan", "execute", "verify", "verify", "report", "reflect",
    ]  # fmt: skip
    assert get_graph_state(graph, RUN).report_kind == "full"
    assert any(e.event_type is EventType.ERROR for e in sink.list_events(RUN))
