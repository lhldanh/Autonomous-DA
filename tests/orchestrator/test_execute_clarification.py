"""A question of the orchestrator agent during Execute: interactive runs pause the graph (after the
running investigators settle) and resume Execute with the answer; other runs record an assumption.
Offline: scripted orchestrator model, fake investigators, the in-memory checkpointer."""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.runnables import RunnableConfig

from dataworker.agents import InvestigatorBrief
from dataworker.clarify import (
    load_clarified_objective,
    pending_execute_question,
    record_execute_answer,
)
from dataworker.db.models import AgentStatus
from dataworker.investigator import InvestigatorResult
from dataworker.orchestrator import (
    BudgetConfig,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Phase,
    build_graph,
    get_graph_state,
    resume_input,
)
from dataworker.orchestrator.fanout import AgentContext, FanOut
from dataworker.planning import StepStatus
from dataworker.runs import memory_checkpointer
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, ok_runner, sid
from tests.orchestrator.test_orchestrator_agent import (
    call,
    fast,
    model_for,
    results_of,
    say,
    wire,
)

CONFIG: RunnableConfig = {"configurable": {"thread_id": RUN}}
QUESTION = "Does revenue mean gross or net of refunds? I assume net."


def _graph(h: Harness, saver: Any, budgets: BudgetConfig | None = None) -> Any:
    nodes = h.fan.nodes(OrchestratorNodes())
    return build_graph(nodes, budgets, saver, sink=h.sink)


def _phases(graph: Any) -> list[str]:
    return [p.value for p in get_graph_state(graph, RUN).completed_phases]


def _ask_script() -> list[Any]:
    return [
        say(
            "s1 and s2 are independent, start both",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),
            call("spawn_investigation", {"step_id": "s2"}, "c2"),
        ),
        say(
            "this changes what s3 means",
            call("request_clarification", {"question": QUESTION}, "c3"),
        ),
        # never reached: the loop stops right after the question
        say("unreachable"),
    ]


def test_interactive_question_pauses_after_the_running_wave_and_resumes_execute() -> None:
    s2_running = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        calls.append(sid(brief))
        if sid(brief) == "s2":  # still running when the question is asked
            s2_running.set()
            assert release.wait(5)
        return finding_for(ctx, sid(brief))

    first = model_for(*_ask_script())
    h = Harness(("s1", "s2", "s3"), runner, config=fast(), deps={"s3": ["s1"]})
    h.fan.interactive = True
    wire(h, first)
    saver = memory_checkpointer()
    graph = _graph(h, saver)

    # The question arrives while s2 is running: let s2 finish a moment later, uncancelled.
    threading.Timer(0.3, release.set).start()
    graph.invoke({"objective": "why did revenue fall?"}, CONFIG)

    snap = graph.get_state(CONFIG)
    assert snap.next == ("await_clarification",)
    [interrupt] = [i for t in snap.tasks for i in t.interrupts]
    assert interrupt.value["question"] == QUESTION and interrupt.value["phase"] == "execute"
    state = get_graph_state(graph, RUN)
    assert state.phase is Phase.EXECUTE and state.needs_clarification
    assert sorted(state.done_step_ids) == ["s1", "s2"]  # the wave settled, nothing was cancelled
    assert h.step_status("s2") is StepStatus.DONE and h.step_status("s3") is StepStatus.PENDING
    assert {r.status for r in h.investigators()} == {AgentStatus.SUCCEEDED}
    assert len(first.script) == 1  # the model got no further turn after the question
    assert pending_execute_question(h.sink, RUN) == (1, QUESTION)
    assert (
        s2_running.is_set() and _phases(graph)[-1] == "execute" and "verify" not in _phases(graph)
    )

    # Resume in "another process": new FanOut and agent over the same stores, same checkpointer.
    second = model_for(
        say("with the answer, run s3", call("spawn_investigation", {"step_id": "s3"}, "c1")),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c2")),
        say("done"),
    )
    h.fan = FanOut(
        run_id=RUN,
        plans=h.plans,
        agents=h.agents,
        ledger=h.ledger,
        runner=runner,
        budgets=h.budgets,
        config=fast(),
        sink=h.sink,
        interactive=True,
    )
    wire(h, second)
    graph2 = _graph(h, saver)
    graph2.invoke(resume_input("net of refunds"), CONFIG)

    final = get_graph_state(graph2, RUN)
    assert final.report_kind == "full" and final.clarification_answer == "net of refunds"
    assert calls.count("s1") == calls.count("s2") == calls.count("s3") == 1  # nothing re-run
    assert _phases(graph2)[-5:] == ["execute", "execute", "verify", "report", "reflect"]
    assert _phases(graph2).count("execute") == 2 and final.clarification_rounds == 1
    assert sorted(final.done_step_ids) == ["s1", "s2", "s3"]
    # the answer is in the Clarifications section the orchestrator and the briefs see
    clarified = load_clarified_objective(h.sink, RUN)
    assert clarified is not None
    assert clarified.objective.endswith(f"Clarifications:\n- {QUESTION} -> net of refunds")
    assert any("net of refunds" in str(m.content) for m in second.seen[0])  # orchestrator context
    s3_brief = next(
        InvestigatorBrief.from_record(r.brief)
        for r in h.investigators()
        if InvestigatorBrief.from_record(r.brief).plan_step_ids == ["s3"]
    )
    assert "net of refunds" in s3_brief.question
    assert pending_execute_question(h.sink, RUN) is None


def test_non_interactive_run_records_the_assumption_and_continues() -> None:
    model = model_for(
        say("ambiguous", call("request_clarification", {"question": QUESTION}, "c1")),
        say("go on", call("spawn_investigation", {"step_id": "s1"}, "c2")),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c3")),
        say("done"),
    )
    h = Harness(("s1",), ok_runner, config=fast())
    assert h.fan.interactive is False
    wire(h, model)
    graph = _graph(h, memory_checkpointer())
    graph.invoke({"objective": "why did revenue fall?"}, CONFIG)

    state = get_graph_state(graph, RUN)
    assert state.report_kind == "full" and state.clarification_rounds == 0
    assert _phases(graph).count("execute") == 1  # no pause
    first_reply = results_of(model.seen[1])[0]["data"]
    assert first_reply["status"] == "deferred"
    clarified = load_clarified_objective(h.sink, RUN)
    assert clarified is not None
    assert any(QUESTION in a for a in clarified.assumptions)
    assert "Clarifications" not in clarified.objective  # nothing was answered
    assert h.fan.objective_for(GraphState(objective="o")) == "o"
    assert any("orchestrator question (unanswered)" in e for e in state.errors)


def test_interactive_run_with_a_port_answer_does_not_pause() -> None:
    model = model_for(
        say("ask", call("request_clarification", {"question": QUESTION}, "c1")),
        say("go", call("spawn_investigation", {"step_id": "s1"}, "c2")),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c3")),
        say("done"),
    )
    h = Harness(("s1",), ok_runner, config=fast())
    h.fan.interactive = True
    agent = wire(h, model)
    agent.clarification_port = lambda q: "net"
    graph = _graph(h, memory_checkpointer())
    graph.invoke({"objective": "why did revenue fall?"}, CONFIG)
    assert results_of(model.seen[1])[0]["data"]["status"] == "asked"
    assert _phases(graph).count("execute") == 1


def test_a_second_question_in_the_same_pass_is_refused_and_a_spawn_after_it_too() -> None:
    model = model_for(
        say(
            "ask twice and try to start something",
            call("request_clarification", {"question": QUESTION}, "c1"),
            call("request_clarification", {"question": QUESTION + " Again"}, "c2"),
            call("spawn_investigation", {"step_id": "s1"}, "c3"),
        ),
    )
    h = Harness(("s1",), ok_runner, config=fast())
    h.fan.interactive = True
    wire(h, model)
    result = h.fan.execute(h.state())
    assert result.needs_clarification and result.clarification_question == QUESTION
    assert result.done_step_ids == [] and h.step_status("s1") is StepStatus.PENDING
    assert not h.investigators()  # the refused spawn started nothing


def test_the_run_wide_clarification_limit_counts_rounds_already_used() -> None:
    model = model_for(
        say("ask", call("request_clarification", {"question": QUESTION}, "c1")), say("stop")
    )
    h = Harness(("s1",), ok_runner, config=fast(), budgets=BudgetConfig(max_clarifications=2))
    h.fan.interactive = True
    wire(h, model)
    result = h.fan.execute(h.state(clarification_rounds=2))  # Understand already asked twice
    assert not result.needs_clarification
    reply = results_of(model.seen[1])[0]
    assert reply["code"] == "budget_exceeded"


def test_two_answers_accumulate_in_one_clarifications_section() -> None:
    h = Harness(("s1",), ok_runner, config=fast())
    record_execute_answer(h.sink, RUN, 1, "Gross or net?", "net", "why did revenue fall?")
    clarified = record_execute_answer(h.sink, RUN, 2, "Which year?", "2017", "ignored")
    assert clarified.objective == (
        "why did revenue fall?\n\nClarifications:\n- Gross or net? -> net\n- Which year? -> 2017"
    )
    assert load_clarified_objective(h.sink, RUN) == clarified


def test_graph_routes_execute_through_the_pause_and_back() -> None:
    """Fake nodes only: the table edge, the pause node's return route and the rounds cap."""
    from tests.orchestrator.conftest import Recorder, run  # local: shares the fake-node recorder

    asked = {"n": 0}

    def execute(state: GraphState) -> NodeResult:
        asked["n"] += 1
        if asked["n"] == 1:
            return NodeResult(needs_clarification=True, clarification_question="which year?")
        return NodeResult()

    rec = Recorder(execute=execute)
    graph, state = run(rec)
    assert state.phase is Phase.EXECUTE and state.needs_clarification
    snap = graph.get_state({"configurable": {"thread_id": "run_test"}})
    assert snap.next == ("await_clarification",)
    graph.invoke(resume_input("2017"), {"configurable": {"thread_id": "run_test"}})
    final = get_graph_state(graph, "run_test")
    assert rec.calls == [
        "understand", "explore", "plan", "execute", "execute", "verify", "report", "reflect"
    ]  # fmt: skip
    assert final.clarification_answer == "2017" and not final.needs_clarification
    assert final.clarification_rounds == 1


def test_execute_question_beyond_the_round_cap_goes_on_to_verify() -> None:
    from tests.orchestrator.conftest import Recorder, run

    def execute(state: GraphState) -> NodeResult:
        return NodeResult(needs_clarification=True, clarification_question="again?")

    rec = Recorder(execute=execute)
    graph, _ = run(rec, BudgetConfig(max_clarifications=0))
    assert rec.calls == ["understand", "explore", "plan", "execute", "verify", "report", "reflect"]
    assert graph.get_state({"configurable": {"thread_id": "run_test"}}).next == ()
