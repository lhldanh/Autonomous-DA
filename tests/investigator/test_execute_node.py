from __future__ import annotations

from typing import Any

import pytest

from dataworker.db.models import EventType
from dataworker.events import RunCancelled
from dataworker.investigator import StopReason, make_execute_node
from dataworker.orchestrator import (
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Phase,
    Verdict,
    build_graph,
    get_graph_state,
)
from dataworker.runs import memory_checkpointer
from tests.investigator.conftest import (
    RUN,
    SQL_ARGS,
    Env,
    ai,
    call,
    cite_last_artifact,
    script_model,
)

CONFIG: Any = {"configurable": {"thread_id": RUN}}


def _good_run() -> list[Any]:
    return [
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(text="Done."),
    ]


def _plan(state: GraphState) -> NodeResult:
    return NodeResult(plan_step_ids=["s1", "s2"])


def test_execute_node_returns_findings_done_steps_and_tokens(env: Env) -> None:
    inv = env.investigator(script_model(*_good_run()))
    node = make_execute_node(inv, run_id=RUN)
    state = GraphState(objective="why?", plan_step_ids=["s1", "s2"], done_step_ids=["s1"])
    result = node(state)
    assert isinstance(result, NodeResult)
    assert [f.claim for f in result.findings] == ["Orders are all present in the table."]
    assert result.done_step_ids == ["s2"]  # only the planned steps not already done
    assert result.tokens_used == 3 * 15 and result.errors == []


@pytest.mark.parametrize(
    ("script", "kw", "reason"),
    [
        ([ai(text="no idea")], {}, "without recording a finding"),
        ([ai(call("list_tables", {}, "c1"))] * 2, {"max_steps": 2}, StopReason.STEP_CAP.value),
    ],
)
def test_incomplete_investigation_reports_errors_and_no_done_steps(
    env: Env, script: list[Any], kw: dict[str, Any], reason: str
) -> None:
    node = make_execute_node(env.investigator(script_model(*script), **kw), run_id=RUN)
    result = node(GraphState(objective="why?", plan_step_ids=["s1"]))
    assert result.done_step_ids == [] and any(reason in e for e in result.errors)


def test_plugs_into_the_orchestrator_graph_end_to_end(env: Env) -> None:
    """Single-agent mode: the same subgraph, invoked once by the Execute node."""
    model = script_model(*_good_run())
    nodes = OrchestratorNodes(
        plan=_plan, execute=make_execute_node(env.investigator(model), run_id=RUN)
    )
    graph = build_graph(nodes, checkpointer=memory_checkpointer(), sink=env.sink)
    graph.invoke({"objective": "why did revenue drop?"}, CONFIG)

    state = get_graph_state(graph, RUN)
    assert state.phase is Phase.REFLECT and state.report_kind == "full"
    assert [f.claim for f in state.findings] == ["Orders are all present in the table."]
    assert state.done_step_ids == ["s1", "s2"]
    assert state.budget.tokens == 45
    assert "Orders are all present" in (state.report or "")
    [stored] = env.ledger.list(RUN)
    assert stored.id == state.findings[0].id

    events = env.sink.list_events(RUN)
    assert [e.node for e in events if e.event_type is EventType.NODE_START][:5] == [
        "understand", "explore", "plan", "execute", "investigator.model",
    ]  # fmt: skip
    assert sum(e.event_type is EventType.LLM_CALL for e in events) == 3
    assert not any(e.event_type is EventType.ERROR for e in events)


def test_a_second_execute_pass_is_not_deduplicated_against_the_first(env: Env) -> None:
    model = script_model(
        ai(call("list_tables", {}, "r1")),
        ai(text="first pass, nothing recorded"),
        *_good_run(),
    )
    verdicts = iter([Verdict.RETRY_EXECUTE, Verdict.PASS])
    nodes = OrchestratorNodes(
        plan=_plan,
        execute=make_execute_node(env.investigator(model), run_id=RUN),
        verify=lambda s: NodeResult(verdict=next(verdicts)),
    )
    graph = build_graph(nodes, checkpointer=memory_checkpointer(), sink=env.sink)
    graph.invoke({"objective": "why?"}, CONFIG)

    state = get_graph_state(graph, RUN)
    assert state.completed_phases.count(Phase.EXECUTE) == 2
    assert len(state.findings) == 1 and state.budget.tokens == 5 * 15
    llm_events = [e for e in env.sink.list_events(RUN) if e.event_type is EventType.LLM_CALL]
    assert len(llm_events) == 5  # every model call of both passes was recorded


def test_cancel_during_the_investigation_stops_the_whole_run(env: Env) -> None:
    flag = {"on": False}
    model = script_model(
        ai(call("list_tables", {}, "c1")),
        ai(call("list_tables", {}, "c2")),
        on_call=lambda n: flag.update(on=n == 2),
    )
    inv = env.investigator(model, cancel_check=lambda run_id: flag["on"])
    nodes = OrchestratorNodes(plan=_plan, execute=make_execute_node(inv, run_id=RUN))
    graph = build_graph(nodes, sink=env.sink, cancel_check=lambda run_id: flag["on"])
    with pytest.raises(RunCancelled):
        graph.invoke({"objective": "why?"}, CONFIG)
    assert len(model.seen) == 2
    errors = [e for e in env.sink.list_events(RUN) if e.event_type is EventType.ERROR]
    assert errors and errors[-1].node == "execute"  # recorded at the outer node too
