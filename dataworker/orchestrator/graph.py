"""The LangGraph StateGraph. The ONLY module in the package that imports langgraph, so a
LangGraph upgrade (state/interrupt/Command APIs have moved between minors) touches one file.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from dataworker.events import EventSink, instrument_node
from dataworker.orchestrator.budget import BudgetConfig, BudgetTracker
from dataworker.orchestrator.nodes import Node, OrchestratorNodes
from dataworker.orchestrator.phases import START_PHASE, TRANSITIONS, Phase
from dataworker.orchestrator.routing import decide_next
from dataworker.orchestrator.serde import checkpoint_serde
from dataworker.orchestrator.state import (
    MAX_TEXT,
    GraphState,
    NodeResult,
    merge_findings,
)

AWAIT_CLARIFICATION = "await_clarification"
# Headroom over max_steps for the budget-exit tail (partial, reflect) and the pause node.
_RECURSION_HEADROOM = 10


def _step(
    phase: Phase, node: Node, tracker: BudgetTracker
) -> Callable[[GraphState], dict[str, Any]]:
    """Run an injected node, validate its result, charge the budget and choose the next phase.

    Doing all of that in one place means a node can neither skip accounting nor pick an edge
    that the transition table does not declare.
    """

    def step(state: GraphState) -> dict[str, Any]:
        started = tracker.now()
        raw = node(state)
        result = raw if isinstance(raw, NodeResult) else NodeResult.model_validate(raw)

        findings = merge_findings(state.findings, result.findings)
        done = list(dict.fromkeys([*state.done_step_ids, *result.done_step_ids]))
        plan = result.plan_step_ids if result.plan_step_ids is not None else state.plan_step_ids
        usage = tracker.record_step(state.budget, started_at=started, tokens=result.tokens_used)

        update: dict[str, Any] = {
            "phase": phase,
            "plan_step_ids": plan,
            "done_step_ids": done,
            "findings": findings,
            "budget": usage,
        }
        if phase is Phase.UNDERSTAND:  # re-evaluated on every pass so an answer clears the flag
            update["needs_clarification"] = result.needs_clarification
            update["clarification_question"] = result.clarification_question
        elif phase is Phase.EXECUTE and result.needs_clarification:  # the orchestrator's question
            update["needs_clarification"] = True
            update["clarification_question"] = result.clarification_question
        if phase is Phase.VERIFY:
            update["verdict"] = result.verdict
        if result.report is not None:
            update["report"] = result.report
            update["report_kind"] = {Phase.REPORT: "full", Phase.PARTIAL: "partial"}.get(phase)

        decision = decide_next(phase, state.model_copy(update=update), tracker)
        update.update(
            budget=decision.budget,
            next_phase=decision.next_phase,
            clarification_rounds=decision.clarification_rounds,
            budget_exhausted=decision.exhausted or state.budget_exhausted,
        )
        # Reducer channels take only the new items; the reducer does the merging.
        update["completed_phases"] = [phase]
        update["errors"] = result.errors
        return update

    return step


def _route(state: GraphState) -> str:
    if state.next_phase is None:
        raise RuntimeError("node finished without choosing a next phase")
    return state.next_phase.value


def _after_pause(state: GraphState) -> str:
    return Phase.EXECUTE.value if state.phase is Phase.EXECUTE else Phase.UNDERSTAND.value


def _make_await_clarification(
    payload: Callable[[GraphState], dict[str, Any]] | None,
) -> Callable[[GraphState], dict[str, Any]]:
    def await_clarification(state: GraphState) -> dict[str, Any]:
        return _await_clarification(state, payload)

    return await_clarification


def _await_clarification(
    state: GraphState, payload: Callable[[GraphState], dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Pause until the user answers. Deliberately NOT wrapped by `instrument_node`: interrupt()
    works by raising, which that wrapper would record as a node error. It is also untimed, so
    the user's thinking time is not charged to the wall-clock budget."""
    default: dict[str, Any] = {"question": state.clarification_question}
    if state.phase is Phase.EXECUTE:  # the orchestrator's question (resumes Execute)
        default["phase"] = Phase.EXECUTE.value
    answer = interrupt(payload(state) if payload else default)
    return {"clarification_answer": str(answer)[:MAX_TEXT], "needs_clarification": False}


def build_graph(
    nodes: OrchestratorNodes | None = None,
    budgets: BudgetConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    *,
    sink: EventSink | None = None,
    cancel_check: Callable[[str], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    clarification_payload: Callable[[GraphState], dict[str, Any]] | None = None,
) -> Any:
    """Compile the orchestrator.

    With a `sink`, every node emits node_start/node_end/error and `cancel_check` stops the run
    at the next node boundary (invoke with configurable.thread_id = run_id). Without a
    checkpointer an in-memory one is used, because the clarification pause needs one.
    `clarification_payload` builds the interrupt value (default: just the question text).
    """
    nodes = nodes or OrchestratorNodes()
    budgets = budgets or BudgetConfig()
    tracker = BudgetTracker(budgets, clock)

    g = StateGraph(GraphState)
    for phase in Phase:
        fn: Callable[..., Any] = _step(phase, getattr(nodes, phase.value), tracker)
        if sink is not None:
            fn = instrument_node(phase.value, fn, sink, cancel_check=cancel_check)
        # EXTENSION POINT (parallel investigators): a later ticket replaces the EXECUTE node with
        # a `Send` fan-out of investigator subgraphs plus a join. Single-agent mode stays this
        # same graph. Fan-out needs a reducer on `budget` (parallel writers); not needed yet.
        g.add_node(phase.value, fn)
    pause: Callable[..., Any] = _make_await_clarification(clarification_payload)
    g.add_node(AWAIT_CLARIFICATION, pause)

    g.add_edge(START, START_PHASE.value)
    for phase, targets in TRANSITIONS.items():
        if not targets:
            g.add_edge(phase.value, END)
            continue
        # CLARIFY -> UNDERSTAND and EXECUTE -> EXECUTE go through the pause node; the table
        # still sees one edge each.
        path_map: dict[Hashable, str] = {t.value: t.value for t in targets}
        if phase is Phase.CLARIFY:
            path_map[Phase.UNDERSTAND.value] = AWAIT_CLARIFICATION
        if phase is Phase.EXECUTE:
            path_map[Phase.EXECUTE.value] = AWAIT_CLARIFICATION
        g.add_conditional_edges(phase.value, _route, path_map)
    # The pause returns to the phase that asked (`state.phase` is the last node that ran).
    g.add_conditional_edges(
        AWAIT_CLARIFICATION,
        _after_pause,
        {Phase.UNDERSTAND.value: Phase.UNDERSTAND.value, Phase.EXECUTE.value: Phase.EXECUTE.value},
    )

    compiled = g.compile(checkpointer=checkpointer or InMemorySaver(serde=checkpoint_serde()))
    return compiled.with_config(recursion_limit=budgets.max_steps + _RECURSION_HEADROOM)


def resume_input(answer: str) -> Command[Any]:
    """Input that continues a run paused at Clarify: `graph.invoke(resume_input(a), config)`."""
    return Command(resume=answer)


def get_graph_state(graph: Any, run_id: str) -> GraphState:
    config: RunnableConfig = {"configurable": {"thread_id": run_id}}
    return GraphState.model_validate(graph.get_state(config).values)
