from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dataworker.orchestrator import (
    BudgetConfig,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Phase,
    build_graph,
    get_graph_state,
)
from dataworker.runs import memory_checkpointer

RUN = "run_test"
CONFIG: Any = {"configurable": {"thread_id": RUN}}


class Recorder:
    """Fake nodes that log the order of phases and return scripted results."""

    def __init__(self, **scripts: Callable[[GraphState], NodeResult]) -> None:
        self.calls: list[str] = []
        self._scripts = scripts

    def node(self, phase: Phase) -> Callable[[GraphState], NodeResult]:
        def fn(state: GraphState, /) -> NodeResult:
            self.calls.append(phase.value)
            script = self._scripts.get(phase.value)
            return script(state) if script else NodeResult()

        return fn

    def nodes(self) -> OrchestratorNodes:
        from dataworker.orchestrator.nodes import default_report

        return OrchestratorNodes(
            understand=self.node(Phase.UNDERSTAND),
            clarify=self.node(Phase.CLARIFY),
            explore=self.node(Phase.EXPLORE),
            plan=self.node(Phase.PLAN),
            execute=self.node(Phase.EXECUTE),
            verify=self.node(Phase.VERIFY) if "verify" in self._scripts else self._verify_pass(),
            report=self._wrap(Phase.REPORT, default_report),
            partial=self._wrap(Phase.PARTIAL, None),
            reflect=self.node(Phase.REFLECT),
        )

    def _verify_pass(self) -> Callable[[GraphState], NodeResult]:
        from dataworker.orchestrator import Verdict

        def fn(state: GraphState, /) -> NodeResult:
            self.calls.append("verify")
            return NodeResult(verdict=Verdict.PASS)

        return fn

    def _wrap(self, phase: Phase, default: Any) -> Callable[[GraphState], NodeResult]:
        from dataworker.orchestrator.nodes import default_partial

        base = default or default_partial

        def fn(state: GraphState, /) -> NodeResult:
            self.calls.append(phase.value)
            return base(state)

        return fn


def run(rec: Recorder, budgets: BudgetConfig | None = None, **kw: Any) -> tuple[Any, GraphState]:
    graph = build_graph(rec.nodes(), budgets, memory_checkpointer(), **kw)
    graph.invoke({"objective": "why did revenue drop?"}, CONFIG)
    return graph, get_graph_state(graph, RUN)
