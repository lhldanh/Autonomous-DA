"""Node protocols and default passthrough nodes.

Nodes are plain callables `GraphState -> NodeResult`. Later tickets plug in the real ones (LLM
planner, investigator subgraph, verifier) without touching the graph; tests plug in fakes.
Nodes never write state directly: they return a closed `NodeResult` that the graph validates and
merges, which is what keeps tool output out of the checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from dataworker.orchestrator.report import build_final_report, build_partial_report
from dataworker.orchestrator.state import GraphState, NodeResult, Verdict


class Node(Protocol):
    def __call__(self, state: GraphState, /) -> NodeResult: ...


def noop(state: GraphState, /) -> NodeResult:
    return NodeResult()


def pass_verify(state: GraphState, /) -> NodeResult:
    return NodeResult(verdict=Verdict.PASS)


def default_report(state: GraphState, /) -> NodeResult:
    return NodeResult(report=build_final_report(state))


def default_partial(state: GraphState, /) -> NodeResult:
    return NodeResult(report=build_partial_report(state, state.budget_exhausted))


@dataclass(frozen=True)
class OrchestratorNodes:
    understand: Node = noop
    clarify: Node = noop  # runs before the pause; the user's answer is merged in afterwards
    explore: Node = noop
    plan: Node = noop
    execute: Node = noop
    verify: Node = field(default=pass_verify)
    report: Node = default_report
    partial: Node = default_partial
    reflect: Node = noop


__all__ = ["Node", "OrchestratorNodes"]
