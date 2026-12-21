"""Plug the investigator into the orchestrator's Execute phase.

Single-agent mode (ADA-384) is exactly this: one invocation of the compiled subgraph from the
Execute node. The multi-agent version later fans out N invocations with ``Send`` and joins their
results; the subgraph and its ``InvestigatorResult`` do not change.
"""

from __future__ import annotations

from collections.abc import Callable

from dataworker.investigator.graph import Investigator
from dataworker.investigator.state import NO_FINDING_CAVEAT, InvestigatorResult, StopReason
from dataworker.orchestrator.nodes import Node
from dataworker.orchestrator.state import GraphState, NodeResult

TaskBuilder = Callable[[GraphState], str]
_MAX_CLAIMS_SHOWN = 20


def default_task(state: GraphState) -> str:
    lines = [f"Objective: {state.objective}"]
    if state.clarification_answer:
        lines.append(f"User clarification: {state.clarification_answer}")
    if state.plan_step_ids:
        lines.append("Plan steps assigned to you: " + ", ".join(state.plan_step_ids))
    if state.findings:
        lines.append("Findings recorded so far (do not repeat them, build on them):")
        lines += [f"- {f.claim}" for f in state.findings[-_MAX_CLAIMS_SHOWN:]]
    lines.append("Investigate, record findings with evidence, then give a short final answer.")
    return "\n".join(lines)


def to_node_result(state: GraphState, result: InvestigatorResult) -> NodeResult:
    """Findings flow into ``GraphState.findings``; planned steps count as done when the
    investigator recorded something, even if it then hit a budget / step / stuck stop (the stop is
    kept as a caveat in `errors`; the verifier decides what is good). Only a step with no
    finding at all is not done."""
    errors: list[str] = []
    if result.stop_reason is StopReason.NO_FINDING:
        errors.append(NO_FINDING_CAVEAT)  # one clear reason: not "stopped early" plus "no findings"
    elif not result.stop_reason.completed:
        detail = f" - {result.stuck_caveat}" if result.stuck_caveat else ""
        errors.append(f"investigator stopped early: {result.stop_reason.value}{detail}")
    if not result.findings and result.stop_reason is not StopReason.NO_FINDING:
        errors.append("investigator recorded no findings")
    done = (
        [s for s in state.plan_step_ids if s not in state.done_step_ids] if result.findings else []
    )
    return NodeResult(
        findings=result.findings,
        done_step_ids=done,
        tokens_used=result.tokens_used,
        errors=errors,
    )


def make_execute_node(
    investigator: Investigator,
    *,
    run_id: str,
    task_builder: TaskBuilder = default_task,
) -> Node:
    """An ``OrchestratorNodes.execute`` node. Build one per run (it carries the run id, which the
    orchestrator's state does not). Cancellation is raised from inside the subgraph at its next
    node boundary and propagates out of this node as ``RunCancelled``."""

    def execute(state: GraphState, /) -> NodeResult:
        # budget.steps is unique per orchestrator step, stable if the same step is replayed.
        result = investigator.run(task_builder(state), run_id=run_id, invocation=state.budget.steps)
        return to_node_result(state, result)

    return execute
