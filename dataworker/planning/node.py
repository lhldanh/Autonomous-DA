"""Adapter that plugs the Planner into `OrchestratorNodes.plan`.

The node is `GraphState -> NodeResult`. The state carries no run id, so it is bound here. The
plan tree itself goes to the repository; the node hands back only the new step ids. A
`PlanningError` is not caught: with no plan there is nothing to execute, so the run fails loudly
(RunManager marks it failed and it can be resumed).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import replace

from dataworker.context.events import emit_context_built
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.orchestrator.state import GraphState, NodeResult, Verdict
from dataworker.planning.critique import format_issue_lines, replan_duplicates
from dataworker.planning.planner import Planner, PlannerInput, PlanResult
from dataworker.planning.replan import (
    EVENT_KIND_PLAN_SAVED,
    PLAN_NODE,
    ReplanDecision,
    ReplanTrigger,
    replan_event_payload,
    to_planner_input,
)
from dataworker.planning.repository import PlanRepository

Text = str | Callable[[GraphState], str]
ReplanProvider = Callable[[GraphState], ReplanDecision | None]


def _resolve(value: Text, state: GraphState) -> str:
    return value(state) if callable(value) else value


def make_plan_node(
    planner: Planner,
    repo: PlanRepository,
    *,
    run_id: str,
    metrics_text: Text = "",
    schema_slice: Text = "",
    replan_provider: ReplanProvider | None = None,
    sink: EventSink | None = None,
) -> Callable[[GraphState], NodeResult]:
    """Build the plan node.

    First run (no stored plan): plan from the objective. With a stored plan the node is being
    re-entered after Verify, so it replans: the reason comes from `replan_provider(state)` when
    given and it returns a decision, else from the verifier's REPLAN verdict in the state.
    """

    def plan_node(state: GraphState, /) -> NodeResult:
        previous = repo.get_current(run_id)
        metrics = _resolve(metrics_text, state)
        schema = _resolve(schema_slice, state)
        decision: ReplanDecision | None = None
        if previous is None:
            inp = PlannerInput(
                objective=state.objective,
                metrics_text=metrics,
                schema_slice=schema,
                findings=state.findings,
            )
            reason = None
        else:
            decision = replan_provider(state) if replan_provider else None
            if decision is None:
                rejected = state.verdict is Verdict.REPLAN
                decision = ReplanDecision(
                    trigger=(
                        ReplanTrigger.FINDING_REJECTED if rejected else ReplanTrigger.STEP_FAILED
                    ),
                    reason="replan requested by the orchestrator",
                    keep_findings=not rejected,
                )
            inp = to_planner_input(
                decision,
                previous,
                objective=state.objective,
                metrics_text=metrics,
                schema_slice=schema,
                findings=state.findings,
            )
            reason = inp.replan_reason
        if sink is not None:
            inp = replace(
                inp,
                on_context=lambda built: emit_context_built(
                    sink, run_id, built, node=PLAN_NODE, agent="planner"
                ),
            )
        result = planner.plan(inp)
        tokens = result.tokens_used
        if previous is not None:
            result, extra = _drop_known(planner, inp, result, state)
            tokens += extra
        repo.save_revision(run_id, result.tree, reason=reason, prompt_version=result.prompt_version)
        _emit_saved(sink, run_id, result.tree.rev, len(result.tree.steps), decision, previous)
        return NodeResult(plan_step_ids=result.tree.step_ids, tokens_used=tokens)

    return plan_node


def _drop_known(
    planner: Planner, inp: PlannerInput, result: PlanResult, state: GraphState
) -> tuple[PlanResult, int]:
    """A replan whose hypotheses a recorded finding already answers gets ONE revision with the
    repeated ones named (never blocks: a failed revision keeps the first plan). Returns the
    result to save and the extra tokens spent."""
    issues = replan_duplicates(result.tree, state.findings)
    if not issues:
        return result, 0
    hint = f"{inp.replan_reason or ''}\nIssues to fix (keep what is sound):\n" + format_issue_lines(
        issues
    )
    try:
        again = planner.plan(replace(inp, replan_reason=hint.strip()))
    except Exception:  # keep the plan we have
        return result, 0
    return again, again.tokens_used


def _emit_saved(sink, run_id, rev, n_steps, decision, previous) -> None:
    if sink is None:
        return
    payload: dict[str, object] = {"kind": EVENT_KIND_PLAN_SAVED, "rev": rev, "steps": n_steps}
    if decision is not None and previous is not None:
        payload["replan"] = replan_event_payload(decision, from_rev=previous.rev)
    with contextlib.suppress(Exception):
        sink.emit(
            run_id,
            EventType.TOOL_RESULT,
            node=PLAN_NODE,
            payload=payload,
            idempotency_key=f"plan_saved:{rev}",
        )
