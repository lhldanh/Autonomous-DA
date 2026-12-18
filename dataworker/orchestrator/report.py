"""Report builders. Pure functions of state, so they work with no LLM and after any failure."""

from __future__ import annotations

from collections.abc import Collection

from dataworker.orchestrator.budget import BudgetReason, BudgetUsage
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import GraphState

_WHY = {
    BudgetReason.STEPS: "the step budget was used up",
    BudgetReason.TIME: "the wall-clock budget was used up",
    BudgetReason.TOKENS: "the token budget was used up",
    BudgetReason.COST: "the dollar budget was used up (cost_budget_exhausted)",
    BudgetReason.RETRIES: "verification kept failing and the retry budget was used up",
}


def cost_line(usage: BudgetUsage) -> str | None:
    """Dollars spent, for a run with a cost meter: the sum when every model was priced, else a
    note that it is unknown (never a made-up figure)."""
    if not usage.cost_metered:
        return None
    if usage.cost_unpriced:
        return "cost: unknown (a model has no price; the token budget applied)"
    return f"cost: ${usage.cost_usd:.4f}"


def _findings_lines(state: GraphState, hide: Collection[str] = ()) -> list[str]:
    shown = [f for f in state.findings if f.id not in hide]
    if not shown:
        return ["- (none yet)"]
    return [f"- [{f.id}] {f.claim}" for f in shown]


def build_final_report(state: GraphState, hide: Collection[str] = ()) -> str:
    return "\n".join(
        [f"# Report: {state.objective}", "", "## Findings", *_findings_lines(state, hide)]
    )


def build_partial_report(
    state: GraphState, reason: BudgetReason | None, hide: Collection[str] = ()
) -> str:
    """Findings so far, what was not done, and why: the user keeps the work that was finished."""
    why = _WHY.get(reason, "the run was stopped early") if reason else "the run was stopped early"
    done_phases = {p for p in state.completed_phases}
    not_done = [
        p.value
        for p in (Phase.EXPLORE, Phase.PLAN, Phase.EXECUTE, Phase.VERIFY)
        if p not in done_phases
    ]
    remaining = [s for s in state.plan_step_ids if s not in set(state.done_step_ids)]
    lines = [
        f"# Partial report: {state.objective}",
        "",
        f"This analysis is incomplete because {why}.",
        "",
        "## Findings so far",
        *_findings_lines(state, hide),
        "",
        "## Not done",
        f"- Phases never completed: {', '.join(not_done) or 'none'}",
        f"- Plan steps not executed: {', '.join(remaining) or 'none'}",
        "",
        "## Usage",
        f"- steps: {state.budget.steps}, seconds: {state.budget.elapsed_s:.1f}, "
        f"tokens: {state.budget.tokens}, retries: {state.budget.retries_total}",
    ]
    if (cost := cost_line(state.budget)) is not None:
        lines.append(f"- {cost}")
    if state.errors:
        lines += ["", "## Errors", *(f"- {e}" for e in state.errors[-5:])]
    return "\n".join(lines)
