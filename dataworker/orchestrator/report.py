"""Report builders. Pure functions of state, so they work with no LLM and after any failure."""

from __future__ import annotations

from dataworker.orchestrator.budget import BudgetReason
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import GraphState

_WHY = {
    BudgetReason.STEPS: "the step budget was used up",
    BudgetReason.TIME: "the wall-clock budget was used up",
    BudgetReason.TOKENS: "the token budget was used up",
    BudgetReason.RETRIES: "verification kept failing and the retry budget was used up",
}


def _findings_lines(state: GraphState) -> list[str]:
    if not state.findings:
        return ["- (none yet)"]
    return [f"- [{f.id}] {f.claim}" for f in state.findings]


def build_final_report(state: GraphState) -> str:
    return "\n".join([f"# Report: {state.objective}", "", "## Findings", *_findings_lines(state)])


def build_partial_report(state: GraphState, reason: BudgetReason | None) -> str:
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
        *_findings_lines(state),
        "",
        "## Not done",
        f"- Phases never completed: {', '.join(not_done) or 'none'}",
        f"- Plan steps not executed: {', '.join(remaining) or 'none'}",
        "",
        "## Usage",
        f"- steps: {state.budget.steps}, seconds: {state.budget.elapsed_s:.1f}, "
        f"tokens: {state.budget.tokens}, retries: {state.budget.retries_total}",
    ]
    if state.errors:
        lines += ["", "## Errors", *(f"- {e}" for e in state.errors[-5:])]
    return "\n".join(lines)
