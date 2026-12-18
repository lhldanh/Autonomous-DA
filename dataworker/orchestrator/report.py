"""Report builders. Pure functions of state, so they work with no LLM and after any failure."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from dataworker.orchestrator.budget import BudgetReason, BudgetUsage
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import GraphState

_WHY = {
    BudgetReason.STEPS: "the step budget was used up",
    BudgetReason.TIME: "the wall-clock budget was used up",
    BudgetReason.TOKENS: "the token budget was used up",
    BudgetReason.COST: "the dollar budget was used up (cost_budget_exhausted)",
    BudgetReason.RETRIES: "the replan budget was used up",
}

_STOPPED = "investigator stopped early"
_NO_FINDINGS = "investigator recorded no findings"
_NO_VERIFY = ("no findings to verify", "no new findings since the rejected ones")
_VERIFY_NOTE = (
    "verification had no findings to check (none recorded, or none new since the rejected ones)"
)
MAX_HEADLINE_STEPS = 3  # failed steps named in the headline; the rest are counted
_FINDING_FAIL = re.compile(r"^finding \S+: ")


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


def merge_errors(errors: Sequence[str]) -> list[str]:
    """One line per cause: an early stop already says there were no findings, and the two
    verification 'nothing to check' messages are one fact. Order is kept, repeats are dropped."""
    stopped = any(e.startswith(_STOPPED) for e in errors)
    out: list[str] = []
    for e in errors:
        if e == _NO_FINDINGS and stopped:
            continue
        line = _VERIFY_NOTE if e in _NO_VERIFY else e
        if line not in out:
            out.append(line)
    return out


def stop_headline(
    reason: BudgetReason | None,
    errors: Sequence[str] = (),
    failed_steps: Sequence[str] = (),
    *,
    cancelled: bool = False,
) -> str:
    """Why the run ended early, from the real causes (budget, failed steps, rejected findings)."""
    if cancelled:
        why = "the run was cancelled"
    elif reason is BudgetReason.RETRIES:
        if any(_FINDING_FAIL.match(e) for e in errors):
            why = "findings were rejected by verification and the replan budget was used up"
        elif failed_steps or any(e.startswith(_STOPPED) or e == _NO_FINDINGS for e in errors):
            why = "plan steps failed to produce findings and the replan budget was used up"
        elif any(e in _NO_VERIFY for e in errors):
            why = "no findings were recorded and the replan budget was used up"
        else:
            why = _WHY[BudgetReason.RETRIES]
    elif reason is not None:
        why = _WHY.get(reason, "the run was stopped early")
    else:
        why = "the run was stopped early"
    if failed_steps and not cancelled:
        named = ", ".join(failed_steps[:MAX_HEADLINE_STEPS])
        more = len(failed_steps) - MAX_HEADLINE_STEPS
        why += f" (failed steps: {named}{f' and {more} more' if more > 0 else ''})"
    return why


def build_partial_report(
    state: GraphState,
    reason: BudgetReason | None,
    hide: Collection[str] = (),
    *,
    failed_steps: Sequence[str] = (),
    cancelled: bool = False,
    answer: Sequence[str] = (),
    refuted: Sequence[str] = (),
) -> str:
    """Findings so far, what was not done, and why: the user keeps the work that was finished.
    A section with nothing to say is left out rather than printed empty."""
    errors = merge_errors(state.errors)
    why = stop_headline(reason, state.errors, failed_steps, cancelled=cancelled)
    done_phases = {p for p in state.completed_phases}
    not_done = [
        p.value
        for p in (Phase.EXPLORE, Phase.PLAN, Phase.EXECUTE, Phase.VERIFY)
        if p not in done_phases
    ]
    remaining = [s for s in state.plan_step_ids if s not in set(state.done_step_ids)]
    shown = [f for f in state.findings if f.id not in set(hide)]
    lines = [
        f"# Partial report: {state.objective}",
        "",
        f"This analysis is incomplete because {why}."
        + ("" if shown else " No findings were recorded."),
    ]
    if answer:  # the synthesized answer (PIPELINE_SYNTHESIS) comes first, then the evidence
        lines += ["", *(answer[:-1] if answer[-1] == "" else answer)]
    if shown:
        lines += ["", "## Findings so far", *_findings_lines(state, hide)]
    if refuted:  # hypotheses the data answered: results, not part of what went wrong
        lines += ["", "## Refuted hypotheses", *(f"- {r}" for r in refuted)]
    if not_done or remaining:
        lines += ["", "## Not done"]
        if not_done:
            lines.append(f"- Phases never completed: {', '.join(not_done)}")
        if remaining:
            lines.append(f"- Plan steps not executed: {', '.join(remaining)}")
    b = state.budget
    usage = []
    if b.steps or b.elapsed_s or b.tokens or b.retries_total:
        usage.append(
            f"- steps: {b.steps}, seconds: {b.elapsed_s:.1f}, "
            f"tokens: {b.tokens}, retries: {b.retries_total}"
        )
    if (cost := cost_line(b)) is not None:
        usage.append(f"- {cost}")
    if usage:
        lines += ["", "## Usage", *usage]
    if errors:
        lines += ["", "## Errors", *(f"- {e}" for e in errors[-5:])]
    return "\n".join(lines)
