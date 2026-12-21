"""Pure routing: which phase runs next, and what the budget looks like after this node.

Kept free of LangGraph so every branch (clarify loop, bounded retries, budget exit) is a plain
function test. Retry accounting lives here, not in the edge function, because edges cannot write
state.
"""

from __future__ import annotations

from dataclasses import dataclass

from dataworker.orchestrator.budget import (
    BudgetExceeded,
    BudgetReason,
    BudgetTracker,
    BudgetUsage,
)
from dataworker.orchestrator.phases import Phase, assert_transition
from dataworker.orchestrator.state import GraphState, Verdict


@dataclass(frozen=True)
class Decision:
    next_phase: Phase | None  # None only after the terminal phase
    budget: BudgetUsage
    exhausted: BudgetReason | None = None
    clarification_rounds: int = 0


def decide_next(phase: Phase, state: GraphState, tracker: BudgetTracker) -> Decision:
    """`state` already includes this node's update and its budget charge."""
    usage = state.budget
    rounds = state.clarification_rounds

    if phase is Phase.REFLECT:
        return Decision(None, usage, state.budget_exhausted, rounds)
    if phase in (Phase.REPORT, Phase.PARTIAL):
        # Past this point budgets no longer apply: the report must always get written.
        return _go(phase, Phase.REFLECT, usage, state.budget_exhausted, rounds)

    if (reason := tracker.exhausted(usage)) is not None:
        return _go(phase, Phase.PARTIAL, usage, reason, rounds)

    if phase is Phase.UNDERSTAND:
        if state.needs_clarification and rounds < tracker.config.max_clarifications:
            return _go(phase, Phase.CLARIFY, usage, None, rounds + 1)
        # Out of clarification rounds: proceed on stated assumptions rather than ask forever.
        return _go(phase, Phase.EXPLORE, usage, None, rounds)
    if phase is Phase.CLARIFY:
        return _go(phase, Phase.UNDERSTAND, usage, None, rounds)
    if phase is Phase.EXPLORE:
        return _go(phase, Phase.PLAN, usage, None, rounds)
    if phase is Phase.PLAN:
        return _go(phase, Phase.EXECUTE, usage, None, rounds)
    if phase is Phase.EXECUTE:
        if state.needs_clarification and rounds < tracker.config.max_clarifications:
            # the orchestrator asked the user something: pause, then run Execute again
            return _go(phase, Phase.EXECUTE, usage, None, rounds + 1)
        return _go(phase, Phase.VERIFY, usage, None, rounds)

    # VERIFY
    target = {Verdict.REPLAN: Phase.PLAN, Verdict.RETRY_EXECUTE: Phase.EXECUTE}.get(
        state.verdict or Verdict.PASS
    )
    if target is None:
        return _go(phase, Phase.REPORT, usage, None, rounds)
    try:
        usage = tracker.record_retry(usage, target.value)
    except BudgetExceeded as exc:
        return _go(phase, Phase.PARTIAL, usage, exc.reason, rounds)
    return _go(phase, target, usage, None, rounds)


def _go(
    src: Phase, dst: Phase, usage: BudgetUsage, reason: BudgetReason | None, rounds: int
) -> Decision:
    assert_transition(src, dst)
    return Decision(dst, usage, reason, rounds)
