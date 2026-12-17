"""Phases and the explicit transition table.

The table is data, not control flow, so it can be validated at import time and reused to build
the graph's conditional edges: an edge that is not declared here cannot exist in the graph.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping


class Phase(enum.StrEnum):
    UNDERSTAND = "understand"
    CLARIFY = "clarify"
    EXPLORE = "explore"
    PLAN = "plan"
    EXECUTE = "execute"
    VERIFY = "verify"
    REPORT = "report"
    PARTIAL = "partial"
    REFLECT = "reflect"


START_PHASE = Phase.UNDERSTAND
TERMINAL_PHASES: frozenset[Phase] = frozenset({Phase.REFLECT})

# PARTIAL is listed explicitly on every phase that budgets can interrupt: budget exhaustion is
# an ordinary, declared edge (a graceful exit), not an exception path around the table.
TRANSITIONS: Mapping[Phase, frozenset[Phase]] = {
    Phase.UNDERSTAND: frozenset({Phase.CLARIFY, Phase.EXPLORE, Phase.PARTIAL}),
    Phase.CLARIFY: frozenset({Phase.UNDERSTAND, Phase.PARTIAL}),
    Phase.EXPLORE: frozenset({Phase.PLAN, Phase.PARTIAL}),
    Phase.PLAN: frozenset({Phase.EXECUTE, Phase.PARTIAL}),
    # EXECUTE -> EXECUTE is the mid-Execute clarification: the graph pauses (through the same
    # interrupt node as Clarify) for the orchestrator's question, then Execute runs again.
    Phase.EXECUTE: frozenset({Phase.VERIFY, Phase.PARTIAL, Phase.EXECUTE}),
    Phase.VERIFY: frozenset({Phase.PLAN, Phase.EXECUTE, Phase.REPORT, Phase.PARTIAL}),
    Phase.REPORT: frozenset({Phase.REFLECT}),
    Phase.PARTIAL: frozenset({Phase.REFLECT}),
    Phase.REFLECT: frozenset(),
}


class InvalidTransitionTable(ValueError):
    pass


class InvalidTransition(ValueError):
    pass


def validate_table(
    table: Mapping[Phase, frozenset[Phase]],
    *,
    start: Phase = START_PHASE,
    terminals: frozenset[Phase] = TERMINAL_PHASES,
) -> None:
    """Raise InvalidTransitionTable unless the table is complete, connected and can finish."""
    missing = set(Phase) - set(table)
    if missing:
        raise InvalidTransitionTable(f"phases without a table entry: {sorted(missing)}")
    for src, targets in table.items():
        undeclared = targets - set(table)
        if undeclared:  # defensive: Phase is closed, but a custom table may be built from strs
            raise InvalidTransitionTable(f"{src} -> undeclared {sorted(undeclared)}")
    declared_terminals = frozenset(p for p, t in table.items() if not t)
    if declared_terminals != terminals:
        raise InvalidTransitionTable(
            f"terminal phases {sorted(declared_terminals)} != expected {sorted(terminals)}"
        )
    seen = {start}
    stack = [start]
    while stack:
        for nxt in table[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    unreachable = set(table) - seen
    if unreachable:
        raise InvalidTransitionTable(f"unreachable phases: {sorted(unreachable)}")
    # A cycle with no way out would spin until the recursion limit instead of finishing.
    for phase in table:
        if not _can_reach(table, phase, terminals):
            raise InvalidTransitionTable(f"{phase} cannot reach a terminal phase")


def _can_reach(
    table: Mapping[Phase, frozenset[Phase]], src: Phase, goals: frozenset[Phase]
) -> bool:
    seen = {src}
    stack = [src]
    while stack:
        cur = stack.pop()
        if cur in goals:
            return True
        for nxt in table[cur]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def assert_transition(src: Phase, dst: Phase) -> None:
    if dst not in TRANSITIONS[src]:
        raise InvalidTransition(f"undeclared transition {src.value} -> {dst.value}")


validate_table(TRANSITIONS)
