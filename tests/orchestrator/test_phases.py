import pytest

from dataworker.orchestrator.phases import (
    TRANSITIONS,
    InvalidTransition,
    InvalidTransitionTable,
    Phase,
    assert_transition,
    validate_table,
)


def test_shipped_table_is_valid():
    validate_table(TRANSITIONS)


def test_every_budget_interruptible_phase_can_go_partial():
    for p in (
        Phase.UNDERSTAND,
        Phase.CLARIFY,
        Phase.EXPLORE,
        Phase.PLAN,
        Phase.EXECUTE,
        Phase.VERIFY,
    ):
        assert Phase.PARTIAL in TRANSITIONS[p]


def test_rejects_unreachable_phase():
    table = {
        **TRANSITIONS,
        Phase.EXPLORE: frozenset({Phase.PARTIAL}),
    }  # plan/execute/verify orphaned
    table[Phase.UNDERSTAND] = frozenset({Phase.EXPLORE, Phase.PARTIAL})
    with pytest.raises(InvalidTransitionTable, match="unreachable"):
        validate_table(table)


def test_rejects_missing_entry():
    table = {k: v for k, v in TRANSITIONS.items() if k is not Phase.REPORT}
    with pytest.raises(InvalidTransitionTable, match="without a table entry"):
        validate_table(table)


def test_rejects_wrong_terminals():
    with pytest.raises(InvalidTransitionTable, match="terminal"):
        validate_table({**TRANSITIONS, Phase.PARTIAL: frozenset()})


def test_rejects_dead_end_cycle():
    table = {
        **TRANSITIONS,
        Phase.PLAN: frozenset({Phase.EXECUTE, Phase.REPORT}),  # keeps REPORT reachable
        Phase.EXECUTE: frozenset({Phase.VERIFY}),
        Phase.VERIFY: frozenset({Phase.EXECUTE}),  # loops forever, no exit
    }
    with pytest.raises(InvalidTransitionTable, match="cannot reach a terminal"):
        validate_table(table)


def test_rejects_undeclared_target():
    table = {**TRANSITIONS, Phase.PLAN: frozenset({"nowhere"})}  # type: ignore[arg-type]
    with pytest.raises(InvalidTransitionTable, match="undeclared"):
        validate_table(table)


def test_assert_transition():
    assert_transition(Phase.PLAN, Phase.EXECUTE)
    with pytest.raises(InvalidTransition):
        assert_transition(Phase.PLAN, Phase.REPORT)
