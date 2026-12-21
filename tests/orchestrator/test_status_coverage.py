"""Every status and reason a consumer matches on has an entry (new values must not fall through)."""

from __future__ import annotations

from dataworker.agents.lifecycle import status_for
from dataworker.db.models import AgentStatus
from dataworker.investigator import InvestigatorResult, StopReason
from dataworker.orchestrator import BudgetReason
from dataworker.orchestrator.report import _WHY
from dataworker.planning import STEP_TRANSITIONS, StepStatus


def test_every_budget_reason_has_a_partial_report_sentence() -> None:
    assert set(_WHY) == set(BudgetReason)


def test_every_stop_reason_maps_to_an_agent_status() -> None:
    for reason in StopReason:
        res = InvestigatorResult(stop_reason=reason, steps=1, tokens_used=1, prompt_version="t")
        expected = (
            AgentStatus.SUCCEEDED
            if reason is StopReason.FINAL_ANSWER
            else AgentStatus.FAILED
            if reason in (StopReason.TOOL_ERRORS, StopReason.NO_FINDING)
            else AgentStatus.BUDGET_EXHAUSTED
        )
        assert status_for(res) is expected, reason


def test_every_step_status_has_transitions_and_cancelled_is_terminal() -> None:
    assert set(STEP_TRANSITIONS) == set(StepStatus)
    assert STEP_TRANSITIONS[StepStatus.CANCELLED] == frozenset()
