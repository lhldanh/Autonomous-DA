"""A step whose investigator stopped on a cap: failure class, and what a resume trusts."""

from __future__ import annotations

import pytest

from dataworker.agents import InMemoryAgentRunRepository, InvestigatorBrief
from dataworker.investigator import InvestigatorResult, StopReason
from dataworker.orchestrator import BudgetConfig, GraphState
from dataworker.orchestrator.fanout import AgentContext, FanOut, FanOutConfig
from dataworker.planning import InMemoryPlanRepository, StepStatus
from dataworker.repair.classify import FailureClass
from tests.orchestrator.test_fanout import RUN, finding_for, tree_of
from tests.orchestrator.test_fanout_resume import StepLedger


def _fan(plans, ledger, stop: StopReason, *, record: bool = True) -> FanOut:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        res = finding_for(ctx, brief.plan_step_ids[0])
        update: dict = {"stop_reason": stop}
        if not record:
            update["findings"] = []
        return res.model_copy(update=update)

    return FanOut(
        run_id=RUN,
        plans=plans,
        agents=InMemoryAgentRunRepository(),
        ledger=ledger,
        runner=runner,
        budgets=BudgetConfig(),
        config=FanOutConfig(poll_interval_s=0.01),
    )


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        (StopReason.STEP_CAP, FailureClass.TIMEOUT_OR_COST),
        (StopReason.TOKEN_BUDGET, FailureClass.TIMEOUT_OR_COST),
        (StopReason.COST_BUDGET, FailureClass.TIMEOUT_OR_COST),
        (StopReason.STUCK, FailureClass.SEMANTIC),
        (StopReason.TOOL_ERRORS, FailureClass.SEMANTIC),
    ],
)
def test_a_budget_stop_without_a_finding_is_classified_as_a_cost_failure(
    stop: StopReason, expected: FailureClass
) -> None:
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1"))
    fan = _fan(plans, StepLedger(), stop, record=False)
    fan.execute(GraphState(objective="why?", plan_step_ids=["s1"]))
    assert fan._fail_class["s1"] is expected


@pytest.mark.parametrize(
    "stop",
    [StopReason.STEP_CAP, StopReason.TOKEN_BUDGET, StopReason.COST_BUDGET, StopReason.STUCK],
)
def test_a_stop_after_a_finding_leaves_the_step_done_with_a_caveat(stop: StopReason) -> None:
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1"))
    ledger = StepLedger()
    fan = _fan(plans, ledger, stop)
    result = fan.execute(GraphState(objective="why?", plan_step_ids=["s1"]))
    tree = plans.get_current(RUN)
    assert tree is not None and tree.step("s1").status is StepStatus.DONE
    assert f"investigator stopped early: {stop.value}" in (tree.step("s1").caveat or "")
    assert result.done_step_ids == ["s1"] and "s1" not in fan._fail_class
    assert not any("stopped early" in e for e in result.errors)
