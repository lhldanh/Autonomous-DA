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


def _fan(plans, ledger, stop: StopReason) -> FanOut:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        res = finding_for(ctx, brief.plan_step_ids[0])
        return res.model_copy(update={"stop_reason": stop})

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
def test_a_budget_stop_is_classified_as_a_cost_failure(
    stop: StopReason, expected: FailureClass
) -> None:
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1"))
    fan = _fan(plans, StepLedger(), stop)
    fan.execute(GraphState(objective="why?", plan_step_ids=["s1"]))
    assert fan._fail_class["s1"] is expected


def test_findings_of_a_failed_attempt_do_not_finish_the_step_after_a_kill() -> None:
    """Attempt 1 hit its cap with a partial finding (step failed, put back to pending). The
    process dies during attempt 2: the resume must run the step again, not call it done on the
    findings of the attempt that failed."""
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1"))
    ledger = StepLedger()
    fan = _fan(plans, ledger, StopReason.STEP_CAP)
    fan.execute(GraphState(objective="why?", plan_step_ids=["s1"]))
    tree = plans.get_current(RUN)
    assert tree is not None and tree.step("s1").status is StepStatus.FAILED
    plans.update_step(RUN, "s1", StepStatus.PENDING)  # the verify wrapper's retry
    plans.update_step(RUN, "s1", StepStatus.RUNNING)  # attempt 2 starts, then the process dies

    resumed = _fan(plans, ledger, StopReason.FINAL_ANSWER)
    tree = resumed._recover_interrupted(plans.get_current(RUN))  # type: ignore[arg-type]
    assert tree.step("s1").status is StepStatus.PENDING
