"""Resume after a kill: findings already stored for a step mean the step is not run again."""

from __future__ import annotations

from collections.abc import Sequence

from dataworker.agents import InMemoryAgentRunRepository, InvestigatorBrief
from dataworker.investigator import Finding, InMemoryFindingsLedger, InvestigatorResult
from dataworker.orchestrator import BudgetConfig, GraphState
from dataworker.orchestrator.fanout import AgentContext, FanOut, FanOutConfig
from dataworker.planning import InMemoryPlanRepository, StepStatus
from tests.orchestrator.test_fanout import RUN, finding_for, tree_of


class StepLedger(InMemoryFindingsLedger):
    """In-memory stand-in with the same step-scoped surface as `PostgresFindingsLedger`."""

    def __init__(self) -> None:
        super().__init__()
        self._steps: dict[tuple[str, str], list[str]] = {}

    def add_for_step(self, findings: Sequence[Finding], step_id: str) -> int:
        n = 0
        for f in findings:
            if self.add(f):
                n += 1
                self._steps.setdefault((f.run_id, step_id), []).append(f.id)
        return n

    def step_findings(self, run_id: str, step_id: str) -> list[Finding]:
        ids = self._steps.get((run_id, step_id), [])
        return [f for i in ids if (f := self.get(run_id, i)) is not None]


def _fan(plans, agents, ledger, calls: list[str]) -> FanOut:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        step = brief.plan_step_ids[0]
        calls.append(step)
        return finding_for(ctx, step)

    return FanOut(
        run_id=RUN,
        plans=plans,
        agents=agents,
        ledger=ledger,
        runner=runner,
        budgets=BudgetConfig(),
        config=FanOutConfig(poll_interval_s=0.01),
    )


def _state() -> GraphState:
    return GraphState(objective="why?", plan_step_ids=["s1", "s2"])


def _killed_mid_step() -> tuple[InMemoryPlanRepository, InMemoryAgentRunRepository, StepLedger]:
    """s1 was running when the process died, after its findings were stored."""
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1", "s2"))
    plans.update_step(RUN, "s1", StepStatus.RUNNING)
    ledger = StepLedger()
    stored = Finding(
        id="f-s1",
        run_id=RUN,
        claim="claim s1",
        evidence_artifact_ids=["art-s1"],
        confidence="medium",
        agent="investigator",
        phase="execute",
    )
    ledger.add_for_step([stored], "s1")
    return plans, InMemoryAgentRunRepository(), ledger


def test_step_with_stored_findings_is_not_rerun() -> None:
    plans, agents, ledger = _killed_mid_step()
    calls: list[str] = []
    result = _fan(plans, agents, ledger, calls).execute(_state())

    assert calls == ["s2"]  # s1 is not run again
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    assert sorted(f.id for f in result.findings) == ["f-s1", "f-s2"]  # Verify sees both
    tree = plans.get_current(RUN)
    assert tree is not None and tree.step("s1").status is StepStatus.DONE
    assert tree.step("s1").result_summary_id == "f-s1"
    assert len(ledger.list(RUN)) == 2


def test_running_step_without_findings_is_run_again() -> None:
    plans, agents, _ = _killed_mid_step()
    calls: list[str] = []
    _fan(plans, agents, StepLedger(), calls).execute(_state())
    assert sorted(calls) == ["s1", "s2"]


def test_done_step_missing_from_state_is_reported_again() -> None:
    plans, agents, ledger = _killed_mid_step()
    plans.update_step(RUN, "s1", StepStatus.DONE, result_summary_id="f-s1")
    calls: list[str] = []
    result = _fan(plans, agents, ledger, calls).execute(_state())
    assert calls == ["s2"]
    assert "f-s1" in {f.id for f in result.findings} and "s1" in result.done_step_ids


def test_findings_already_in_state_are_not_duplicated() -> None:
    plans, agents, ledger = _killed_mid_step()
    plans.update_step(RUN, "s1", StepStatus.DONE, result_summary_id="f-s1")
    f = ledger.get(RUN, "f-s1")
    assert f is not None
    state = _state().model_copy(update={"findings": [f.ref()], "done_step_ids": ["s1"]})
    result = _fan(plans, agents, ledger, []).execute(state)
    assert [x.id for x in result.findings] == ["f-s2"]


def test_in_memory_ledger_keeps_old_behaviour() -> None:
    plans = InMemoryPlanRepository()
    plans.save_revision(RUN, tree_of("s1"))
    plans.update_step(RUN, "s1", StepStatus.RUNNING)
    calls: list[str] = []
    _fan(plans, InMemoryAgentRunRepository(), InMemoryFindingsLedger(), calls).execute(
        GraphState(objective="why?", plan_step_ids=["s1"])
    )
    assert calls == ["s1"]
