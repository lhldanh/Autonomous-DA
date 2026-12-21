"""Dollar budget in the orchestrator: tracker, sub-budget carving, fan-out pools, partial path."""

from __future__ import annotations

import pytest

from dataworker.agents import InMemoryAgentRunRepository, InvestigatorBrief
from dataworker.db.models import AgentRole
from dataworker.events import InMemoryEventSink
from dataworker.events.tagging import current_agent_run_id
from dataworker.investigator import (
    Finding,
    InMemoryFindingsLedger,
    InvestigatorResult,
    StopReason,
)
from dataworker.llm import CostMeter, ModelPrice, PriceTable, UsageEvent, cost_scope
from dataworker.orchestrator import (
    BudgetConfig,
    BudgetReason,
    BudgetTracker,
    BudgetUsage,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    build_graph,
    get_graph_state,
)
from dataworker.orchestrator.fanout import (
    AgentContext,
    FanOut,
    FanOutConfig,
    carve_sub_budgets,
)
from dataworker.planning import Hypothesis, InMemoryPlanRepository, PlanStep, PlanTree
from dataworker.runs import memory_checkpointer

RUN = "run_cost"
PRICES = PriceTable({"m": ModelPrice(1.0, 1.0)})  # $1 per 1M tokens, in and out


def spend(meter: CostMeter, usd: float, caller: str = "investigator") -> None:
    """One call that costs exactly `usd` on the model `m`."""
    meter.record(UsageEvent(RUN, caller, "m", int(usd * 1e6), 0, 0.0, 1))


# -- the tracker ----------------------------------------------------------------------------
def test_cost_exhaustion_is_a_budget_reason() -> None:
    tracker = BudgetTracker(BudgetConfig(max_cost_usd=0.5))
    assert tracker.exhausted(BudgetUsage(cost_usd=0.49)) is None
    assert tracker.exhausted(BudgetUsage(cost_usd=0.5)) is BudgetReason.COST
    assert BudgetReason.COST.value == "cost_budget_exhausted"


def test_no_dollar_budget_changes_nothing() -> None:
    tracker = BudgetTracker(BudgetConfig())
    usage = tracker.record_step(BudgetUsage(), started_at=tracker.now(), tokens=7)
    assert usage.cost_usd == 0.0 and not usage.cost_metered
    assert tracker.exhausted(BudgetUsage(cost_usd=10**6)) is None


def test_tracker_charges_the_meter_dollars_to_graph_state() -> None:
    meter = CostMeter(1.0, PRICES)
    tracker = BudgetTracker(BudgetConfig(max_cost_usd=1.0), cost_meter=meter)
    spend(meter, 0.25)
    usage = tracker.record_step(BudgetUsage(), started_at=tracker.now())
    spend(meter, 0.5)
    usage = tracker.record_step(usage, started_at=tracker.now())
    assert usage.cost_usd == pytest.approx(0.75) and usage.cost_metered
    spend(meter, 0.25)
    usage = tracker.record_step(usage, started_at=tracker.now())
    assert tracker.exhausted(usage) is BudgetReason.COST


# -- carving --------------------------------------------------------------------------------
CFG = FanOutConfig(reserve_fraction=0.25, min_agent_cost_usd=0.01, min_agent_tokens=1_000)


def test_carve_splits_the_dollars_like_the_tokens_and_keeps_the_reserve() -> None:
    budgets = BudgetConfig(max_tokens=1_000_000, max_cost_usd=1.0)
    sub = carve_sub_budgets(4, CFG, budgets, BudgetUsage(cost_usd=0.2))
    assert sub.launch == 4
    assert sub.pool_usd == pytest.approx(0.8 * 0.75)
    assert sub.per_agent.max_cost_usd == pytest.approx(0.8 * 0.75 / 4)
    assert sub.launch * (sub.per_agent.max_cost_usd or 0) <= (sub.pool_usd or 0) + 1e-12
    # the last wave releases the reserve into the pool
    last = carve_sub_budgets(4, CFG, budgets, BudgetUsage(cost_usd=0.2), release_reserve=True)
    assert last.pool_usd == pytest.approx(0.8)


def test_carve_starts_fewer_investigators_when_dollars_are_tight() -> None:
    budgets = BudgetConfig(max_tokens=1_000_000, max_cost_usd=1.0)
    sub = carve_sub_budgets(6, CFG, budgets, BudgetUsage(cost_usd=0.96))  # 0.03 spendable
    assert sub.launch == 3 and "deferred" in (sub.note or "")
    none = carve_sub_budgets(6, CFG, budgets, BudgetUsage(cost_usd=0.995))
    assert none.launch == 0 and "cost budget" in (none.note or "")
    gone = carve_sub_budgets(2, CFG, budgets, BudgetUsage(cost_usd=1.5))
    assert gone.launch == 0


def test_carve_without_a_dollar_budget_or_with_unknown_cost_is_token_only() -> None:
    plain = carve_sub_budgets(3, CFG, BudgetConfig(max_tokens=300_000), BudgetUsage())
    assert plain.pool_usd is None and plain.per_agent.max_cost_usd is None
    unknown = carve_sub_budgets(
        3,
        CFG,
        BudgetConfig(max_tokens=300_000, max_cost_usd=0.001),
        BudgetUsage(cost_usd=5.0, cost_unpriced=True),
    )
    assert unknown.launch == 3 and unknown.pool_usd is None


def test_unspent_dollars_return_to_the_pool_for_the_next_wave() -> None:
    budgets = BudgetConfig(max_tokens=1_000_000, max_cost_usd=1.0)
    first = carve_sub_budgets(2, CFG, budgets, BudgetUsage())
    # the first wave granted its whole pool but spent a tenth of it
    spent = (first.pool_usd or 0) * 0.1
    second = carve_sub_budgets(2, CFG, budgets, BudgetUsage(cost_usd=spent))
    assert second.pool_usd == pytest.approx((1.0 - spent) * 0.75)
    assert (second.pool_usd or 0) > (first.pool_usd or 0) * 0.9


@pytest.mark.parametrize("ready", [1, 2, 5])
def test_grants_never_exceed_the_dollars_left(ready: int) -> None:
    budgets = BudgetConfig(max_tokens=1_000_000, max_cost_usd=0.37)
    for used in (0.0, 0.11, 0.3):
        sub = carve_sub_budgets(ready, CFG, budgets, BudgetUsage(cost_usd=used))
        grants = sub.launch * (sub.per_agent.max_cost_usd or 0.0)
        assert grants <= max(0.0, 0.37 - used) + 1e-12


# -- fan-out --------------------------------------------------------------------------------
def tree_of(*ids: str) -> PlanTree:
    return PlanTree(
        rev=1,
        hypotheses=[Hypothesis(id="h1", statement="Revenue fell")],
        steps=[PlanStep(id=i, hypothesis_id="h1", description=f"check {i}") for i in ids],
    )


class Wave:
    """A fan-out over `steps` whose investigators each spend `each_usd` through the meter."""

    def __init__(
        self,
        steps: tuple[str, ...],
        *,
        max_usd: float,
        each_usd: float,
        min_agent_cost_usd: float = 0.005,
    ) -> None:
        self.meter = CostMeter(max_usd, PRICES)
        self.started: list[str] = []
        self.caps: list[float | None] = []
        self.steps = steps
        self.plans = InMemoryPlanRepository()
        self.plans.save_revision(RUN, tree_of(*steps))
        self.agents = InMemoryAgentRunRepository()
        self.sink = InMemoryEventSink()
        self.budgets = BudgetConfig(max_cost_usd=max_usd)

        def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
            assert current_agent_run_id() == ctx.agent_run_id
            self.started.append(brief.plan_step_ids[0])
            self.caps.append(brief.budget.max_cost_usd)
            spend(self.meter, each_usd)
            f = Finding(
                id=f"f-{brief.plan_step_ids[0]}",
                run_id=ctx.run_id,
                claim="c",
                evidence_artifact_ids=["a"],
                confidence="medium",
                agent="investigator",
                phase="execute",
            )
            ctx.ledger.add(f)
            return InvestigatorResult(
                findings=[f.ref()],
                stop_reason=StopReason.FINAL_ANSWER,
                steps=1,
                tokens_used=100,
                prompt_version="t",
            )

        self.fan = FanOut(
            run_id=RUN,
            plans=self.plans,
            agents=self.agents,
            ledger=InMemoryFindingsLedger(),
            runner=runner,
            budgets=self.budgets,
            config=FanOutConfig(
                max_parallel=1,
                reserve_fraction=0.0,
                poll_interval_s=0.01,
                min_agent_cost_usd=min_agent_cost_usd,
            ),
            sink=self.sink,
            cost_meter=self.meter,
        )

    def state(self) -> GraphState:
        return GraphState(objective="why?", plan_step_ids=list(self.steps))


def test_exhaustion_mid_wave_starts_no_investigator_beyond_the_pool() -> None:
    w = Wave(("s1", "s2", "s3", "s4", "s5", "s6"), max_usd=0.10, each_usd=0.05)
    result = w.fan.execute(w.state())
    # each one burns 0.05: after two the pool is empty and the other four never start
    assert w.started == ["s1", "s2"]
    assert len([r for r in w.agents.list(RUN) if r.role is AgentRole.INVESTIGATOR]) == 2
    assert w.meter.spent() == pytest.approx(0.10)
    assert any("cost budget ran low" in e for e in result.errors)
    assert all(c is not None and c > 0 for c in w.caps)  # every started one had a dollar share


def test_a_finished_investigators_unspent_dollars_feed_the_next_one() -> None:
    w = Wave(("s1", "s2", "s3"), max_usd=0.30, each_usd=0.01)
    w.fan.execute(w.state())
    assert w.started == ["s1", "s2", "s3"]
    # equal share first (0.30 / 3), then what s1 left over is shared by the two still waiting
    assert w.caps[0] == pytest.approx(0.10)
    assert w.caps[1] == pytest.approx(0.145)
    assert w.caps[2] == pytest.approx(0.28)


def test_exhaustion_mid_wave_ends_in_a_partial_report_with_the_cost_reason() -> None:
    w = Wave(("s1", "s2", "s3", "s4"), max_usd=0.10, each_usd=0.05)

    def plan(_s: GraphState, /) -> NodeResult:
        return NodeResult(plan_step_ids=list(w.steps))

    with cost_scope(w.meter):
        graph = build_graph(
            w.fan.nodes(OrchestratorNodes(plan=plan)),
            w.budgets,
            memory_checkpointer(),
            sink=w.sink,
        )
    graph.invoke({"objective": "why?"}, {"configurable": {"thread_id": RUN}})
    state = get_graph_state(graph, RUN)
    assert state.report_kind == "partial"
    assert state.budget_exhausted is BudgetReason.COST
    assert state.report is not None
    assert "cost_budget_exhausted" in state.report and "dollar budget" in state.report
    assert "cost: $0.1000" in state.report
    assert w.started == ["s1", "s2"]


def test_without_a_meter_the_dollar_budget_is_inert() -> None:
    w = Wave(("s1", "s2"), max_usd=0.10, each_usd=0.0)
    w.fan.cost_meter = None
    w.fan.execute(w.state())
    assert w.started == ["s1", "s2"]
    assert w.caps  # the carve still hands out shares; only the enforcement point is absent
