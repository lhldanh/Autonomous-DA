"""Fan-out execute (ADA-183 / ADA-187): offline, with fake investigator runners."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from dataworker.agents import (
    AgentBudget,
    InMemoryAgentRunRepository,
    InvestigatorBrief,
)
from dataworker.db.models import AgentRole, AgentStatus
from dataworker.events import InMemoryEventSink, RunCancelled
from dataworker.investigator import (
    Finding,
    InMemoryFindingsLedger,
    InvestigatorResult,
    StopReason,
    make_execute_node,
)
from dataworker.orchestrator import (
    BudgetConfig,
    BudgetUsage,
    GraphState,
    NodeResult,
    OrchestratorNodes,
    Phase,
    build_graph,
    get_graph_state,
)
from dataworker.orchestrator.fanout import (
    EVENT_COLLECTED,
    EVENT_FAN_OUT_STARTED,
    EVENT_INVESTIGATOR_FINISHED,
    EVENT_INVESTIGATOR_STARTED,
    AgentContext,
    FanOut,
    FanOutConfig,
    carve_sub_budgets,
    default_brief,
    make_investigator_runner,
)
from dataworker.planning import (
    Hypothesis,
    InMemoryPlanRepository,
    PlanStep,
    PlanTree,
    ReplanPolicy,
    StepStatus,
)
from dataworker.runs import memory_checkpointer

RUN = "run_fan"
CONFIG: Any = {"configurable": {"thread_id": RUN}}
Runner = Callable[[InvestigatorBrief, AgentContext], InvestigatorResult]


def tree_of(*ids: str, rev: int = 1, deps: dict[str, list[str]] | None = None) -> PlanTree:
    return PlanTree(
        rev=rev,
        hypotheses=[Hypothesis(id="h1", statement="Revenue fell because of churn")],
        steps=[
            PlanStep(
                id=i,
                hypothesis_id="h1",
                description=f"check {i}",
                depends_on=(deps or {}).get(i, []),
            )
            for i in ids
        ],
    )


def finding_for(ctx: AgentContext, step_id: str) -> InvestigatorResult:
    f = Finding(
        id=f"f-{step_id}",
        run_id=ctx.run_id,
        claim=f"claim {step_id}",
        evidence_artifact_ids=[f"art-{step_id}"],
        confidence="medium",
        agent="investigator",
        phase="execute",
    )
    ctx.ledger.add(f)
    return InvestigatorResult(
        findings=[f.ref()],
        stop_reason=StopReason.FINAL_ANSWER,
        steps=2,
        tokens_used=100,
        final_answer=f"done {step_id}",
        prompt_version="test",
    )


def sid(brief: InvestigatorBrief) -> str:
    return brief.plan_step_ids[0]


def ok_runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
    return finding_for(ctx, sid(brief))


class Harness:
    def __init__(
        self,
        steps: tuple[str, ...],
        runner: Runner,
        *,
        config: FanOutConfig | None = None,
        budgets: BudgetConfig | None = None,
        cancel_check: Callable[[str], bool] | None = None,
        policy: ReplanPolicy | None = None,
        deps: dict[str, list[str]] | None = None,
        tree: PlanTree | None = None,
    ) -> None:
        self.plans = InMemoryPlanRepository()
        self.plans.save_revision(RUN, tree or tree_of(*steps, deps=deps))
        self.agents = InMemoryAgentRunRepository()
        self.ledger = InMemoryFindingsLedger()
        self.sink = InMemoryEventSink()
        self.budgets = budgets or BudgetConfig()
        self.fan = FanOut(
            run_id=RUN,
            plans=self.plans,
            agents=self.agents,
            ledger=self.ledger,
            runner=runner,
            budgets=self.budgets,
            config=config or FanOutConfig(poll_interval_s=0.01),
            sink=self.sink,
            cancel_check=cancel_check,
            replan_policy=policy,
        )
        self.steps = steps

    def state(self, **kw: Any) -> GraphState:
        return GraphState(objective="why did revenue fall?", plan_step_ids=list(self.steps), **kw)

    def investigators(self):
        return [r for r in self.agents.list(RUN) if r.role is AgentRole.INVESTIGATOR]

    def step_status(self, step_id: str) -> StepStatus:
        tree = self.plans.get_current(RUN)
        assert tree is not None
        return tree.step(step_id).status


def fanout_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("fanout-")]


# -- budget carving -------------------------------------------------------------------------
def test_sub_budgets_keep_a_reserve_and_a_hard_cap() -> None:
    cfg = FanOutConfig(reserve_fraction=0.25, per_agent_max_tokens=60_000, min_agent_tokens=1_000)
    budgets = BudgetConfig(max_tokens=100_000, max_seconds=400)
    sub = carve_sub_budgets(4, cfg, budgets, BudgetUsage(tokens=20_000))
    assert sub.launch == 4
    assert sub.per_agent.max_tokens == 15_000  # (80_000 * 0.75) / 4
    assert sub.per_agent.max_steps == cfg.per_agent_max_steps
    assert sub.launch * (sub.per_agent.max_tokens or 0) <= 60_000  # never more than spendable
    capped = carve_sub_budgets(1, cfg, BudgetConfig(max_tokens=1_000_000), BudgetUsage())
    assert capped.per_agent.max_tokens == 60_000
    assert sub.timeout_s == pytest.approx(min(cfg.timeout_s, 400 * 0.75))


def test_sub_budgets_start_fewer_investigators_when_budget_is_tight() -> None:
    cfg = FanOutConfig(min_agent_tokens=2_000, reserve_fraction=0.0)
    sub = carve_sub_budgets(5, cfg, BudgetConfig(max_tokens=100_000), BudgetUsage(tokens=94_000))
    assert sub.launch == 3 and sub.per_agent.max_tokens == 2_000 and sub.note
    none = carve_sub_budgets(2, cfg, BudgetConfig(max_tokens=100_000), BudgetUsage(tokens=99_000))
    assert none.launch == 0 and none.note
    gone = carve_sub_budgets(2, cfg, BudgetConfig(max_seconds=10), BudgetUsage(elapsed_s=10))
    assert gone.launch == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"max_parallel": 0},
        {"reserve_fraction": 1.0},
        {"max_investigators": 31},
        {"timeout_s": 0},
    ],
)
def test_config_validation(bad: dict[str, Any]) -> None:
    kwargs: Any = bad
    with pytest.raises(ValueError):
        FanOutConfig(**kwargs)


# -- happy path -----------------------------------------------------------------------------
def test_parallel_happy_path_is_bounded_and_fully_recorded() -> None:
    live = peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3, timeout=5)  # needs 3 at once: proves real parallelism

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        try:
            if sid(brief) in ("s1", "s2", "s3"):
                barrier.wait()
            time.sleep(0.02)
            return finding_for(ctx, sid(brief))
        finally:
            with lock:
                live -= 1

    h = Harness(("s1", "s2", "s3", "s4"), runner, config=FanOutConfig(poll_interval_s=0.01))
    result = h.fan.execute(h.state())

    assert peak == 3  # max_parallel is the bound, and it was reached
    assert result.done_step_ids == ["s1", "s2", "s3", "s4"]
    assert [f.id for f in result.findings] == ["f-s1", "f-s2", "f-s3", "f-s4"]
    assert result.tokens_used == 400 and result.errors == []
    assert {f.id for f in h.ledger.list(RUN)} == {"f-s1", "f-s2", "f-s3", "f-s4"}
    assert all(h.step_status(s) is StepStatus.DONE for s in h.steps)
    tree = h.plans.get_current(RUN)
    assert tree is not None and tree.step("s2").artifact_ids == ["art-s2"]

    rows = h.investigators()
    assert len(rows) == 4
    assert all(r.status is AgentStatus.SUCCEEDED and r.findings_count == 1 for r in rows)
    assert all(r.parent_agent_run_id == h.fan.orchestrator_id for r in rows)
    assert all(r.usage.tokens == 100 and r.budget.max_tokens for r in rows)
    assert InvestigatorBrief.from_record(rows[0].brief).hypothesis_id == "h1"
    orch = h.agents.get(h.fan.orchestrator_id)
    assert orch is not None and orch.role is AgentRole.ORCHESTRATOR and orch.usage.tokens == 400
    assert not fanout_threads()


def test_events_are_tagged_with_the_agent_run_id() -> None:
    h = Harness(("s1", "s2"), ok_runner)
    h.fan.execute(h.state())
    for row in h.investigators():
        kinds = [e.payload.get("kind") for e in h.sink.list_events(RUN, agent_run_id=row.id)]
        assert kinds == [EVENT_INVESTIGATOR_STARTED, EVENT_INVESTIGATOR_FINISHED]
    orch_kinds = [
        e.payload.get("kind") for e in h.sink.list_events(RUN, agent_run_id=h.fan.orchestrator_id)
    ]
    assert orch_kinds == [EVENT_FAN_OUT_STARTED, EVENT_COLLECTED]


def test_merge_order_is_by_step_id_not_by_finish_time() -> None:
    finished: list[str] = []
    gates = {s: threading.Event() for s in ("s1", "s2", "s3", "s4")}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        step = sid(brief)
        nxt = f"s{int(step[1:]) + 1}"
        if nxt in gates:
            assert gates[nxt].wait(5)  # s1 finishes last, s4 first
        finished.append(step)
        gates[step].set()
        return finding_for(ctx, step)

    h = Harness(("s1", "s2", "s3", "s4"), runner, config=FanOutConfig(max_parallel=4))
    result = h.fan.execute(h.state())
    assert finished == ["s4", "s3", "s2", "s1"]
    assert [f.id for f in result.findings] == ["f-s1", "f-s2", "f-s3", "f-s4"]
    assert [f.id for f in h.ledger.list(RUN)] == ["f-s1", "f-s2", "f-s3", "f-s4"]


def test_dependent_steps_run_in_a_later_wave() -> None:
    order: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        order.append(sid(brief))
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2", "s3"), runner, deps={"s3": ["s1", "s2"]})
    result = h.fan.execute(h.state())
    assert order[-1] == "s3" and result.done_step_ids == ["s1", "s2", "s3"]


# -- failures -------------------------------------------------------------------------------
def test_one_failing_investigator_does_not_lose_its_siblings() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s2":
            raise ValueError("boom")
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2", "s3"), runner)
    result = h.fan.execute(h.state())
    assert result.done_step_ids == ["s1", "s3"]
    assert [f.id for f in result.findings] == ["f-s1", "f-s3"]
    assert any("step s2" in e and "boom" in e for e in result.errors)
    assert h.step_status("s2") is StepStatus.FAILED
    by_step = {
        InvestigatorBrief.from_record(r.brief).plan_step_ids[0]: r for r in h.investigators()
    }
    assert by_step["s2"].status is AgentStatus.FAILED and "boom" in (by_step["s2"].error or "")
    assert by_step["s1"].status is AgentStatus.SUCCEEDED
    assert not fanout_threads()


def test_a_stopped_early_investigator_with_a_finding_leaves_the_step_done() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        res = finding_for(ctx, sid(brief))
        return res.model_copy(update={"stop_reason": StopReason.STEP_CAP})

    h = Harness(("s1",), runner)
    result = h.fan.execute(h.state())
    assert [f.id for f in result.findings] == ["f-s1"] and result.done_step_ids == ["s1"]
    assert h.investigators()[0].status is AgentStatus.BUDGET_EXHAUSTED
    assert h.step_status("s1") is StepStatus.DONE


def test_ref_missing_from_the_ledger_is_dropped_and_reported() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        res = finding_for(ctx, sid(brief))
        ghost = res.findings[0].model_copy(update={"id": "f-ghost"})
        return res.model_copy(update={"findings": [ghost]})

    h = Harness(("s1",), runner)
    result = h.fan.execute(h.state())
    assert result.findings == [] and any("f-ghost" in e for e in result.errors)
    assert h.step_status("s1") is StepStatus.FAILED


def test_timeout_fails_only_the_slow_investigator() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            while not ctx.should_stop():
                time.sleep(0.005)
            ctx.check()
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2"), runner, config=FanOutConfig(timeout_s=0.1, poll_interval_s=0.01))
    result = h.fan.execute(h.state())
    assert result.done_step_ids == ["s2"]
    slow = next(r for r in h.investigators() if "s1" in r.brief["plan_step_ids"])
    assert slow.status is AgentStatus.FAILED and "timed out" in (slow.error or "")
    assert h.step_status("s1") is StepStatus.FAILED
    assert not fanout_threads()


def test_runner_that_ignores_stop_is_abandoned_after_the_grace_period() -> None:
    release = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        release.wait(5)  # deaf to ctx.stop
        return finding_for(ctx, sid(brief))

    cfg = FanOutConfig(timeout_s=0.05, stop_grace_s=0.05, poll_interval_s=0.01)
    h = Harness(("s1",), runner, config=cfg)
    try:
        h.fan.execute(h.state())
        row = h.investigators()[0]
        assert row.status is AgentStatus.FAILED and "did not stop" in (row.error or "")
    finally:
        release.set()
    deadline = time.time() + 5
    while fanout_threads() and time.time() < deadline:
        time.sleep(0.01)
    assert not fanout_threads()


# -- cancellation ---------------------------------------------------------------------------
def test_cancel_mid_flight_cancels_running_and_pending_without_orphans() -> None:
    cancel = threading.Event()
    started = threading.Semaphore(0)

    def slow(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        started.release()
        for _ in range(2_000):  # at most ~10 s: a bug fails the test instead of hanging it
            ctx.check()
            time.sleep(0.005)
        raise AssertionError("never cancelled")

    h = Harness(
        tuple(f"s{i}" for i in range(1, 6)),
        slow,
        config=FanOutConfig(max_parallel=2, poll_interval_s=0.01),
        cancel_check=lambda _r: cancel.is_set(),
    )

    def canceller() -> None:
        assert started.acquire(timeout=5) and started.acquire(timeout=5)  # 2 are running
        cancel.set()

    t = threading.Thread(target=canceller)
    t.start()
    with pytest.raises(RunCancelled):
        h.fan.execute(h.state())
    t.join(5)

    rows = h.investigators()
    assert len(rows) == 5 and all(r.status is AgentStatus.CANCELLED for r in rows)
    assert all(r.finished_at is not None for r in rows)
    orch = h.agents.get(h.fan.orchestrator_id)
    assert orch is not None and orch.status is AgentStatus.CANCELLED
    assert all(h.step_status(s) is StepStatus.PENDING for s in h.steps)  # resumable
    assert not fanout_threads()


def test_cancel_before_start_launches_nothing() -> None:
    h = Harness(("s1",), ok_runner, cancel_check=lambda _r: True)
    with pytest.raises(RunCancelled):
        h.fan.execute(h.state())
    assert h.investigators() == []


# -- budget exhaustion ----------------------------------------------------------------------
def test_exhausted_budget_starts_no_investigators() -> None:
    h = Harness(("s1", "s2"), ok_runner, budgets=BudgetConfig(max_tokens=10_000))
    result = h.fan.execute(h.state(budget=BudgetUsage(tokens=9_500)))
    assert h.investigators() == [] and result.done_step_ids == [] and result.tokens_used == 0
    assert any("token budget" in e for e in result.errors)
    assert all(h.step_status(s) is StepStatus.PENDING for s in h.steps)


def test_sub_budget_reaches_the_brief_and_the_agent_row() -> None:
    seen: list[AgentBudget] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        seen.append(brief.budget)
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2"), runner, budgets=BudgetConfig(max_tokens=40_000), config=FanOutConfig()
    )
    h.fan.execute(h.state())
    # the only wave: no later wave needs the reserve, so it is released (40k / 2)
    assert seen and all(b.max_tokens == 20_000 for b in seen)
    assert all(r.budget.max_tokens == 20_000 for r in h.investigators())


def test_second_wave_sees_the_tokens_the_first_one_spent() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        return finding_for(ctx, sid(brief)).model_copy(update={"tokens_used": 11_000})

    h = Harness(
        ("s1", "s2"),
        runner,
        budgets=BudgetConfig(max_tokens=12_000),
        config=FanOutConfig(reserve_fraction=0.0, min_agent_tokens=2_000),
        deps={"s2": ["s1"]},
    )
    result = h.fan.execute(h.state())
    assert result.done_step_ids == ["s1"]  # 1_000 left < min_agent_tokens: wave 2 never starts
    assert h.step_status("s2") is StepStatus.PENDING
    assert any("token budget" in e for e in result.errors)


# -- replan integration ---------------------------------------------------------------------
def make_graph(h: Harness, plan_calls: list[str]):
    def plan(state: GraphState) -> NodeResult:
        decision = h.fan.replan_decision(state)
        if decision is not None:
            plan_calls.append(decision.reason)
            h.plans.save_revision(RUN, tree_of("s9", rev=2), reason=decision.reason)
            return NodeResult(plan_step_ids=["s9"])
        plan_calls.append("first")
        return NodeResult(plan_step_ids=list(h.steps))

    base = OrchestratorNodes(plan=plan)
    return build_graph(h.fan.nodes(base), h.budgets, memory_checkpointer(), sink=h.sink)


def test_failed_investigator_triggers_replan_with_the_reason() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            raise RuntimeError("no such table")
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2"), runner, policy=ReplanPolicy(max_step_attempts=1))
    plan_calls: list[str] = []
    graph = make_graph(h, plan_calls)
    graph.invoke({"objective": "why did revenue fall?"}, CONFIG)
    state = get_graph_state(graph, RUN)
    assert plan_calls[0] == "first" and len(plan_calls) == 2
    assert "s1" in plan_calls[1] and "no such table" in plan_calls[1]
    assert Phase.REPORT in state.completed_phases
    assert {f.id for f in state.findings} == {"f-s2", "f-s9"}
    assert state.budget.retries_by_phase.get("plan") == 1
    kinds = [e.payload.get("kind") for e in h.sink.list_events(RUN)]
    assert "replan_triggered" in kinds


def test_failed_step_is_retried_before_replanning() -> None:
    calls = {"s1": 0}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            calls["s1"] += 1
            if calls["s1"] == 1:
                raise RuntimeError("flaky")
        return finding_for(ctx, sid(brief))

    h = Harness(("s1",), runner)  # default policy: 2 attempts
    plan_calls: list[str] = []
    graph = make_graph(h, plan_calls)
    graph.invoke({"objective": "why?"}, CONFIG)
    assert calls["s1"] == 2 and plan_calls == ["first"]
    assert h.step_status("s1") is StepStatus.DONE
    assert get_graph_state(graph, RUN).budget.retries_by_phase.get("execute") == 1


def test_max_replans_is_respected() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        raise RuntimeError("always broken")

    h = Harness(("s1",), runner, policy=ReplanPolicy(max_step_attempts=1, max_replans=0))
    plan_calls: list[str] = []
    graph = make_graph(h, plan_calls)
    graph.invoke({"objective": "why?"}, CONFIG)
    state = get_graph_state(graph, RUN)
    assert plan_calls == ["first"]  # no replan
    assert Phase.REPORT in state.completed_phases
    assert any("replan blocked (replan_limit)" in e for e in state.errors)
    assert "replan_blocked" in [e.payload.get("kind") for e in h.sink.list_events(RUN)]


# -- equivalence with single-agent mode ------------------------------------------------------
def test_one_step_fanout_matches_single_agent_node_result() -> None:
    from tests.investigator.conftest import (
        RUN as INV_RUN,
    )
    from tests.investigator.conftest import (
        SQL_ARGS,
        Env,
        ai,
        call,
        cite_last_artifact,
        script_model,
    )

    def script() -> list[Any]:
        return [ai(call("execute_sql", SQL_ARGS, "c1")), cite_last_artifact(), ai(text="Done.")]

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        single_env, fan_env = Env(Path(d1)), Env(Path(d2))
        single = make_execute_node(
            single_env.investigator(script_model(*script())), run_id=INV_RUN
        )(GraphState(objective="why?", plan_step_ids=["s1"]))

        plans = InMemoryPlanRepository()
        plans.save_revision(INV_RUN, tree_of("s1"))
        runner = make_investigator_runner(
            lambda _cfg, _cancel, _ledger: fan_env.investigator(script_model(*script()))
        )
        fan = FanOut(
            run_id=INV_RUN,
            plans=plans,
            agents=InMemoryAgentRunRepository(),
            ledger=fan_env.ledger,  # the real investigator's tools write here
            runner=runner,
            config=FanOutConfig(poll_interval_s=0.01),
            brief_builder=default_brief,
        )
        multi = fan.execute(GraphState(objective="why?", plan_step_ids=["s1"]))

    assert isinstance(multi, NodeResult)
    assert [f.claim for f in multi.findings] == [f.claim for f in single.findings]
    assert multi.done_step_ids == single.done_step_ids == ["s1"]
    assert multi.tokens_used == single.tokens_used == 45
    assert multi.errors == single.errors == []
    assert multi.model_dump(exclude={"findings"}) == single.model_dump(exclude={"findings"})
