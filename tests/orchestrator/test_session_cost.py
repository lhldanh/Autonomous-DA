"""Dollar grants of the orchestrator session: a spawn draws its share from the same pool and with
the same rules as a deterministic wave (`carve_sub_budgets`): refused below the minimum grant,
unspent dollars back in the pool, remaining dollars shown by `collect_findings`."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from dataworker.agents import InvestigatorBrief
from dataworker.investigator import InvestigatorResult
from dataworker.llm import CostMeter, ModelPrice, PriceTable, UsageEvent
from dataworker.orchestrator import BudgetConfig
from dataworker.orchestrator.fanout import AgentContext, FanOutConfig
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, ok_runner, sid
from tests.orchestrator.test_orchestrator_agent import call, model_for, results_of, say, wire

PRICES = PriceTable({"m": ModelPrice(1.0, 1.0)})  # $1 per 1M tokens


def spend(meter: CostMeter, usd: float) -> None:
    meter.record(UsageEvent(RUN, "investigator", "m", int(usd * 1e6), 0, 0.0, 1))


def rig(
    steps: tuple[str, ...], runner: Any, *, max_usd: float | None, **cfg: Any
) -> tuple[Harness, CostMeter | None]:
    config = FanOutConfig(poll_interval_s=0.01, **cfg)
    h = Harness(steps, runner, config=config, budgets=BudgetConfig(max_cost_usd=max_usd))
    meter = CostMeter(max_usd, PRICES) if max_usd is not None else None
    h.fan.cost_meter = meter
    return h, meter


def test_spawns_share_the_dollar_pool_and_unspent_dollars_come_back() -> None:
    gate = threading.Event()
    caps: dict[str, float | None] = {}
    meters: list[CostMeter] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        caps[sid(brief)] = brief.budget.max_cost_usd
        spend(meters[0], 0.01)
        assert gate.wait(5)
        return finding_for(ctx, sid(brief))

    def open_and_collect(_m: list[BaseMessage]) -> AIMessage:
        gate.set()
        return say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c3"))

    h, meter = rig(("s1", "s2", "s3"), runner, max_usd=0.30)
    assert meter is not None
    meters.append(meter)
    model = model_for(
        say(
            "two at once",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),
            call("spawn_investigation", {"step_id": "s2"}, "c2"),
        ),
        open_and_collect,
        say("done"),
    )
    wire(h, model)
    try:
        result = h.fan.execute(h.state())
    finally:
        gate.set()

    s1, s2 = (r["data"] for r in results_of(model.seen[1]))
    # spendable = 0.30 * (1 - 0.25 reserve); a third of it per ready step
    assert s1["budget_usd"] == pytest.approx(0.075) and s1["pool_usd_left"] == pytest.approx(0.15)
    assert s2["budget_usd"] == pytest.approx(0.075) and s2["pool_usd_left"] == pytest.approx(0.075)
    assert caps == {"s1": pytest.approx(0.075), "s2": pytest.approx(0.075)}
    assert sorted(r.budget.max_cost_usd or 0 for r in h.investigators()) == [
        pytest.approx(0.075),
        pytest.approx(0.075),
    ]
    # both settled having spent 0.01 of their 0.075: the rest is back, the status shows it
    collected = results_of(model.seen[2])[-1]["data"]
    assert collected["still_running"] == 0
    assert collected["pool_usd_left"] == pytest.approx((0.30 - 0.02) * 0.75)
    assert sorted(result.done_step_ids) == ["s1", "s2"]


def test_a_spawn_is_refused_when_the_dollars_cannot_cover_the_minimum_grant() -> None:
    h, _ = rig(
        ("s1", "s2"), ok_runner, max_usd=0.015, reserve_fraction=0.0, min_agent_cost_usd=0.01
    )
    started: list[int] = []

    def stop(_m: list[BaseMessage]) -> AIMessage:
        started.append(len(h.investigators()))  # while the loop is still in charge
        return say("stop")

    model = model_for(say("start", call("spawn_investigation", {"step_id": "s1"}, "c1")), stop)
    wire(h, model)
    h.fan.execute(h.state())
    refused = results_of(model.seen[1])[0]
    # 0.015 over two ready steps is 0.0075 each, under the 0.01 minimum
    assert refused["ok"] is False and refused["code"] == "budget_exceeded"
    assert "dollars" in refused["message"] and "minimum grant is $0.0100" in refused["message"]
    assert refused["repairable"] is False
    assert started == [0]  # no investigator was started by the refused spawn


def test_a_cancelled_investigator_returns_its_whole_grant() -> None:
    gate = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        while not gate.is_set() and not ctx.should_stop():
            gate.wait(0.005)
        ctx.check()
        return finding_for(ctx, sid(brief))

    h, _ = rig(("s1", "s2"), runner, max_usd=0.40, reserve_fraction=0.0)
    model = model_for(
        say("go", call("spawn_investigation", {"step_id": "s1"}, "c1")),
        say("drop", call("cancel_investigation", {"handle": "inv-1", "reason": "moot"}, "c2")),
        say("look", call("collect_findings", {"all": True, "wait": "all"}, "c3")),
        say("stop"),
    )
    wire(h, model)
    try:
        h.fan.execute(h.state())
    finally:
        gate.set()
    spawned = results_of(model.seen[1])[0]["data"]
    assert spawned["budget_usd"] == pytest.approx(0.20) and spawned["pool_usd_left"] == 0.20
    collected = results_of(model.seen[3])[-1]["data"]
    assert collected["pool_usd_left"] == pytest.approx(0.40)  # nothing spent, nothing held


def test_without_a_dollar_budget_nothing_changes() -> None:
    gate = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        assert gate.wait(5)
        return finding_for(ctx, sid(brief))

    def collect(_m: list[BaseMessage]) -> AIMessage:
        gate.set()
        return say("look", call("collect_findings", {"all": True, "wait": "all"}, "c2"))

    h, _ = rig(("s1", "s2"), runner, max_usd=None)
    model = model_for(
        say("go", call("spawn_investigation", {"step_id": "s1"}, "c1")), collect, say("stop")
    )
    wire(h, model)
    try:
        h.fan.execute(h.state())
    finally:
        gate.set()
    spawned = results_of(model.seen[1])[0]["data"]
    assert spawned["budget_usd"] is None and spawned["pool_usd_left"] is None
    assert results_of(model.seen[2])[-1]["data"]["pool_usd_left"] is None
    assert all(r.budget.max_cost_usd is None for r in h.investigators())
