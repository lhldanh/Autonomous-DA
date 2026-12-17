"""Cost meter: tiered prices, dollar admission, unpriced models, resume arithmetic (fakes only)."""

from __future__ import annotations

import pytest

from dataworker.events.tagging import agent_scope
from dataworker.llm import (
    CostBudgetExceeded,
    CostMeter,
    InMemoryUsageRecorder,
    ManagedChatModel,
    ModelPrice,
    PriceTable,
    UsageEvent,
)
from dataworker.orchestrator import BudgetConfig, BudgetReason, BudgetTracker, BudgetUsage
from tests.llm.conftest import ScriptedChatModel

PRICES = PriceTable({"big": ModelPrice(10.0, 40.0), "small": ModelPrice(1.0, 4.0)})


def event(model: str, caller: str, tin: int = 1000, tout: int = 500) -> UsageEvent:
    return UsageEvent("r", caller, model, tin, tout, 0.1, 1)


def managed(
    meter: CostMeter, model: str, caller: str, script: list[str] | None = None
) -> ManagedChatModel:
    return ManagedChatModel(
        inner=ScriptedChatModel(script=list(script or ["ok"]), calls=[]),
        recorder=InMemoryUsageRecorder(),
        model_name=model,
        caller=caller,
        cost_meter=meter,
    )


def test_same_tokens_cost_differently_per_tier() -> None:
    meter = CostMeter(1.0, PRICES)
    meter.record(event("big", "verifier"))
    meter.record(event("small", "text2sql"))
    snap = meter.snapshot()
    # 1000 in + 500 out: big = 0.01 + 0.02, small = 0.001 + 0.002
    assert snap.by_tier["verifier"]["tokens"] == snap.by_tier["investigator"]["tokens"] == 1500
    assert snap.by_tier["verifier"]["cost_usd"] == pytest.approx(0.03)
    assert snap.by_tier["investigator"]["cost_usd"] == pytest.approx(0.003)
    assert meter.spent() == pytest.approx(0.033)
    assert snap.remaining_usd == pytest.approx(1.0 - 0.033)
    assert snap.status == "ok"


def test_wrapper_prices_each_call_and_refuses_when_the_budget_is_spent() -> None:
    meter = CostMeter(0.03, PRICES)
    model = managed(meter, "big", "verifier", ["a", "b"])
    model.invoke("first")  # 10 in + 5 out tokens: far below the budget
    assert meter.spent() == pytest.approx((10 * 10 + 5 * 40) / 1e6)
    meter.record(event("big", "verifier"))  # 0.03 more: over the budget now
    inner = model.inner
    assert isinstance(inner, ScriptedChatModel)
    with pytest.raises(CostBudgetExceeded):
        model.invoke("second")
    assert inner.script == ["b"]  # refused before the provider was called


def test_unpriced_model_is_unknown_not_free_and_enforces_tokens_only() -> None:
    events: list[tuple[str, dict]] = []
    meter = CostMeter(0.001, PRICES, on_event=lambda k, p: events.append((k, p)))
    model = managed(meter, "mystery-model", "text2sql", ["a", "b", "c"])
    model.invoke("x")
    model.invoke("y")  # never refused: the dollars cannot be known
    model.invoke("z")
    snap = meter.snapshot()
    assert snap.status == "unknown" and snap.remaining_usd is None
    assert snap.unpriced_models == ("mystery-model",)
    assert meter.unknown and not meter.exhausted()
    kinds = [k for k, _ in events]
    assert kinds == ["cost_unpriced"]  # logged once per model
    assert events[0][1]["model"] == "mystery-model"
    assert events[0][1]["enforcement"] == "tokens_only"
    # the graph's budget: dollars do not end the run, tokens still do
    tracker = BudgetTracker(BudgetConfig(max_cost_usd=0.001, max_tokens=50), cost_meter=meter)
    usage = tracker.record_step(BudgetUsage(), started_at=tracker.now(), tokens=10)
    assert usage.cost_unpriced and usage.cost_metered
    assert tracker.exhausted(usage) is None
    assert tracker.exhausted(usage.model_copy(update={"tokens": 50})) is BudgetReason.TOKENS


def test_one_unpriced_call_among_priced_ones_switches_enforcement_off() -> None:
    meter = CostMeter(0.01, PRICES)
    meter.record(event("big", "plan"))  # 0.03: over the budget
    assert meter.exhausted()
    meter.record(event("mystery", "text2sql"))
    assert not meter.exhausted() and meter.snapshot().status == "unknown"
    meter.admit("big", "plan")  # no longer refused


def test_admit_flags_an_unpriced_model_before_it_is_called() -> None:
    events: list[str] = []
    meter = CostMeter(1.0, PRICES, on_event=lambda k, _p: events.append(k))
    meter.admit("mystery", "plan")
    meter.admit("mystery", "plan")
    assert events == ["cost_unpriced"] and meter.unknown


def test_per_agent_share_is_enforced_for_that_agent_only() -> None:
    meter = CostMeter(10.0, PRICES)
    meter.set_agent_cap("a1", 0.02)
    with agent_scope("a1"):
        meter.record(event("big", "investigator"))  # 0.03 > 0.02
        assert meter.agent_over("a1")
        with pytest.raises(CostBudgetExceeded) as exc:
            meter.admit("big", "investigator")
        assert exc.value.scope == "agent"
    with agent_scope("a2"):
        meter.admit("big", "investigator")  # a sibling without a share is not affected
    assert meter.agent_spent("a1") == pytest.approx(0.03)
    assert not meter.agent_over("a2")


def test_suspend_lets_the_report_through() -> None:
    meter = CostMeter(0.01, PRICES)
    meter.record(event("big", "plan"))
    with pytest.raises(CostBudgetExceeded):
        meter.admit("big", "reporter")
    meter.suspend()
    meter.admit("big", "reporter")


def test_charge_and_rebase_continue_from_the_stored_spend() -> None:
    meter = CostMeter(1.0, PRICES)
    meter.record(event("small", "plan"))  # 0.003
    cost, unknown = meter.charge(0.0)
    assert cost == pytest.approx(0.003) and not unknown
    meter.record(event("small", "plan"))
    cost, _ = meter.charge(cost)
    assert cost == pytest.approx(0.006)
    # a new process resumed from a checkpoint that stored 0.5
    fresh = CostMeter(1.0, PRICES)
    fresh.rebase(0.5)
    assert fresh.spent() == pytest.approx(0.5)
    fresh.record(event("small", "plan"))
    assert fresh.spent() == pytest.approx(0.503)
    assert fresh.charge(0.5)[0] == pytest.approx(0.503)
    assert fresh.remaining() == pytest.approx(0.497)


def test_no_limit_means_no_remaining_and_no_refusal() -> None:
    meter = CostMeter(None, PRICES)
    meter.record(event("big", "plan", 10**7, 10**7))
    meter.admit("big", "plan")
    assert meter.snapshot().remaining_usd is None and not meter.exhausted()
