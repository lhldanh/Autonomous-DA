"""Budget conservation, property style (seeded random loops, fakes only).

Pools never hand out more than they hold, balances never go negative, floats do not drift, minimum
grants are honoured, budgets are exhausted in a fixed order, and a resumed meter does not count
dollars twice.
"""

from __future__ import annotations

import random

import pytest

from dataworker.investigator.state import InvestigatorConfig, StopReason, decide_stop
from dataworker.llm import CostMeter, ModelPrice, PriceTable, UsageEvent, cost_scope
from dataworker.orchestrator import BudgetConfig, BudgetReason, BudgetTracker, BudgetUsage
from dataworker.orchestrator.fanout import FanOutConfig, _TokenPool, carve_sub_budgets

SEEDS = range(300)
PRICES = PriceTable({"m": ModelPrice(1.0, 1.0)})  # $1 per 1M tokens: 1 token = 1e-6 dollars


def _configs(rng: random.Random) -> tuple[FanOutConfig, BudgetConfig, BudgetUsage]:
    cfg = FanOutConfig(
        max_parallel=rng.randint(1, 5),
        max_investigators=rng.randint(1, 12),
        reserve_fraction=rng.choice([0.0, 0.1, 0.25, 0.3, 0.5, 0.9]),
        per_agent_max_tokens=rng.choice([5_000, 20_000, 60_000, 1_000_000]),
        min_agent_tokens=rng.choice([1, 500, 2_000, 5_000]),
        min_agent_cost_usd=rng.choice([0.0, 0.001, 0.005, 0.02]),
    )
    use_usd = rng.random() < 0.7
    budgets = BudgetConfig(
        max_tokens=rng.randint(1, 800_000),
        max_seconds=rng.uniform(1, 900),
        max_cost_usd=rng.uniform(0.001, 3.0) if use_usd else None,
    )
    usage = BudgetUsage(
        tokens=rng.randint(0, 900_000),
        elapsed_s=rng.uniform(0, 1000),
        cost_usd=rng.uniform(0, 3.5),
        cost_unpriced=rng.random() < 0.15,
    )
    return cfg, budgets, usage


@pytest.mark.parametrize("seed", SEEDS)
def test_carve_never_hands_out_more_than_the_run_has(seed: int) -> None:
    rng = random.Random(seed)
    cfg, budgets, usage = _configs(rng)
    ready = rng.randint(-1, 20)
    release = rng.random() < 0.4
    sub = carve_sub_budgets(ready, cfg, budgets, usage, release_reserve=release)
    left = max(0, budgets.max_tokens - usage.tokens)
    assert 0 <= sub.launch <= max(0, min(ready, cfg.max_investigators))
    if sub.launch == 0:
        return
    keep = 1.0 if release else 1.0 - cfg.reserve_fraction
    per = sub.per_agent
    assert per.max_tokens is not None and per.max_tokens >= 1
    assert sub.pool_tokens <= left * keep + 1e-9
    assert sub.launch * per.max_tokens <= sub.pool_tokens
    if cfg.per_agent_max_tokens >= cfg.min_agent_tokens:
        assert per.max_tokens >= cfg.min_agent_tokens  # min grants honoured
    assert 0 < sub.pool_seconds <= max(0.0, budgets.max_seconds - usage.elapsed_s) + 1e-9
    assert 0 <= sub.timeout_s <= cfg.timeout_s
    if budgets.max_cost_usd is None or usage.cost_unpriced:
        assert sub.pool_usd is None and per.max_cost_usd is None
        return
    usd_left = max(0.0, budgets.max_cost_usd - usage.cost_usd)
    assert sub.pool_usd is not None and per.max_cost_usd is not None
    assert 0 < sub.pool_usd <= usd_left * keep * (1 + 1e-12)
    assert sub.launch * per.max_cost_usd <= sub.pool_usd * (1 + 1e-12)
    assert per.max_cost_usd >= cfg.min_agent_cost_usd * (1 - 1e-9)  # min dollar grant honoured


@pytest.mark.parametrize("seed", SEEDS)
def test_wave_pool_conserves_tokens_and_dollars(seed: int) -> None:
    """Drive the pool like `_run_wave.launch` does: grant from what is free, give back on settle."""
    rng = random.Random(seed)
    cfg, budgets, usage = _configs(rng)
    budgets = budgets.model_copy(update={"max_cost_usd": rng.uniform(0.01, 2.0)})
    usage = usage.model_copy(update={"cost_unpriced": False, "cost_usd": 0.0, "tokens": 0})
    sub = carve_sub_budgets(rng.randint(1, 12), cfg, budgets, usage)
    if sub.launch == 0:
        return
    assert sub.pool_usd is not None
    pool = _TokenPool(sub.pool_tokens, sub.pool_usd)
    queue = sub.launch
    running: list[tuple[int, float]] = []
    spent_tokens = spent_usd = 0.0
    for _ in range(200):
        while queue and len(running) < cfg.max_parallel:
            grant = pool.grant_for(queue, cfg)
            usd = pool.grant_usd_for(queue)
            assert usd is not None
            if grant < cfg.min_agent_tokens or usd < max(cfg.min_agent_cost_usd, 1e-9):
                break
            pool.take(grant, usd)
            running.append((grant, usd))
            queue -= 1
            assert pool.committed + pool.spent <= pool.total
            assert pool.committed_usd + pool.spent_usd <= sub.pool_usd * (1 + 1e-9)
        if not running:
            break
        grant, usd = running.pop(rng.randrange(len(running)))
        used = rng.randint(0, grant)
        used_usd = rng.uniform(0, usd)
        spent_tokens += used
        spent_usd += used_usd
        pool.give_back(grant, used, usd, used_usd)
        assert pool.committed >= 0 and pool.committed_usd >= -1e-12
        assert pool.available() >= 0
        assert pool.committed + pool.spent <= pool.total
        assert (pool.grant_usd_for(max(1, queue)) or 0.0) >= 0
    assert spent_tokens <= sub.pool_tokens
    assert spent_usd <= sub.pool_usd * (1 + 1e-9)
    # Everything settled: the committed dollars float-drift stays negligible, never below zero.
    if not running:
        assert pool.committed == 0
        assert -1e-9 <= pool.committed_usd <= 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_tracker_exhaustion_order_is_fixed(seed: int) -> None:
    rng = random.Random(seed)
    cfg = BudgetConfig(max_steps=5, max_seconds=10.0, max_tokens=100, max_cost_usd=1.0)
    tracker = BudgetTracker(cfg)
    over = {
        BudgetReason.STEPS: dict(steps=5),
        BudgetReason.TIME: dict(elapsed_s=10.0),
        BudgetReason.TOKENS: dict(tokens=100),
        BudgetReason.COST: dict(cost_usd=1.0),
    }
    order = list(over)
    chosen = [r for r in order if rng.random() < 0.5]
    fields: dict[str, float] = {}
    for r in chosen:
        fields.update(over[r])
    usage = BudgetUsage(**fields)  # type: ignore[arg-type]
    assert tracker.exhausted(usage) == (chosen[0] if chosen else None)
    # unknown cost: the dollar budget is not enforced, tokens are the only proxy left
    unknown = usage.model_copy(update={"cost_unpriced": True})
    non_cost = [r for r in chosen if r is not BudgetReason.COST]
    assert tracker.exhausted(unknown) == (non_cost[0] if non_cost else None)


@pytest.mark.parametrize("seed", SEEDS)
def test_decide_stop_reports_the_documented_first_reason(seed: int) -> None:
    rng = random.Random(seed)
    cfg = InvestigatorConfig(max_steps=4, max_tokens=100, max_consecutive_tool_errors=2)
    meter = CostMeter(1.0, PRICES)
    hit = {
        StopReason.TOOL_ERRORS: rng.random() < 0.3,
        StopReason.TOKEN_BUDGET: rng.random() < 0.3,
        StopReason.COST_BUDGET: rng.random() < 0.3,
        StopReason.STEP_CAP: rng.random() < 0.3,
        StopReason.STUCK: rng.random() < 0.3,
    }
    if hit[StopReason.COST_BUDGET]:
        meter.record(UsageEvent("r", "c", "m", 1_000_000, 0, 0.0, 1))  # $1 of $1
    with cost_scope(meter):
        got = decide_stop(
            steps=4 if hit[StopReason.STEP_CAP] else 1,
            tokens_used=100 if hit[StopReason.TOKEN_BUDGET] else 1,
            consecutive_errors=2 if hit[StopReason.TOOL_ERRORS] else 0,
            config=cfg,
            stuck=hit[StopReason.STUCK],
        )
    order = [
        StopReason.TOOL_ERRORS,
        StopReason.TOKEN_BUDGET,
        StopReason.COST_BUDGET,
        StopReason.STEP_CAP,
        StopReason.STUCK,
    ]
    expected = next((r for r in order if hit[r]), None)
    assert got == expected


@pytest.mark.parametrize("seed", SEEDS)
def test_meter_resume_does_not_double_count(seed: int) -> None:
    """Spend in process A, persist via `charge`, resume in a fresh meter B: the same dollars."""
    rng = random.Random(seed)
    tracker_cfg = BudgetConfig(max_cost_usd=50.0)
    a = CostMeter(50.0, PRICES)
    tracker = BudgetTracker(tracker_cfg, cost_meter=a)
    usage = BudgetUsage()
    expected = 0.0
    for _ in range(rng.randint(1, 8)):
        for _ in range(rng.randint(0, 3)):
            n = rng.randint(1, 50_000)
            a.record(UsageEvent("r", "c", "m", n, 0, 0.0, 1))
            expected += n / 1e6
        usage = tracker.record_step(usage, started_at=tracker.now())
        assert usage.cost_usd == pytest.approx(expected, abs=1e-9)
        assert a.spent() == pytest.approx(expected, abs=1e-9)
    # a crash: B starts from the stored number, rebases (Execute does this) and keeps spending
    b = CostMeter(50.0, PRICES)
    b.rebase(usage.cost_usd)
    assert b.spent() == pytest.approx(expected, abs=1e-9)
    b.rebase(usage.cost_usd)  # a second Execute pass in the same process: still no double count
    assert b.spent() == pytest.approx(expected, abs=1e-9)
    extra = rng.randint(1, 10_000)
    b.record(UsageEvent("r", "c", "m", extra, 0, 0.0, 1))
    usage2 = BudgetTracker(tracker_cfg, cost_meter=b).record_step(usage, started_at=0.0)
    assert usage2.cost_usd == pytest.approx(expected + extra / 1e6, abs=1e-9)
    assert b.remaining() == pytest.approx(max(0.0, 50.0 - usage2.cost_usd), abs=1e-9)
    assert (b.remaining() or 0.0) >= 0.0


def test_resumed_meter_keeps_dollar_enforcement_off_after_an_unpriced_call() -> None:
    """The stored run said "cost unknown" (an unpriced model ran before the crash): the resumed
    meter must not start gating on a total that only holds the priced calls."""
    meter = CostMeter(1.0, PRICES)
    meter.rebase(2.0, unpriced=True)  # stored: $2.00 of priced calls on a $1.00 budget
    assert meter.unknown
    assert meter.remaining() is None
    assert not meter.exhausted()
    meter.admit("m", "investigator")  # no CostBudgetExceeded
    assert meter.snapshot().status == "unknown"
