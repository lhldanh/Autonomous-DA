import pytest

from dataworker.orchestrator import (
    BudgetConfig,
    BudgetExceeded,
    BudgetReason,
    BudgetTracker,
    BudgetUsage,
)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def tracker(**kw: float) -> tuple[BudgetTracker, Clock]:
    clock = Clock()
    return BudgetTracker(BudgetConfig(**kw), clock), clock  # type: ignore[arg-type]


def test_record_step_charges_steps_time_tokens():
    t, clock = tracker()
    started = t.now()
    clock.t += 2.5
    u = t.record_step(BudgetUsage(), started_at=started, tokens=40)
    assert (u.steps, u.elapsed_s, u.tokens) == (1, 2.5, 40)


def test_each_budget_exhausts():
    t, _ = tracker(max_steps=2, max_seconds=10, max_tokens=100)
    assert t.exhausted(BudgetUsage(steps=1)) is None
    assert t.exhausted(BudgetUsage(steps=2)) is BudgetReason.STEPS
    assert t.exhausted(BudgetUsage(elapsed_s=10)) is BudgetReason.TIME
    assert t.exhausted(BudgetUsage(tokens=100)) is BudgetReason.TOKENS
    with pytest.raises(BudgetExceeded) as e:
        t.check(BudgetUsage(tokens=101))
    assert e.value.reason is BudgetReason.TOKENS


def test_idle_time_between_nodes_is_not_charged():
    t, clock = tracker()
    u = t.record_step(BudgetUsage(), started_at=t.now())
    clock.t += 10_000  # crashed / paused
    u = t.record_step(u, started_at=t.now())
    assert u.elapsed_s == 0


def test_retries_per_phase_and_total():
    t, _ = tracker(max_retries_per_phase=1, max_retries_total=2)
    u = t.record_retry(BudgetUsage(), "plan")
    assert not t.can_retry(u, "plan")
    u = t.record_retry(u, "execute")
    assert u.retries_total == 2 and u.retries_by_phase == {"plan": 1, "execute": 1}
    with pytest.raises(BudgetExceeded) as e:
        t.record_retry(u, "execute")
    assert e.value.reason is BudgetReason.RETRIES


def test_usage_is_not_mutated():
    t, _ = tracker()
    u0 = BudgetUsage()
    t.record_retry(u0, "plan")
    assert u0.retries_total == 0 and u0.retries_by_phase == {}
