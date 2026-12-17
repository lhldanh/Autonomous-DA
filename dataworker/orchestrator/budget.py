"""Budgets: pure arithmetic over a small usage record that lives in graph state.

The usage record is persisted by the checkpointer, so the tracker keeps no state of its own:
a resumed run continues from the stored numbers. Wall-clock is the sum of node durations, not
`now - start`, so time a crashed or paused (awaiting clarification) run sat idle is not charged.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from dataworker.llm.cost import CostMeter, current_cost_meter


class BudgetReason(enum.StrEnum):
    STEPS = "steps"
    TIME = "time"
    TOKENS = "tokens"
    RETRIES = "retries"
    COST = "cost_budget_exhausted"


class BudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=40, gt=0)
    max_seconds: float = Field(default=600.0, gt=0)
    max_tokens: int = Field(default=500_000, gt=0)
    # Dollars for the whole run (every tier). None: no dollar budget, behaviour unchanged. A model
    # with no price makes the cost unknown: only the token budget is enforced then.
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_retries_per_phase: int = Field(default=2, ge=0)
    max_retries_total: int = Field(default=4, ge=0)
    max_clarifications: int = Field(default=2, ge=0)


class BudgetUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: int = 0
    elapsed_s: float = 0.0
    tokens: int = 0
    # Dollars, kept only when a cost meter is attached (`max_cost_usd`): the sum of priced calls.
    cost_usd: float = Field(default=0.0, ge=0)
    cost_unpriced: bool = False  # a call used a model with no price: cost is unknown
    cost_metered: bool = False
    retries_total: int = 0
    # Keyed by the phase being re-entered (plan / execute), so each loop is bounded separately.
    retries_by_phase: dict[str, int] = Field(default_factory=dict, max_length=16)


class BudgetExceeded(Exception):
    def __init__(self, reason: BudgetReason, detail: str) -> None:
        super().__init__(f"{reason.value} budget exceeded: {detail}")
        self.reason = reason
        self.detail = detail


class BudgetTracker:
    def __init__(
        self,
        config: BudgetConfig,
        clock: Callable[[], float] = time.monotonic,
        cost_meter: CostMeter | None = None,
    ) -> None:
        self.config = config
        self._clock = clock
        # Without an explicit meter, the one in scope when the graph is built (`cost_scope`).
        self.cost_meter = cost_meter if cost_meter is not None else current_cost_meter()

    def now(self) -> float:
        return self._clock()

    def record_step(self, usage: BudgetUsage, *, started_at: float, tokens: int = 0) -> BudgetUsage:
        update: dict[str, object] = {
            "steps": usage.steps + 1,
            "elapsed_s": usage.elapsed_s + max(0.0, self._clock() - started_at),
            "tokens": usage.tokens + max(0, tokens),
        }
        if self.cost_meter is not None:  # dollars of every call made since the last step
            cost, unknown = self.cost_meter.charge(usage.cost_usd)
            update.update(
                cost_usd=cost, cost_unpriced=usage.cost_unpriced or unknown, cost_metered=True
            )
        return usage.model_copy(update=update)

    def exhausted(self, usage: BudgetUsage) -> BudgetReason | None:
        """First budget that is used up; checked between nodes so a node is never cut midway."""
        c = self.config
        if usage.steps >= c.max_steps:
            return BudgetReason.STEPS
        if usage.elapsed_s >= c.max_seconds:
            return BudgetReason.TIME
        if usage.tokens >= c.max_tokens:
            return BudgetReason.TOKENS
        if (
            c.max_cost_usd is not None
            and not usage.cost_unpriced  # unknown cost: tokens are the only dollar proxy left
            and usage.cost_usd >= c.max_cost_usd
        ):
            return BudgetReason.COST
        return None

    def check(self, usage: BudgetUsage) -> None:
        if (reason := self.exhausted(usage)) is not None:
            raise BudgetExceeded(reason, f"usage={usage.model_dump()}")

    def can_retry(self, usage: BudgetUsage, phase: str) -> bool:
        return (
            usage.retries_total < self.config.max_retries_total
            and usage.retries_by_phase.get(phase, 0) < self.config.max_retries_per_phase
        )

    def record_retry(self, usage: BudgetUsage, phase: str) -> BudgetUsage:
        if not self.can_retry(usage, phase):
            raise BudgetExceeded(
                BudgetReason.RETRIES,
                f"{phase}: {usage.retries_by_phase.get(phase, 0)} per-phase, "
                f"{usage.retries_total} total",
            )
        by_phase = {**usage.retries_by_phase, phase: usage.retries_by_phase.get(phase, 0) + 1}
        return usage.model_copy(
            update={"retries_total": usage.retries_total + 1, "retries_by_phase": by_phase}
        )
