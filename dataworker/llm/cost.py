"""Cost meter: dollars spent by one run, fed by the usage events of its model calls.

``CostMeter`` is a ``UsageRecorder`` (every ``ManagedChatModel`` that carries it reports to it)
that prices each call with the ``PriceTable``. It also gates calls: ``admit`` refuses the next
call once the run's dollars (or the calling investigator's share) are used up.

A model with no price makes the meter ``unknown``: the call is logged as a ``cost_unpriced``
event once per model, dollar enforcement switches off for the rest of the run (the token budget
still applies), and nothing is treated as free. ``spent_usd`` then only sums the priced calls.

The meter lives for one run in one process. ``charge`` folds what accrued since the last call
into the dollars kept in the run's graph state (``BudgetUsage.cost_usd``), so a resumed run
continues from the stored number, not from zero.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from dataworker.events.tagging import current_agent_run_id
from dataworker.llm.errors import CostBudgetExceeded
from dataworker.llm.tiers import PriceTable, UsageRow, summarize_by_tier
from dataworker.llm.usage import UsageEvent

EventHook = Callable[[str, dict[str, Any]], None]  # (kind, payload)


@dataclass(frozen=True, slots=True)
class CostSnapshot:
    spent_usd: float  # priced calls only when `status == "unknown"`
    max_usd: float | None
    remaining_usd: float | None  # None: no limit, or unknown (not enforced)
    status: str  # "ok" | "unknown"
    by_tier: dict[str, dict[str, Any]] = field(default_factory=dict)
    unpriced_models: tuple[str, ...] = ()

    def as_payload(self) -> dict[str, Any]:
        return {
            "spent_usd": round(self.spent_usd, 6),
            "max_usd": self.max_usd,
            "remaining_usd": None if self.remaining_usd is None else round(self.remaining_usd, 6),
            "status": self.status,
            "by_tier": self.by_tier,
            "unpriced_models": list(self.unpriced_models),
        }


class CostMeter:
    def __init__(
        self,
        max_usd: float | None = None,
        prices: PriceTable | None = None,
        *,
        on_event: EventHook | None = None,
    ) -> None:
        self.max_usd = max_usd
        self.prices = prices or PriceTable()
        self._on_event = on_event
        self._lock = threading.Lock()
        self._rows: list[UsageRow] = []
        self._total = 0.0  # priced calls recorded by this process
        self._charged = 0.0  # the part of `_total` already folded into graph state
        self._base = 0.0  # dollars spent before this process (resume)
        self._unpriced: set[str] = set()
        self._prior_unpriced = False  # the stored run (before this process) saw an unpriced call
        self._agent_spent: dict[str, float] = {}
        self._agent_caps: dict[str, float] = {}
        self._enforcing = True

    # -- recording ------------------------------------------------------------------------
    def record(self, event: UsageEvent) -> None:
        cost = self.prices.cost(event.model, event.input_tokens, event.output_tokens)
        agent = current_agent_run_id()
        with self._lock:
            self._rows.append(
                UsageRow(event.caller, event.model, event.input_tokens, event.output_tokens)
            )
            if cost is None:
                new = self._mark_unpriced(event.model, event.caller)
            else:
                new = False
                self._total += cost
                if agent is not None:
                    self._agent_spent[agent] = self._agent_spent.get(agent, 0.0) + cost
        if new:
            self._notify_unpriced(event.model, event.caller)

    def _mark_unpriced(self, model: str | None, caller: str) -> bool:
        name = model or "unknown"
        if name in self._unpriced:
            return False
        self._unpriced.add(name)
        return True

    def _notify_unpriced(self, model: str | None, caller: str) -> None:
        if self._on_event is not None:
            self._on_event(
                "cost_unpriced",
                {
                    "model": model or "unknown",
                    "caller": caller,
                    "enforcement": "tokens_only",
                    "max_usd": self.max_usd,
                },
            )

    # -- reading --------------------------------------------------------------------------
    @property
    def unknown(self) -> bool:
        with self._lock:
            return self._unknown()

    def _unknown(self) -> bool:
        return bool(self._unpriced) or self._prior_unpriced

    def spent(self) -> float:
        with self._lock:
            return self._base + self._total

    def remaining(self) -> float | None:
        """Dollars left, or None when there is no limit or the cost is unknown."""
        with self._lock:
            if self.max_usd is None or self._unknown():
                return None
            return max(0.0, self.max_usd - (self._base + self._total))

    def exhausted(self) -> bool:
        with self._lock:
            return self._enforcing and self._run_over()

    def _run_over(self) -> bool:
        return (
            self.max_usd is not None
            and not self._unknown()
            and self._base + self._total >= self.max_usd
        )

    def agent_spent(self, agent_id: str) -> float:
        with self._lock:
            return self._agent_spent.get(agent_id, 0.0)

    def snapshot(self) -> CostSnapshot:
        with self._lock:
            rows = list(self._rows)
            unknown = self._unknown()
            spent = self._base + self._total
            unpriced = tuple(sorted(self._unpriced))
        by_tier = {
            tier: {
                "calls": u.calls,
                "tokens": u.total_tokens,
                "cost_usd": None if u.cost_usd is None else round(u.cost_usd, 6),
            }
            for tier, u in summarize_by_tier(rows, self.prices).items()
        }
        remaining = None
        if self.max_usd is not None and not unknown:
            remaining = max(0.0, self.max_usd - spent)
        return CostSnapshot(
            spent, self.max_usd, remaining, "unknown" if unknown else "ok", by_tier, unpriced
        )

    # -- enforcement ----------------------------------------------------------------------
    def set_agent_cap(self, agent_id: str, cap_usd: float | None) -> None:
        """The dollars this investigator may spend (its grant from the wave's pool)."""
        with self._lock:
            if cap_usd is None:
                self._agent_caps.pop(agent_id, None)
            else:
                self._agent_caps[agent_id] = cap_usd

    def agent_over(self, agent_id: str | None) -> bool:
        """True when the run's dollars or this agent's share are used up (checked by the
        investigator loop between model calls)."""
        with self._lock:
            if not self._enforcing:
                return False
            if self._run_over():
                return True
            cap = self._agent_caps.get(agent_id) if agent_id else None
            return (
                cap is not None
                and not self._unknown()
                and self._agent_spent.get(agent_id or "", 0.0) >= cap
            )

    def admit(self, model: str | None, caller: str) -> None:
        """Called before each model call. Raises `CostBudgetExceeded` when no dollars are left."""
        agent = current_agent_run_id()
        new = False
        with self._lock:
            if self.prices.price(model) is None:
                new = self._mark_unpriced(model, caller)
            if self._enforcing and self._run_over():
                raise CostBudgetExceeded(self._base + self._total, self.max_usd or 0.0)
            cap = self._agent_caps.get(agent) if agent else None
            if (
                self._enforcing
                and cap is not None
                and not self._unknown()
                and self._agent_spent.get(agent or "", 0.0) >= cap
            ):
                raise CostBudgetExceeded(self._agent_spent[agent or ""], cap, scope="agent")
        if new:
            self._notify_unpriced(model, caller)

    def suspend(self) -> None:
        """Stop gating calls: the report must always get written, whatever it costs."""
        with self._lock:
            self._enforcing = False

    # -- graph state ----------------------------------------------------------------------
    def rebase(self, prior_usd: float, *, unpriced: bool = False) -> None:
        """Start from `prior_usd` already recorded in graph state (a resumed run). `unpriced`:
        the stored run already ran an unpriced model, so its dollars are only a lower bound and
        enforcement stays off, as it was before the restart."""
        with self._lock:
            self._base = prior_usd - self._charged
            self._prior_unpriced = self._prior_unpriced or unpriced

    def charge(self, prior_usd: float) -> tuple[float, bool]:
        """Fold what accrued since the last charge into `prior_usd`; returns the new total and
        whether the cost is unknown."""
        with self._lock:
            new = prior_usd + (self._total - self._charged)
            self._charged = self._total
            self._base = new - self._total
            return new, self._unknown()


_CURRENT: ContextVar[CostMeter | None] = ContextVar("dataworker_cost_meter", default=None)


def current_cost_meter() -> CostMeter | None:
    return _CURRENT.get()


@contextmanager
def cost_scope(meter: CostMeter | None) -> Iterator[None]:
    """The meter that `BudgetTracker` (at construction) and the investigator loop consult."""
    token = _CURRENT.set(meter)
    try:
        yield
    finally:
        _CURRENT.reset(token)
