"""Per-run state the gateway needs: budgets and counters. Kept free of LangGraph imports."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class ToolBudget(BaseModel):
    """Per-run limits. ``None`` means unlimited. Exceeding one rejects the call with a reason
    the agent can act on (it does not abort the run)."""

    max_calls_per_tool: dict[str, int] = Field(default_factory=dict)
    default_max_calls_per_tool: int | None = 50
    max_calls_per_phase: dict[str, int] = Field(default_factory=dict)
    default_max_calls_per_phase: int | None = 100
    max_total_calls: int | None = 300
    # Rows handed back across all tool results (a proxy for scan volume: the executor reports
    # retained rows, not rows scanned).
    max_rows_returned: int | None = 1_000_000
    max_wall_s: float | None = 1800.0


@dataclass(slots=True)
class RunContext:
    """Mutable counters for one run. Share one instance across all calls of the run."""

    run_id: str
    budget: ToolBudget = field(default_factory=ToolBudget)
    # Toolboxes the agent has loaded; ``None`` = all toolboxes are visible.
    loaded_toolboxes: set[str] | None = None
    clock: Callable[[], float] = time.monotonic
    started_at: float = field(init=False)
    calls_by_tool: Counter[str] = field(default_factory=Counter)
    calls_by_phase: Counter[str] = field(default_factory=Counter)
    total_calls: int = 0
    rows_returned: int = 0
    # call id -> fingerprint of the first call that used it (see ``PolicyGateway.call``).
    call_fingerprints: dict[str, str] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.started_at = self.clock()

    @property
    def elapsed_s(self) -> float:
        return self.clock() - self.started_at

    def check_budget(self, tool: str, phase: str) -> str | None:
        """Reason the call must be refused, or None. Does not change any counter."""
        b = self.budget
        with self._lock:
            if b.max_wall_s is not None and self.elapsed_s > b.max_wall_s:
                return f"the run's tool time budget ({b.max_wall_s:.0f}s) is used up"
            if b.max_total_calls is not None and self.total_calls >= b.max_total_calls:
                return f"the run's total tool-call budget ({b.max_total_calls}) is used up"
            per_tool = b.max_calls_per_tool.get(tool, b.default_max_calls_per_tool)
            if per_tool is not None and self.calls_by_tool[tool] >= per_tool:
                return f"the budget of {per_tool} calls to '{tool}' is used up"
            per_phase = b.max_calls_per_phase.get(phase, b.default_max_calls_per_phase)
            if per_phase is not None and self.calls_by_phase[phase] >= per_phase:
                return f"the budget of {per_phase} tool calls in the '{phase}' phase is used up"
            if b.max_rows_returned is not None and self.rows_returned >= b.max_rows_returned:
                return f"the row budget ({b.max_rows_returned} rows returned) is used up"
        return None

    def remaining_calls(self, tool: str, phase: str) -> int | None:
        """Calls left before a call-count budget refuses ``tool`` (the tightest of the per-tool,
        per-phase and total limits), or None when none of them applies."""
        b = self.budget
        with self._lock:
            left: list[int] = []
            per_tool = b.max_calls_per_tool.get(tool, b.default_max_calls_per_tool)
            if per_tool is not None:
                left.append(per_tool - self.calls_by_tool[tool])
            per_phase = b.max_calls_per_phase.get(phase, b.default_max_calls_per_phase)
            if per_phase is not None:
                left.append(per_phase - self.calls_by_phase[phase])
            if b.max_total_calls is not None:
                left.append(b.max_total_calls - self.total_calls)
        return max(min(left), 0) if left else None

    def charge_call(self, tool: str, phase: str) -> None:
        with self._lock:
            self.calls_by_tool[tool] += 1
            self.calls_by_phase[phase] += 1
            self.total_calls += 1

    def distinct_call_id(self, call_id: str, fingerprint: str) -> str:
        """``call_id`` unless an earlier call of this run used it for something different, in
        which case a suffix makes it unique. A replay of the same call keeps its id, so the event
        sink still deduplicates it, while a model that reuses an id cannot hide a second call."""
        with self._lock:
            first = self.call_fingerprints.setdefault(call_id, fingerprint)
            if first == fingerprint:
                return call_id
            return f"{call_id[:50]}~{fingerprint[:12]}"

    def charge_rows(self, rows: int) -> None:
        with self._lock:
            self.rows_returned += max(rows, 0)


class RunContextStore:
    """Hands out one :class:`RunContext` per run id (for graph nodes that only see a config)."""

    def __init__(self, budget: ToolBudget | None = None) -> None:
        self._budget = budget or ToolBudget()
        self._ctxs: dict[str, RunContext] = {}
        self._lock = threading.Lock()

    def get(self, run_id: str) -> RunContext:
        with self._lock:
            ctx = self._ctxs.get(run_id)
            if ctx is None:
                ctx = self._ctxs[run_id] = RunContext(run_id, self._budget.model_copy(deep=True))
            return ctx

    def drop(self, run_id: str) -> None:
        with self._lock:
            self._ctxs.pop(run_id, None)
