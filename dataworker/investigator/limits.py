"""Per-investigation call limits enforced at the gateway (ADA-191).

`SqlCallLimit` is a `PolicyGateway` hook that counts the data-reading tool calls of ONE
investigation and refuses the call after `max_calls`. `build_investigator` installs one per
investigator (from `InvestigatorConfig.max_sql_calls`), so the cap holds whatever tools the
registry offers and however many investigators share the run's gateway.

`RunCallBudgetHook` is the run-wide counterpart: the per-tool limits of `ToolBudget`
(`toolset.TOOL_CALL_LIMITS`) applied across all investigators of a run through one shared
`RunContext`, because each investigator has its own context for its own limits.
"""

from __future__ import annotations

import threading
from collections.abc import Collection

from pydantic import BaseModel

from dataworker.tools.context import RunContext
from dataworker.tools.gateway import HookDenial
from dataworker.tools.spec import Phase, ToolSpec

SQL_CALL_TOOLS = frozenset({"execute_sql", "sample_table", "count_rows_where", "distinct_values"})
SQL_CALL_LIMIT_CODE = "sql_call_limit"


class SqlCallLimit:
    """Counts (and optionally caps) the data-reading calls of one investigation. Thread-safe;
    `reset()` starts a new investigation on the same instance."""

    def __init__(
        self, max_calls: int | None = None, tools: Collection[str] = SQL_CALL_TOOLS
    ) -> None:
        self.max_calls = max_calls
        self.tools = frozenset(tools)
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def reset(self) -> None:
        with self._lock:
            self._used = 0

    def restore(self, used: int) -> None:
        """Continue an investigation from a checkpoint: `used` calls were already made."""
        with self._lock:
            self._used = used

    def __call__(self, spec: ToolSpec, args: BaseModel, ctx: RunContext) -> HookDenial | None:
        if spec.name not in self.tools:
            return None
        with self._lock:
            if self.max_calls is not None and self._used >= self.max_calls:
                refused = True
            else:
                refused = False
                self._used += 1
        if not refused:
            return None
        return HookDenial(
            SQL_CALL_LIMIT_CODE,
            f"This investigation has used its {self.max_calls} data queries.",
            repairable=False,
            hint="No more queries: record findings from the artifacts you already have "
            "(record_finding) and give your final answer.",
        )


class RunCallBudgetHook:
    """Charges every allowed call against one shared, run-wide `RunContext` (so the per-run
    tool limits hold across parallel investigators) and refuses calls it cannot afford."""

    def __init__(self, shared: RunContext, phase: Phase = Phase.EXECUTE) -> None:
        self.shared = shared
        self.phase = phase.value
        self._lock = threading.Lock()

    def __call__(self, spec: ToolSpec, args: BaseModel, ctx: RunContext) -> str | None:
        with self._lock:  # check + charge atomically: two agents must not both take the last call
            reason = self.shared.check_budget(spec.name, self.phase)
            if reason is None:
                self.shared.charge_call(spec.name, self.phase)
            return reason


__all__ = ["SQL_CALL_LIMIT_CODE", "SQL_CALL_TOOLS", "RunCallBudgetHook", "SqlCallLimit"]
