"""Optional EXPLAIN-based cost gate: an interface plus one simple plan-text implementation."""

from __future__ import annotations

import re
from typing import Protocol

from dataworker.connectors.base import ExplainResult

_ROWS = re.compile(r"rowCount=(\d+(?:\.\d+)?(?:[eE]\+?\d+)?)")
_BYTES = re.compile(r"sizeInBytes=(\d+(?:\.\d+)?)\s*([KMGT]?i?B)", re.IGNORECASE)
_UNITS = {"B": 1, "KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30, "TB": 1 << 40}


class CostGate(Protocol):
    def check(self, sql: str, plan: ExplainResult) -> str | None:
        """Return a human-readable reason to refuse the query, or ``None`` to allow it."""
        ...


class PlanStatsCostGate:
    """Refuse queries whose plan *claims* more rows/bytes than the limits.

    Only helps when the plan carries statistics (Spark ``EXPLAIN COST`` style
    ``Statistics(sizeInBytes=..., rowCount=...)``). Plans without numbers always pass: the
    timeout and row cap remain the real guards, this just fails obviously huge scans early.
    """

    def __init__(self, *, max_rows: int | None = None, max_bytes: int | None = None) -> None:
        self.max_rows = max_rows
        self.max_bytes = max_bytes

    def check(self, sql: str, plan: ExplainResult) -> str | None:
        if self.max_rows is not None:
            rows = max((float(m) for m in _ROWS.findall(plan.plan)), default=None)
            if rows is not None and rows > self.max_rows:
                return f"estimated {rows:,.0f} rows scanned exceeds the limit of {self.max_rows:,}"
        if self.max_bytes is not None:
            sizes = [
                float(n) * _UNITS[u.upper().replace("I", "")] for n, u in _BYTES.findall(plan.plan)
            ]
            if sizes and max(sizes) > self.max_bytes:
                return f"estimated {max(sizes):,.0f} bytes exceeds the limit of {self.max_bytes:,}"
        return None
