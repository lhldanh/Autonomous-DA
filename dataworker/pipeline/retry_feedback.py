"""What verification rejected, kept for the next attempt at the same question.

A rejected step is re-run (RETRY_EXECUTE) or re-planned (REPLAN). Either way the next investigator
must be told why the last result was rejected and must not run the same query again: a retry that
repeats an identical failing query spends the round on the same defect. `RetryFeedback` is written
by the verify node and read by the brief assembler.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from dataworker.text2sql.text import tokenize

MAX_LINE = 200
MAX_REASONS = 2
SAME_QUESTION = 0.5  # share of the smaller token set two step descriptions must have in common


def sql_hash(sql: str) -> str:
    """Hash of a statement that ignores case, whitespace and a trailing semicolon."""
    text = re.sub(r"\s+", " ", sql).strip().rstrip(";").strip().lower()
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _clip(text: str, n: int = MAX_LINE) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


@dataclass(frozen=True)
class Rejection:
    step_id: str
    tokens: frozenset[str]
    reason: str
    sql_hashes: frozenset[str]
    sql: str


class RetryFeedback:
    def __init__(self) -> None:
        self._items: list[Rejection] = []
        self._lock = threading.Lock()

    def record(self, step_id: str, description: str, reason: str, sql: Sequence[str] = ()) -> bool:
        """Note that `step_id`'s result was rejected for `reason`. True when every query behind
        the rejected result was already rejected for this step before: the retry repeated it."""
        hashes = frozenset(sql_hash(s) for s in sql if s and s.strip())
        with self._lock:
            before = {h for r in self._items if r.step_id == step_id for h in r.sql_hashes}
            self._items.append(
                Rejection(
                    step_id,
                    frozenset(tokenize(description)),
                    reason,
                    hashes,
                    next((s for s in sql if s and s.strip()), ""),
                )
            )
        return bool(hashes) and hashes <= before

    def lines_for(self, step_id: str, description: str) -> list[str]:
        """Brief lines for a step: the reasons it (or a step of an earlier plan that asked the
        same question) was rejected for, and the query not to run again."""
        want = frozenset(tokenize(description))
        with self._lock:
            mine = [r for r in self._items if self._same(r, step_id, want)]
        if not mine:
            return []
        out = [
            _clip(f"An earlier attempt at this question was rejected by verification: {r.reason}")
            for r in mine[-MAX_REASONS:]
        ]
        last = next((r for r in reversed(mine) if r.sql), None)
        if last is not None:
            out.append(_clip(f"Fix that defect; do not run this rejected query again: {last.sql}"))
        return out

    @staticmethod
    def _same(r: Rejection, step_id: str, want: frozenset[str]) -> bool:
        if r.step_id == step_id:
            return True
        small = min(len(r.tokens), len(want))
        return small > 0 and len(r.tokens & want) / small >= SAME_QUESTION


__all__ = ["RetryFeedback", "sql_hash"]
