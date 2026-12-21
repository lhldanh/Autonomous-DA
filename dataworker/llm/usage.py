"""Usage accounting: one event per model call, aggregated per run.

The events layer can later implement `UsageRecorder` to persist events; until then
`InMemoryUsageRecorder` is enough for tests, eval and local runs.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult

from dataworker.llm.tiers import PriceTable, TierUsage, UsageRow, summarize_by_tier


@dataclass(frozen=True, slots=True)
class UsageEvent:
    run_id: str  # placeholder for the future agent_run id
    caller: str  # label of the calling node/agent, e.g. "planner"
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float  # wall time of the whole call, including retries and backoff
    attempts: int
    success: bool = True
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class UsageTotals:
    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@runtime_checkable
class UsageRecorder(Protocol):
    def record(self, event: UsageEvent) -> None: ...


class InMemoryUsageRecorder:
    def __init__(self) -> None:
        self._events: list[UsageEvent] = []
        self._lock = threading.Lock()

    def record(self, event: UsageEvent) -> None:
        with self._lock:
            self._events.append(event)

    @property
    def events(self) -> list[UsageEvent]:
        with self._lock:
            return list(self._events)

    def totals(self, run_id: str | None = None) -> UsageTotals:
        return _sum(e for e in self.events if run_id is None or e.run_id == run_id)

    def by_run(self) -> dict[str, UsageTotals]:
        groups: dict[str, list[UsageEvent]] = defaultdict(list)
        for e in self.events:
            groups[e.run_id].append(e)
        return {run: _sum(es) for run, es in groups.items()}

    def by_caller(self, run_id: str) -> dict[str, UsageTotals]:
        groups: dict[str, list[UsageEvent]] = defaultdict(list)
        for e in self.events:
            if e.run_id == run_id:
                groups[e.caller].append(e)
        return {c: _sum(es) for c, es in groups.items()}

    def by_tier(
        self, run_id: str | None = None, prices: PriceTable | None = None
    ) -> dict[str, TierUsage]:
        """Tokens and cost per tier for one run (or all), using the model each call recorded."""
        return summarize_by_tier(
            usage_rows(e for e in self.events if run_id is None or e.run_id == run_id), prices
        )


def _sum(events) -> UsageTotals:
    calls = failed = tin = tout = 0
    latency = 0.0
    for e in events:
        calls += 1
        failed += 0 if e.success else 1
        tin += e.input_tokens
        tout += e.output_tokens
        latency += e.latency_s
    return UsageTotals(calls, failed, tin, tout, latency)


def extract_token_counts(result: ChatResult) -> tuple[int, int]:
    """Sum (input, output) tokens across generations.

    Prefers LangChain's normalized `usage_metadata`; falls back to the OpenAI-style
    `response_metadata["token_usage"]`. Missing data counts as zero.
    """
    tin = tout = 0
    for gen in result.generations:
        msg = gen.message if hasattr(gen, "message") else None
        if not isinstance(msg, AIMessage):
            continue
        if msg.usage_metadata:
            tin += int(msg.usage_metadata.get("input_tokens", 0))
            tout += int(msg.usage_metadata.get("output_tokens", 0))
            continue
        usage = msg.response_metadata.get("token_usage") or {}
        tin += int(usage.get("prompt_tokens", 0))
        tout += int(usage.get("completion_tokens", 0))
    return tin, tout


def usage_rows(events: Iterable[UsageEvent]) -> list[UsageRow]:
    return [UsageRow(e.caller, e.model, e.input_tokens, e.output_tokens) for e in events]
