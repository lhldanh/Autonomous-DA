"""Process-wide LLM call queue: concurrency cap, requests/tokens per minute, 429 backoff.

One ``LlmCallQueue`` is shared by every model in the process (planner, critic, parallel
investigators) so they respect the provider's limits together instead of each retrying alone.

* Admission is strictly ordered: lowest ``priority`` number first, FIFO within a priority. Only
  the head of the line may take a slot, so a big request cannot be overtaken forever by small ones.
* A call needs a free concurrency slot, one request in the requests-per-minute bucket and
  (estimated) tokens in the tokens-per-minute bucket. Buckets refill continuously.
* On 429/503 the queue honours ``Retry-After`` / ``x-ratelimit-reset-*`` (else exponential backoff
  with full jitter), pauses *all* admissions for that long (the limit is shared) and retries. The
  backoff sleep happens outside the slot. Other transient errors are left to the caller's retry.
* Waiting is bounded (``max_wait_s`` -> :class:`LlmQueueTimeout`) and cancellable
  (``cancel_run`` drops that run's waiting calls with :class:`LlmQueueCancelled`;
  ``cancel_agent`` does the same for one agent run, so one investigator that timed out or was
  cancelled loses its queued calls while its siblings' calls carry on).

Threads only (the codebase is sync). The clock, sleep, RNG and condition wait are injectable so
tests need no real time. See ``docs/llm-queue-and-cost.md``.
"""

from __future__ import annotations

import contextlib
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from dataworker.llm.errors import LLMError, LLMRetryExhausted
from dataworker.llm.retry import RetryPolicy, retry_after_seconds

if TYPE_CHECKING:
    from dataworker.config import Settings

RATE_LIMIT_STATUS = frozenset({429, 503})


class LlmQueueTimeout(LLMError):
    """The call waited longer than ``max_wait_s`` for a slot or rate-limit budget."""

    def __init__(self, waited_s: float, max_wait_s: float, depth: int) -> None:
        super().__init__(
            f"LLM call waited {waited_s:.1f}s (limit {max_wait_s:.1f}s) in the queue "
            f"behind {depth} other call(s)"
        )
        self.waited_s = waited_s
        self.max_wait_s = max_wait_s
        self.depth = depth


class LlmQueueCancelled(LLMError):
    """The run was cancelled while this call was waiting (or before it started)."""

    def __init__(self, run_id: str, agent_id: str | None = None) -> None:
        who = f"agent {agent_id!r} of run {run_id!r}" if agent_id else f"run {run_id!r}"
        super().__init__(f"{who} was cancelled; LLM call dropped")
        self.run_id = run_id
        self.agent_id = agent_id


class Priority(IntEnum):
    """Lower runs first. Planner calls unblock everything downstream, so they go first."""

    PLANNER = 0
    CRITIC = 1
    INVESTIGATOR = 2
    BACKGROUND = 3


_CALLER_PRIORITY = {
    "planner": Priority.PLANNER,
    "clarifier": Priority.PLANNER,
    "critic": Priority.CRITIC,
    "verifier": Priority.CRITIC,
    "reporter": Priority.CRITIC,
    "investigator": Priority.INVESTIGATOR,
}


def priority_for_caller(caller: str) -> int:
    """Map a caller label (``planner``, ``investigator-3``, ...) to a priority."""
    label = caller.lower()
    for prefix, prio in _CALLER_PRIORITY.items():
        if label.startswith(prefix):
            return int(prio)
    return int(Priority.INVESTIGATOR)


@dataclass(frozen=True, slots=True)
class QueueConfig:
    max_concurrent: int = 4
    requests_per_minute: float | None = None  # None: not limited
    tokens_per_minute: float | None = None
    max_wait_s: float = 120.0  # bound on the time one admission may wait
    # attempts/backoff for the 429/503 retries the queue owns
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if self.max_wait_s <= 0:
            raise ValueError("max_wait_s must be > 0")
        for name in ("requests_per_minute", "tokens_per_minute"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0 or None")


class _Bucket:
    """Token bucket holding up to one minute of budget. May go negative (token debt)."""

    def __init__(self, per_minute: float, now: float) -> None:
        self.capacity = per_minute
        self.rate = per_minute / 60.0
        self.level = per_minute
        self.updated = now

    def _refill(self, now: float) -> None:
        if now > self.updated:
            self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
        self.updated = now

    def wait_for(self, amount: float, now: float) -> float:
        """Seconds until ``amount`` can be taken (0 if now). Oversized asks need a full bucket."""
        self._refill(now)
        need = min(amount, self.capacity)
        return 0.0 if self.level >= need else (need - self.level) / self.rate

    def take(self, amount: float, now: float) -> None:
        self._refill(now)
        self.level -= amount


@dataclass(slots=True, eq=False)
class _Ticket:
    seq: int
    run_id: str
    caller: str
    priority: int
    est_tokens: int
    agent_id: str | None = None


@dataclass(slots=True)
class QueueStats:
    calls: int = 0  # admissions that ran
    retries: int = 0  # 429/503 retries
    rate_limited: int = 0
    timeouts: int = 0
    cancelled: int = 0
    total_wait_s: float = 0.0
    max_wait_s: float = 0.0
    max_depth: int = 0
    depth: int = 0  # waiting now
    active: int = 0  # running now
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "retries": self.retries,
            "rate_limited": self.rate_limited,
            "timeouts": self.timeouts,
            "cancelled": self.cancelled,
            "total_wait_s": round(self.total_wait_s, 3),
            "max_wait_s": round(self.max_wait_s, 3),
            "max_depth": self.max_depth,
            "depth": self.depth,
            "active": self.active,
        }


_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")
_UNIT_S = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_duration(text: str) -> float | None:
    """Parse a reset header: ``1s``, ``20ms``, ``6m0s``, ``1h2m``, or plain seconds."""
    raw = text.strip().lower()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    parts = _DURATION.findall(raw)
    if not parts or "".join(n + u for n, u in parts) != raw:
        return None
    return sum(float(n) * _UNIT_S[u] for n, u in parts)


def rate_limit_hint(exc: BaseException) -> float | None:
    """Seconds the server asks us to wait: Retry-After first, then ``retry-after-ms``, then the
    ``x-ratelimit-reset-requests|tokens`` headers (the larger of the two)."""
    hinted = retry_after_seconds(exc)
    if hinted is not None:
        return hinted
    headers: Any = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None

    def get(name: str) -> str | None:
        try:
            value = headers.get(name)
        except AttributeError:
            return None
        return None if value is None else str(value)

    ms = get("retry-after-ms")
    if ms is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    resets = [
        d
        for name in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
        if (raw := get(name)) is not None and (d := parse_duration(raw)) is not None
    ]
    return max(resets) if resets else None


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def is_rate_limited(exc: BaseException) -> bool:
    return _status_code(exc) in RATE_LIMIT_STATUS


EventCallback = Callable[[dict[str, Any]], None]


class LlmCallQueue:
    def __init__(
        self,
        config: QueueConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        wait: Callable[[threading.Condition, float], None] | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config or QueueConfig()
        self._clock = clock
        self._sleep = sleep
        self._rng = rng or random.Random()
        # How a waiter blocks. Tests inject one that advances a fake clock instead of sleeping.
        self._wait = wait or (lambda cond, timeout: cond.wait(timeout))
        self._on_event = on_event
        self._cond = threading.Condition()
        self._lanes: dict[int, deque[_Ticket]] = {}
        self._seq = 0
        self._active = 0
        self._blocked_until = 0.0  # global pause after a 429
        self._cancelled: set[str] = set()
        self._cancelled_agents: dict[str, str] = {}  # agent_run id -> run id
        now = clock()
        cfg = self.config
        self._req = _Bucket(cfg.requests_per_minute, now) if cfg.requests_per_minute else None
        self._tok = _Bucket(cfg.tokens_per_minute, now) if cfg.tokens_per_minute else None
        self._stats = QueueStats()

    # -- public ----------------------------------------------------------------------------

    def call[T](
        self,
        fn: Callable[[], T],
        *,
        run_id: str = "unattributed",
        caller: str = "unlabeled",
        priority: int | None = None,
        est_tokens: int = 0,
        actual_tokens: Callable[[T], int | None] | None = None,
        agent_id: str | None = None,
    ) -> T:
        """Run ``fn`` (one provider request) under the queue's limits.

        Retries 429/503 up to ``config.retry.max_attempts`` (then ``LLMRetryExhausted``); any
        other exception propagates unchanged. ``actual_tokens(result)`` trues up the token bucket.
        ``agent_id`` (an ``agent_run`` id) tags the call so ``cancel_agent`` can drop it.
        """
        prio = priority_for_caller(caller) if priority is None else priority
        policy = self.config.retry
        attempt = 0
        while True:
            attempt += 1
            waited = self._admit(run_id, caller, prio, est_tokens, agent_id)
            try:
                result = fn()
            except Exception as exc:
                self._release()
                if not is_rate_limited(exc):
                    raise
                delay = self._on_rate_limited(exc, policy, attempt)
                self._emit("rate_limited", run_id, caller, prio, attempt=attempt, delay_s=delay)
                if attempt >= policy.max_attempts:
                    raise LLMRetryExhausted(attempt, exc) from exc
                with self._cond:
                    self._stats.retries += 1
                self._sleep(delay)
                continue
            except BaseException:  # not an Exception (interrupt, exit): the slot still frees
                self._release()
                raise
            self._release()
            if actual_tokens is not None and self._tok is not None:
                actual = actual_tokens(result)
                if actual is not None:
                    with self._cond:
                        self._tok.take(actual - est_tokens, self._clock())
                        self._cond.notify_all()
            self._emit("completed", run_id, caller, prio, attempt=attempt, wait_s=waited)
            return result

    def cancel_run(self, run_id: str) -> None:
        """Drop this run's waiting calls and refuse its future ones until ``clear_run``."""
        with self._cond:
            self._cancelled.add(run_id)
            self._cond.notify_all()

    def cancel_agent(self, agent_id: str, run_id: str = "") -> None:
        """Drop this agent run's waiting calls and refuse its future ones until ``clear_agent``
        (or ``clear_run`` of ``run_id``). Other agents of the same run are not affected. A call
        already sent to the provider is not interrupted; it finishes and its result is unused."""
        with self._cond:
            self._cancelled_agents[agent_id] = run_id
            self._cond.notify_all()

    def clear_agent(self, agent_id: str) -> None:
        with self._cond:
            self._cancelled_agents.pop(agent_id, None)

    def clear_run(self, run_id: str) -> None:
        with self._cond:
            self._cancelled.discard(run_id)
            for agent in [a for a, r in self._cancelled_agents.items() if r == run_id]:
                del self._cancelled_agents[agent]

    def stats(self) -> dict[str, Any]:
        with self._cond:
            self._stats.depth = self._depth()
            self._stats.active = self._active
            return self._stats.as_dict()

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> LlmCallQueue:
        return cls(
            QueueConfig(
                max_concurrent=settings.llm_max_concurrency,
                requests_per_minute=settings.llm_requests_per_minute,
                tokens_per_minute=settings.llm_tokens_per_minute,
                max_wait_s=settings.llm_queue_max_wait_s,
                retry=RetryPolicy(
                    max_attempts=settings.llm_max_attempts,
                    base_delay_s=settings.llm_backoff_base_s,
                    max_delay_s=settings.llm_backoff_max_s,
                ),
            ),
            **kwargs,
        )

    # -- internals -------------------------------------------------------------------------

    def _depth(self) -> int:
        return sum(len(q) for q in self._lanes.values())

    def _head(self) -> _Ticket | None:
        for prio in sorted(self._lanes):
            if self._lanes[prio]:
                return self._lanes[prio][0]
        return None

    def _delay_for(self, ticket: _Ticket, now: float) -> float | None:
        """None: no free slot (wait for a release). Else seconds until the head may run."""
        if self._active >= self.config.max_concurrent:
            return None
        delay = max(0.0, self._blocked_until - now)
        if self._req is not None:
            delay = max(delay, self._req.wait_for(1, now))
        if self._tok is not None and ticket.est_tokens > 0:
            delay = max(delay, self._tok.wait_for(ticket.est_tokens, now))
        return delay

    def _is_cancelled(self, run_id: str, agent_id: str | None) -> bool:
        return run_id in self._cancelled or (
            agent_id is not None and agent_id in self._cancelled_agents
        )

    def _admit(
        self,
        run_id: str,
        caller: str,
        priority: int,
        est_tokens: int,
        agent_id: str | None = None,
    ) -> float:
        cfg = self.config
        with self._cond:
            if self._is_cancelled(run_id, agent_id):
                self._stats.cancelled += 1
                raise LlmQueueCancelled(run_id, agent_id)
            self._seq += 1
            ticket = _Ticket(self._seq, run_id, caller, priority, est_tokens, agent_id)
            self._lanes.setdefault(priority, deque()).append(ticket)
            depth = self._depth()
            self._stats.max_depth = max(self._stats.max_depth, depth)
            start = self._clock()
            deadline = start + cfg.max_wait_s
            admitted = False
            try:
                while True:
                    now = self._clock()
                    if self._is_cancelled(run_id, agent_id):
                        self._stats.cancelled += 1
                        self._emit(
                            "cancelled",
                            run_id,
                            caller,
                            priority,
                            wait_s=now - start,
                            agent_id=agent_id,
                        )
                        raise LlmQueueCancelled(run_id, agent_id)
                    delay = None
                    if self._head() is ticket:
                        delay = self._delay_for(ticket, now)
                        if delay == 0.0:
                            break
                    remaining = deadline - now
                    if remaining <= 0:
                        self._stats.timeouts += 1
                        self._emit("timeout", run_id, caller, priority, wait_s=now - start)
                        raise LlmQueueTimeout(now - start, cfg.max_wait_s, depth - 1)
                    self._wait(self._cond, remaining if delay is None else min(remaining, delay))
                now = self._clock()
                self._lanes[priority].popleft()
                self._active += 1
                if self._req is not None:
                    self._req.take(1, now)
                if self._tok is not None:
                    self._tok.take(est_tokens, now)
                waited = now - start
                self._stats.calls += 1
                self._stats.total_wait_s += waited
                self._stats.max_wait_s = max(self._stats.max_wait_s, waited)
                admitted = True
                return waited
            finally:
                if not admitted:
                    with contextlib.suppress(ValueError):
                        self._lanes[priority].remove(ticket)
                self._cond.notify_all()  # the next in line may be head now

    def _release(self) -> None:
        with self._cond:
            self._active -= 1
            self._cond.notify_all()

    def _on_rate_limited(self, exc: BaseException, policy: RetryPolicy, attempt: int) -> float:
        hint = rate_limit_hint(exc)
        if hint is not None:
            delay = min(hint, policy.max_retry_after_s)
        else:
            ceiling = min(policy.max_delay_s, policy.base_delay_s * 2 ** (attempt - 1))
            delay = self._rng.uniform(0, ceiling)
        with self._cond:
            self._stats.rate_limited += 1
            self._blocked_until = max(self._blocked_until, self._clock() + delay)
        return delay

    def _emit(self, outcome: str, run_id: str, caller: str, priority: int, **fields: Any) -> None:
        if self._on_event is None:
            return
        with self._cond:  # re-entrant: `_admit` emits while holding it; others do not
            depth = self._depth()
        event = {
            "kind": "llm_queue",
            "outcome": outcome,
            "run_id": run_id,
            "caller": caller,
            "priority": priority,
            "queue_depth": depth,
            **{k: round(v, 3) if isinstance(v, float) else v for k, v in fields.items()},
        }
        with contextlib.suppress(Exception):  # metrics must never break a call
            self._on_event(event)


_shared: LlmCallQueue | None = None
_shared_lock = threading.Lock()


def shared_queue(settings: Settings, **kwargs: Any) -> LlmCallQueue:
    """The process-wide queue, built from settings on first use."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = LlmCallQueue.from_settings(settings, **kwargs)
        return _shared


def reset_shared_queue() -> None:
    global _shared
    with _shared_lock:
        _shared = None


def estimate_tokens(messages: list[Any]) -> int:
    """Cheap input-token estimate (~4 chars per token) used for the tokens-per-minute bucket."""
    chars = 0
    for m in messages:
        content = getattr(m, "content", "")
        chars += len(content) if isinstance(content, str) else len(str(content))
    return max(1, chars // 4)


def worst_case_latency_s(
    timeout_s: float, max_attempts: int, base_delay_s: float, max_delay_s: float
) -> float:
    """Upper bound of one logical LLM call with no queueing: every attempt times out and every
    backoff draws its ceiling. A 129 s call is
    one timeout + backoff + a slow second attempt."""
    backoff = sum(min(max_delay_s, base_delay_s * 2**i) for i in range(max_attempts - 1))
    return max_attempts * timeout_s + backoff
