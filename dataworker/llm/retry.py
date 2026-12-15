"""Bounded retry with exponential backoff, full jitter and Retry-After support."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any

from dataworker.llm.errors import LLMError, LLMRetryExhausted

TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 5  # total attempts, including the first
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0  # cap on computed backoff
    max_retry_after_s: float = 60.0  # cap on a server-requested wait

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def is_transient(exc: BaseException) -> bool:
    """429, 408, 5xx, timeouts and connection errors are retryable; everything else is not.

    Duck-typed on purpose so this module needs no provider SDK (openai, httpx).
    """
    if isinstance(exc, LLMError):  # our own typed errors (queue timeout, ...) are final
        return False
    code = _status_code(exc)
    if code is not None:
        return code in TRANSIENT_STATUS or code >= 500
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    name = type(exc).__name__
    return "Timeout" in name or "ConnectError" in name or "ConnectionError" in name


def retry_after_seconds(exc: BaseException, now: Callable[[], float] = time.time) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP date) from an exception, if any."""
    headers: Any = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        pass
    try:
        when = parsedate_to_datetime(str(raw))
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, when.timestamp() - now())


def compute_delay(
    policy: RetryPolicy, failed_attempts: int, exc: BaseException, rng: random.Random
) -> float:
    """Delay before the next attempt. Retry-After wins over backoff (it is a floor we respect)."""
    hinted = retry_after_seconds(exc)
    if hinted is not None:
        return min(hinted, policy.max_retry_after_s)
    ceiling = min(policy.max_delay_s, policy.base_delay_s * 2 ** (failed_attempts - 1))
    return rng.uniform(0, ceiling)


def call_with_retry[T](
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    on_attempt: Callable[[int], None] | None = None,
) -> T:
    """Run `fn`, retrying transient errors. Non-transient errors propagate unchanged.

    Raises LLMRetryExhausted once `policy.max_attempts` transient failures occurred.
    `on_attempt(n)` is called before each attempt (1-based).
    """
    rng = rng or random.Random()
    attempt = 0
    while True:
        attempt += 1
        if on_attempt:
            on_attempt(attempt)
        try:
            return fn()
        except Exception as exc:
            if not is_transient(exc):
                raise
            if attempt >= policy.max_attempts:
                raise LLMRetryExhausted(attempt, exc) from exc
            sleep(compute_delay(policy, attempt, exc, rng))
