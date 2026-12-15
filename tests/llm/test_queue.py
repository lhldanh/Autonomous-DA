"""LlmCallQueue: deterministic (fake clock/sleep/rng); concurrency tests use events, no sleeping."""

from __future__ import annotations

import random
import threading
from typing import Any

import pytest

from dataworker.llm import (
    LlmCallQueue,
    LlmQueueCancelled,
    LlmQueueTimeout,
    LLMRetryExhausted,
    QueueConfig,
    RetryPolicy,
)
from dataworker.llm.queue import (
    parse_duration,
    priority_for_caller,
    rate_limit_hint,
    worst_case_latency_s,
)
from tests.llm.conftest import FakeTime, HttpError

JOIN_S = 5.0  # safety net so a bug fails the test instead of hanging it


class Clocked:
    """Fake time whose cond-wait advances the clock instead of blocking."""

    def __init__(self) -> None:
        self.time = FakeTime()

    def wait(self, cond: threading.Condition, timeout: float) -> None:
        self.time.now += timeout

    def queue(self, config: QueueConfig | None = None, **kw: Any) -> LlmCallQueue:
        return LlmCallQueue(
            config,
            clock=self.time.clock,
            sleep=self.time.sleep,
            rng=random.Random(1),
            wait=self.wait,
            **kw,
        )


@pytest.fixture
def clocked() -> Clocked:
    return Clocked()


def test_requests_per_minute_paces_calls(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(requests_per_minute=60))  # bucket of 60, 1 per second
    for _ in range(60):
        q.call(lambda: None)
    assert clocked.time.now == 0  # the burst is free
    q.call(lambda: None)
    assert clocked.time.now == pytest.approx(1.0)
    q.call(lambda: None)
    assert clocked.time.now == pytest.approx(2.0)


def test_tokens_per_minute_and_true_up(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(tokens_per_minute=600))  # 10 tokens/s
    q.call(lambda: "x", est_tokens=600)
    assert clocked.time.now == 0
    q.call(lambda: "x", est_tokens=100)
    assert clocked.time.now == pytest.approx(10.0)  # waited for 100 tokens to refill
    # The call used 300, not the estimated 100: the extra 200 is charged as debt.
    q.call(lambda: "x", est_tokens=100, actual_tokens=lambda _: 300)
    before = clocked.time.now
    q.call(lambda: "x", est_tokens=100)
    assert clocked.time.now - before == pytest.approx(30.0)  # 200 debt + 100 request at 10/s


def test_oversized_request_needs_only_a_full_bucket(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(tokens_per_minute=100))
    q.call(lambda: None, est_tokens=10_000)  # larger than a minute's budget, bucket is full
    assert clocked.time.now == 0


def test_429_retry_after_is_honoured_and_pauses_everyone(clocked: Clocked) -> None:
    events: list[dict[str, Any]] = []
    q = clocked.queue(on_event=events.append)
    script: list[Any] = [HttpError(429, {"retry-after": "7"}), "ok"]

    def fn() -> str:
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    assert q.call(fn, run_id="r", caller="planner") == "ok"
    assert clocked.time.sleeps == [7.0]
    stats = q.stats()
    assert stats["retries"] == 1 and stats["rate_limited"] == 1
    assert [e["outcome"] for e in events] == ["rate_limited", "completed"]
    assert events[0]["delay_s"] == 7.0 and events[0]["caller"] == "planner"


def test_429_global_pause_delays_other_callers(clocked: Clocked) -> None:
    q = clocked.queue()
    with pytest.raises(LLMRetryExhausted):
        q.call(
            lambda: (_ for _ in ()).throw(HttpError(429, {"retry-after": "5"})),
        )
    # five attempts, each followed by a 5 s pause; the last pause is not slept but is recorded
    t = clocked.time.now
    q.call(lambda: None)
    assert clocked.time.now - t == pytest.approx(5.0)


def test_backoff_is_exponential_full_jitter_without_hint(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(retry=RetryPolicy(max_attempts=4, base_delay_s=1, max_delay_s=3)))

    def always_429() -> None:
        raise HttpError(503)

    with pytest.raises(LLMRetryExhausted) as info:
        q.call(always_429)
    assert info.value.attempts == 4
    sleeps = clocked.time.sleeps
    assert len(sleeps) == 3
    assert all(0 <= s <= c for s, c in zip(sleeps, (1, 2, 3), strict=True))
    assert len(set(sleeps)) == 3  # jittered, not constant


def test_non_rate_limit_errors_propagate_and_free_the_slot(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(max_concurrent=1))
    with pytest.raises(ValueError):
        q.call(lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert q.call(lambda: 1) == 1
    assert q.stats()["active"] == 0


def test_rate_limit_headers() -> None:
    assert rate_limit_hint(HttpError(429, {"retry-after": "3"})) == 3.0
    assert rate_limit_hint(HttpError(429, {"retry-after-ms": "250"})) == 0.25
    hdr = {"x-ratelimit-reset-requests": "1s", "x-ratelimit-reset-tokens": "6m0s"}
    assert rate_limit_hint(HttpError(429, hdr)) == 360.0
    assert rate_limit_hint(HttpError(429, {})) is None
    assert parse_duration("20ms") == 0.02 and parse_duration("1h2m") == 3720.0
    assert parse_duration("soon") is None


def test_retry_after_is_capped_by_policy(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(retry=RetryPolicy(max_attempts=2, max_retry_after_s=10)))
    script: list[Any] = [HttpError(429, {"retry-after": "999"}), "ok"]

    def fn() -> Any:
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    q.call(fn)
    assert clocked.time.sleeps == [10.0]


def test_wait_is_bounded_with_typed_timeout(clocked: Clocked) -> None:
    q = clocked.queue(QueueConfig(max_concurrent=1, max_wait_s=30))
    holder_in, release = threading.Event(), threading.Event()
    done: list[str] = []

    def hold() -> None:
        holder_in.set()
        assert release.wait(JOIN_S)

    t = threading.Thread(target=lambda: (q.call(hold), done.append("held")))
    t.start()
    assert holder_in.wait(JOIN_S)
    with pytest.raises(LlmQueueTimeout) as info:
        q.call(lambda: None)  # the fake wait jumps the clock past the 30 s bound
    assert info.value.max_wait_s == 30 and info.value.waited_s >= 30
    assert q.stats()["timeouts"] == 1 and q.stats()["depth"] == 0
    release.set()
    t.join(JOIN_S)
    assert done == ["held"]


def test_concurrency_never_exceeds_limit() -> None:
    q = LlmCallQueue(QueueConfig(max_concurrent=2))
    lock = threading.Lock()
    running = peak = 0
    gate = threading.Barrier(2, timeout=JOIN_S)
    results: list[int] = []

    def work(i: int) -> int:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        try:
            if i < 2:
                gate.wait()  # the first two must overlap: proves 2 run concurrently
        finally:
            with lock:
                running -= 1
        return i

    threads = [
        threading.Thread(target=lambda i=i: results.append(q.call(lambda i=i: work(i))))
        for i in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(JOIN_S)
    assert sorted(results) == list(range(6))
    assert peak == 2
    assert q.stats()["calls"] == 6


def _wait_depth(q: LlmCallQueue, depth: int) -> None:
    for _ in range(100_000):
        if q.stats()["depth"] >= depth:
            return
        threading.Event().wait(0.0005)  # yield; bounded poll, not a timing assumption
    raise AssertionError("waiters did not enqueue")


def test_priority_then_fifo_order() -> None:
    q = LlmCallQueue(QueueConfig(max_concurrent=1))
    holder_in, release = threading.Event(), threading.Event()
    order: list[str] = []
    lock = threading.Lock()

    def hold() -> None:
        holder_in.set()
        assert release.wait(JOIN_S)

    threads = [threading.Thread(target=lambda: q.call(hold))]
    threads[0].start()
    assert holder_in.wait(JOIN_S)

    def submit(label: str, caller: str, expected_depth: int) -> None:
        def run() -> None:
            q.call(lambda: order.append(label), caller=caller)

        t = threading.Thread(target=run)
        t.start()
        threads.append(t)
        _wait_depth(q, expected_depth)  # enqueue strictly in this order

    submit("inv1", "investigator-1", 1)
    submit("inv2", "investigator-2", 2)
    submit("critic", "critic", 3)
    submit("planner", "planner", 4)
    release.set()
    for t in threads:
        t.join(JOIN_S)
    assert order == ["planner", "critic", "inv1", "inv2"]
    del lock


def test_cancel_run_drops_waiting_calls_only_for_that_run() -> None:
    q = LlmCallQueue(QueueConfig(max_concurrent=1))
    holder_in, release = threading.Event(), threading.Event()

    def hold() -> None:
        holder_in.set()
        assert release.wait(JOIN_S)

    holder = threading.Thread(target=lambda: q.call(hold, run_id="keep"))
    holder.start()
    assert holder_in.wait(JOIN_S)
    outcome: dict[str, Any] = {}

    def waiter(run: str) -> None:
        try:
            outcome[run] = q.call(lambda: run, run_id=run)
        except LlmQueueCancelled as exc:
            outcome[run] = exc

    ts = [threading.Thread(target=waiter, args=(r,)) for r in ("doomed", "other")]
    ts[0].start()
    _wait_depth(q, 1)
    ts[1].start()
    _wait_depth(q, 2)
    q.cancel_run("doomed")
    ts[0].join(JOIN_S)
    assert isinstance(outcome["doomed"], LlmQueueCancelled)
    assert q.stats()["cancelled"] == 1
    with pytest.raises(LlmQueueCancelled):  # new calls of a cancelled run are refused
        q.call(lambda: None, run_id="doomed")
    release.set()
    holder.join(JOIN_S)
    ts[1].join(JOIN_S)
    assert outcome["other"] == "other"
    q.clear_run("doomed")
    assert q.call(lambda: 1, run_id="doomed") == 1


def test_priority_mapping() -> None:
    assert priority_for_caller("planner") < priority_for_caller("critic")
    assert priority_for_caller("critic") < priority_for_caller("investigator-2")
    assert priority_for_caller("something-else") == priority_for_caller("investigator")


def test_worst_case_explains_the_129s_call() -> None:
    # 60 s timeout, 2 attempts, 1 s backoff ceiling: ~121 s before any slow success
    assert worst_case_latency_s(60, 2, 1, 30) == 121
    assert worst_case_latency_s(60, 5, 1, 30) == 300 + 1 + 2 + 4 + 8


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        QueueConfig(max_concurrent=0)
    with pytest.raises(ValueError):
        QueueConfig(requests_per_minute=0)


def test_managed_model_routes_through_queue(make_model: Any, clocked: Clocked) -> None:
    events: list[dict[str, Any]] = []
    q = clocked.queue(on_event=events.append)
    model = make_model([HttpError(429, {"retry-after": "2"}), "hi"], queue=q, caller="planner")
    assert model.invoke("hello").content == "hi"
    assert clocked.time.sleeps == [2.0]  # the queue honoured Retry-After, not the model's backoff
    assert [e["outcome"] for e in events] == ["rate_limited", "completed"]
    assert q.stats()["calls"] == 2


def test_managed_model_without_queue_is_unchanged(make_model: Any, fake_time: FakeTime) -> None:
    model = make_model([HttpError(429, {"retry-after": "2"}), "hi"])
    assert model.queue is None
    assert model.invoke("hello").content == "hi"
    assert fake_time.sleeps == [2.0]


def test_queue_timeout_surfaces_as_failed_usage(
    make_model: Any, clocked: Clocked, recorder: Any
) -> None:
    q = clocked.queue(QueueConfig(max_concurrent=1, max_wait_s=5))
    q._active = 1  # a slot that never frees
    model = make_model(["unused"], queue=q)
    with pytest.raises(LlmQueueTimeout):
        model.invoke("hello")
    (event,) = recorder.events
    assert not event.success and event.error == "LlmQueueTimeout"
