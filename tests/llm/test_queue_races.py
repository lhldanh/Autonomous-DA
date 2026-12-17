"""The queue's telemetry must never break a call, even when another thread opens a new priority
lane while this one reads the queue depth for its event."""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Iterator
from typing import Any

from dataworker.llm import LlmCallQueue, QueueConfig

JOIN_S = 5.0


class _Lanes(dict[int, deque[Any]]):
    """The armed thread, while it iterates the lanes, lets `intruder` open a new one: the
    interleaving that makes a bare `dict.values()` walk raise."""

    armed: threading.Thread | None = None
    intruder: threading.Thread | None = None
    intruder_done = threading.Event()

    def values(self) -> Any:  # type: ignore[override]
        inner = super().values()
        if threading.current_thread() is not self.armed:
            return inner
        self.armed = None  # once

        def walk() -> Iterator[deque[Any]]:
            for lane in inner:
                assert self.intruder is not None
                self.intruder.start()
                # unlocked, the intruder gets in and finishes; under the queue's lock it cannot,
                # so the wait just runs out (bounded) and the walk goes on undisturbed
                self.intruder_done.wait(0.3)
                yield lane

        return walk()


def test_depth_for_an_event_is_read_under_the_lock() -> None:
    queue = LlmCallQueue(QueueConfig(max_concurrent=4), on_event=lambda _e: None)
    lanes = _Lanes()
    queue._lanes = lanes
    assert queue.call(lambda: "warm", run_id="r", priority=2) == "warm"  # lane 2 exists

    def intrude() -> None:
        queue.call(lambda: "other", run_id="r", priority=0)  # the first call at a new priority
        lanes.intruder_done.set()

    lanes.intruder = threading.Thread(target=intrude)

    def mine() -> str:
        lanes.armed = threading.current_thread()  # the next lane walk is the event's
        return "mine"

    result: dict[str, Any] = {}

    def victim() -> None:
        try:
            result["value"] = queue.call(mine, run_id="r", priority=2)
        except BaseException as exc:
            result["error"] = exc

    t = threading.Thread(target=victim)
    t.start()
    t.join(JOIN_S)
    lanes.intruder.join(JOIN_S)
    assert "error" not in result, result.get("error")
    assert result["value"] == "mine"


def test_a_call_ended_by_a_base_exception_frees_its_slot() -> None:
    queue = LlmCallQueue(QueueConfig(max_concurrent=1, max_wait_s=0.2))

    def interrupted() -> None:
        raise KeyboardInterrupt

    with contextlib.suppress(KeyboardInterrupt):
        queue.call(interrupted, run_id="r")
    assert queue.stats()["active"] == 0
    assert queue.call(lambda: "next", run_id="r") == "next"
