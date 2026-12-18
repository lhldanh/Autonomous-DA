"""A worker thread that finishes after its run was cancelled (or failed) cannot append events
behind the terminal one: the `cancelled` event stays last."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from dataworker.api.memory import InMemoryRunManager
from dataworker.db.models import EventType, RunStatus
from dataworker.events import InMemoryEventSink
from dataworker.runs import memory_checkpointer
from tests.runs.demo_graph import Crash, build_graph


class FakeWorker:
    """An investigator mid-call: blocks until released, then logs a call and a node end."""

    def __init__(self, sink: InMemoryEventSink, run_id: str) -> None:
        self.release = threading.Event()
        self.done = threading.Event()
        self._thread = threading.Thread(target=self._work, args=(sink, run_id))
        self._thread.start()

    def _work(self, sink: InMemoryEventSink, run_id: str) -> None:
        self.release.wait(5)
        sink.emit(run_id, EventType.LLM_CALL, node="investigator", duration_ms=5000)
        sink.emit(run_id, EventType.NODE_END, node="investigator")
        self.done.set()

    def finish(self) -> None:
        self.release.set()
        assert self.done.wait(5)
        self._thread.join(5)


def kinds(sink: InMemoryEventSink, rid: str) -> list[str]:
    return [e.event_type.value for e in sink.list_events(rid)]


def test_worker_finishing_after_cancel_writes_nothing_behind_cancelled() -> None:
    sink = InMemoryEventSink()
    mgr = InMemoryRunManager(sink)
    mgr.start_run("o", run_id="r1")
    mgr._mark("r1", RunStatus.RUNNING)  # pyright: ignore[reportPrivateUsage]
    sink.emit("r1", EventType.NODE_START, node="investigator")
    worker = FakeWorker(sink, "r1")
    assert mgr.request_cancel("r1") is RunStatus.CANCELLING
    graph = build_graph(sink, memory_checkpointer(), cancel_check=mgr.is_cancel_requested)
    assert mgr.run_graph("r1", graph, {"log": []}) is RunStatus.CANCELLED
    worker.finish()  # the late llm_call / node_end arrive after the cancel
    assert kinds(sink, "r1") == ["node_start", "cancel_requested", "cancelled"]
    assert sink.list_events("r1")[-1].event_type is EventType.CANCELLED


def test_dropped_event_is_flagged_not_stored() -> None:
    sink = InMemoryEventSink()
    sink.emit("r", EventType.NODE_START)
    sink.close("r")
    rec = sink.emit("r", EventType.LLM_CALL)
    assert rec.seq == 0 and rec.payload == {"after_terminal": True}
    sink.emit("r", EventType.CANCELLED)  # the terminal event itself still goes in
    assert kinds(sink, "r") == ["node_start", "cancelled"]


def test_failed_run_is_closed_until_it_is_resumed() -> None:
    sink = InMemoryEventSink()
    mgr = InMemoryRunManager(sink)
    mgr.start_run("o", run_id="r2")
    saver: Any = memory_checkpointer()
    crash = Crash("raise")
    graph = build_graph(sink, saver, crash=crash)
    with pytest.raises(RuntimeError):
        mgr.run_graph("r2", graph, {"log": []})
    n = len(sink.list_events("r2"))
    sink.emit("r2", EventType.LLM_CALL, node="late")
    assert len(sink.list_events("r2")) == n  # closed while failed
    crash.mode = None
    assert mgr.resume_run("r2", graph) is RunStatus.SUCCEEDED  # reopened by the resume
    assert len(sink.list_events("r2")) > n
