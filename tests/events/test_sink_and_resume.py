"""In-memory sink + MemorySaver: no database needed."""

from __future__ import annotations

import pytest

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink, RunCancelled
from dataworker.runs import memory_checkpointer
from tests.runs.demo_graph import Crash, build_graph, normalise

CFG = {"configurable": {"thread_id": "r1"}}


def test_seq_increases_and_idempotency_key_dedups():
    sink = InMemoryEventSink()
    a = sink.emit("r", EventType.NODE_START, idempotency_key="k")
    b = sink.emit("r", EventType.NODE_END)
    again = sink.emit("r", EventType.NODE_START, idempotency_key="k")
    assert (a.seq, b.seq) == (1, 2)
    assert again is a
    assert [e.seq for e in sink.list_events("r")] == [1, 2]
    assert sink.emit("other", EventType.NODE_START).seq == 1


def test_secret_in_payload_never_stored():
    sink = InMemoryEventSink()
    rec = sink.emit("r", EventType.TOOL_CALL, payload={"api_key": "sk-supersecretsecretsecret"})
    assert "supersecret" not in str(rec.payload)


def _clean_stream() -> list:
    sink = InMemoryEventSink()
    build_graph(sink, memory_checkpointer()).invoke({"log": []}, CFG)
    return normalise(sink.list_events("r1"))


def test_uninterrupted_run_stream():
    types = [(e[1], e[2]) for e in _clean_stream()]
    assert types == [
        ("node_start", "a"),
        ("node_end", "a"),
        ("node_start", "b"),
        ("tool_call", "b"),
        ("tool_result", "b"),
        ("node_end", "b"),
        ("node_start", "c"),
        ("node_end", "c"),
    ]


def test_crash_then_resume_matches_clean_run():
    sink = InMemoryEventSink()
    saver = memory_checkpointer()
    with pytest.raises(RuntimeError):
        build_graph(sink, saver, crash=Crash("raise")).invoke({"log": []}, CFG)
    assert sink.list_events("r1")[-1].event_type is EventType.ERROR

    result = build_graph(sink, saver).invoke(None, CFG)
    assert result["log"] == ["a", "b", "c"]

    resumed = normalise(sink.list_events("r1"), drop_errors=True)
    clean = _clean_stream()
    # The error event took one seq; everything else is identical in order and content.
    assert [e[1:] for e in resumed] == [e[1:] for e in clean]
    keys = [e.idempotency_key for e in sink.list_events("r1") if e.idempotency_key]
    assert len(keys) == len(set(keys))


def test_cancel_stops_at_next_node_boundary():
    sink = InMemoryEventSink()
    cancelled = {"flag": False}

    def on_node(name: str) -> None:
        if name == "a":
            cancelled["flag"] = True  # cancel arrives while node a is running

    graph = build_graph(
        sink,
        memory_checkpointer(),
        cancel_check=lambda _rid: cancelled["flag"],
        on_node=on_node,
    )
    with pytest.raises(RunCancelled):
        graph.invoke({"log": []}, CFG)
    nodes = [(e.event_type.value, e.node) for e in sink.list_events("r1")]
    assert nodes == [("node_start", "a"), ("node_end", "a")]  # b never started
