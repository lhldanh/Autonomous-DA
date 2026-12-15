"""Events carry the agent run id; untagged emission and old behaviour are unchanged."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator

import pytest

from dataworker.agents import (
    AgentRole,
    PostgresAgentRunRepository,
)
from dataworker.db import AnalysisRun, EventType
from dataworker.events import (
    EventSink,
    InMemoryEventSink,
    PostgresEventSink,
    agent_scope,
    current_agent_run_id,
)
from tests.agents.conftest import session_factory, wipe_runs  # noqa: F401


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def sink_env(request: pytest.FixtureRequest) -> Iterator[tuple[EventSink, Callable[[], str]]]:
    if request.param == "memory":
        sink = InMemoryEventSink()
        yield sink, lambda: f"run_{uuid.uuid4().hex[:8]}"
        return
    sf = request.getfixturevalue("session_factory")
    repo = PostgresAgentRunRepository(sf)

    def new_run() -> str:
        rid = f"run_{uuid.uuid4().hex[:12]}"
        with sf.begin() as s:
            s.add(AnalysisRun(id=rid, objective="o"))
        for a in ("a1", "a2"):
            repo.create(rid, AgentRole.INVESTIGATOR, id=f"{rid}-{a}")
        return rid

    yield PostgresEventSink(sf), new_run
    wipe_runs(sf)


def _a(run: str, n: str) -> str:
    return f"{run}-{n}"


def test_default_is_untagged_and_scope_tags(sink_env):
    sink, new_run = sink_env
    run = new_run()
    sink.emit(run, EventType.NODE_START, node="n")
    with agent_scope(_a(run, "a1")):
        assert current_agent_run_id() == _a(run, "a1")
        sink.emit(run, EventType.NODE_START, node="m")
        with agent_scope(_a(run, "a2")):
            sink.emit(run, EventType.NODE_END, node="m")
        with agent_scope(None):
            sink.emit(run, EventType.NODE_END, node="n")
        sink.emit(run, EventType.TOOL_CALL, node="m", agent_run_id=_a(run, "a2"))  # explicit wins
    assert current_agent_run_id() is None
    events = sink.list_events(run)
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]  # one ordering across all agents
    assert [e.agent_run_id for e in events] == [
        None,
        _a(run, "a1"),
        _a(run, "a2"),
        None,
        _a(run, "a2"),
    ]


def test_filter_by_agent(sink_env):
    sink, new_run = sink_env
    run = new_run()
    with agent_scope(_a(run, "a1")):
        sink.emit(run, EventType.NODE_START)
        sink.emit(run, EventType.NODE_END)
    sink.emit(run, EventType.CANCEL_REQUESTED)
    assert [e.seq for e in sink.list_events(run, agent_run_id=_a(run, "a1"))] == [1, 2]
    assert sink.list_events(run, agent_run_id=_a(run, "a2")) == []
    assert len(sink.list_events(run)) == 3


def test_idempotency_is_unchanged_by_tags(sink_env):
    sink, new_run = sink_env
    run = new_run()
    first = sink.emit(run, EventType.NODE_START, idempotency_key="k")
    with agent_scope(_a(run, "a1")):
        again = sink.emit(run, EventType.NODE_START, idempotency_key="k")
    assert again == first and again.agent_run_id is None  # the stored event wins
    assert sink.emit(run, EventType.NODE_END).seq == 2  # no seq consumed by the duplicate
