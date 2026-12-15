"""A run paused on a Clarify interrupt stays `running` until answered (needs Postgres)."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db import EventType, RunStatus
from dataworker.events import PostgresEventSink
from dataworker.orchestrator import GraphState, NodeResult, build_graph, get_graph_state
from dataworker.runs import RunManager, memory_checkpointer
from tests.orchestrator.conftest import Recorder

pytestmark = pytest.mark.integration


def _understand(s: GraphState) -> NodeResult:
    asking = s.clarification_answer is None
    return NodeResult(
        needs_clarification=asking,
        clarification_question="Which revenue metric?" if asking else None,
    )


def test_paused_run_is_not_marked_succeeded_and_resumes_with_answer(
    session_factory: sessionmaker[Session],
) -> None:
    sink = PostgresEventSink(session_factory)
    mgr = RunManager(session_factory, sink)
    run, _ = mgr.start_run("revenue?", run_id="run_pause_1")
    rec = Recorder(understand=_understand)
    graph = build_graph(rec.nodes(), None, memory_checkpointer(), sink=sink)

    status = mgr.run_graph(run.id, graph, {"objective": "revenue?"})
    assert status is RunStatus.RUNNING
    assert mgr.get_run(run.id).status is RunStatus.RUNNING
    assert mgr.is_paused(run.id, graph)

    final = mgr.answer(run.id, graph, "net revenue, Q4")
    assert final is RunStatus.SUCCEEDED
    assert not mgr.is_paused(run.id, graph)
    st = get_graph_state(graph, run.id)
    assert st.clarification_answer == "net revenue, Q4" and st.report_kind == "full"
    types = [e.event_type for e in sink.list_events(run.id)]
    assert EventType.ERROR not in types  # the pause is not recorded as a node error


def test_answer_requires_a_paused_run(session_factory: sessionmaker[Session]) -> None:
    sink = PostgresEventSink(session_factory)
    mgr = RunManager(session_factory, sink)
    run, _ = mgr.start_run("no pause", run_id="run_pause_2")
    graph = build_graph(Recorder().nodes(), None, memory_checkpointer(), sink=sink)
    assert mgr.run_graph(run.id, graph, {"objective": "x"}) is RunStatus.SUCCEEDED
    with pytest.raises(ValueError, match="not waiting"):
        mgr.answer(run.id, graph, "late answer")
