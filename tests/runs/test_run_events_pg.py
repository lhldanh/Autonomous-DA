from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db import AnalysisRun, EventType, RunEvent, RunStatus
from dataworker.events import PostgresEventSink
from dataworker.runs import (
    RunManager,
    async_postgres_checkpointer,
    derive_run_id,
    postgres_checkpointer,
)
from tests.runs.demo_graph import Crash, build_graph, normalise

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


def _mgr(sf: sessionmaker[Session]) -> tuple[RunManager, PostgresEventSink]:
    sink = PostgresEventSink(sf)
    return RunManager(sf, sink), sink


def _clean_run(sf: sessionmaker[Session], url: str, rid: str) -> list:
    mgr, sink = _mgr(sf)
    mgr.start_run("clean", run_id=rid)
    with postgres_checkpointer(url) as saver:
        graph = build_graph(sink, saver, cancel_check=mgr.is_cancel_requested)
        assert mgr.run_graph(rid, graph, {"log": []}) is RunStatus.SUCCEEDED
    return sink.list_events(rid)


def test_migration_up_and_down(pg_url: str, alembic_cfg: Config, session_factory):
    with session_factory() as s:
        tables = set(inspect(s.get_bind()).get_table_names(schema="app"))
        assert {"analysis_run", "run_event"} <= tables
        idx = {i["name"] for i in inspect(s.get_bind()).get_indexes("run_event", schema="app")}
        assert "ix_run_event_run_seq" in idx
    command.downgrade(alembic_cfg, "base")
    with session_factory() as s:
        assert not {"analysis_run", "run_event"} & set(
            inspect(s.get_bind()).get_table_names(schema="app")
        )
    command.upgrade(alembic_cfg, "head")


def test_start_run_is_idempotent(session_factory):
    mgr, _ = _mgr(session_factory)
    r1, created1 = mgr.start_run("revenue by state", params={"x": 1}, idempotency_key="k1")
    r2, created2 = mgr.start_run("revenue by state", params={"x": 1}, idempotency_key="k1")
    r3, created3 = mgr.start_run("revenue by state", params={"x": 1}, idempotency_key="k2")
    assert (created1, created2, created3) == (True, False, True)
    assert r1.id == r2.id == derive_run_id("revenue by state", {"x": 1}, "k1") != r3.id
    assert r1.status is RunStatus.PENDING


def test_unique_constraints_and_dedup(session_factory):
    mgr, sink = _mgr(session_factory)
    mgr.start_run("o", run_id="uq")
    a = sink.emit("uq", EventType.NODE_START, idempotency_key="k")
    b = sink.emit("uq", EventType.NODE_START, idempotency_key="k")
    c = sink.emit("uq", EventType.NODE_END)
    assert (a.seq, b.seq, c.seq) == (1, 1, 2)  # duplicate consumed no seq
    with session_factory() as s, pytest.raises(IntegrityError):
        s.add(RunEvent(run_id="uq", seq=1, event_type=EventType.ERROR))
        s.commit()
    with pytest.raises(LookupError):
        sink.emit("missing", EventType.ERROR)


def test_concurrent_emit_has_gapless_seq(session_factory):
    from concurrent.futures import ThreadPoolExecutor

    mgr, sink = _mgr(session_factory)
    mgr.start_run("o", run_id="conc")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: sink.emit("conc", EventType.LLM_CALL, payload={"i": i}), range(40)))
    assert [e.seq for e in sink.list_events("conc")] == list(range(1, 41))


def test_payload_cap_and_redaction_persisted(session_factory):
    mgr, sink = _mgr(session_factory)
    mgr.start_run("o", run_id="pl")
    sink.emit("pl", EventType.TOOL_CALL, payload={"password": "hunter2", "rows": "x" * 50_000})
    with session_factory() as s:
        row = s.execute(select(RunEvent).where(RunEvent.run_id == "pl")).scalar_one()
    assert row.payload_truncated and row.payload["_truncated"] is True
    assert "hunter2" not in str(row.payload)


def test_resume_after_exception_matches_clean_run(session_factory, pg_url):
    clean = normalise(_clean_run(session_factory, pg_url, "clean1"))
    mgr, sink = _mgr(session_factory)
    mgr.start_run("crash", run_id="crash1")
    with postgres_checkpointer(pg_url) as saver:
        graph = build_graph(sink, saver, crash=Crash("raise"), cancel_check=mgr.is_cancel_requested)
        with pytest.raises(RuntimeError):
            mgr.run_graph("crash1", graph, {"log": []})
    assert mgr.get_run("crash1").status is RunStatus.FAILED
    assert "boom" in (mgr.get_run("crash1").error or "")

    with postgres_checkpointer(pg_url) as saver:  # new connection, as after a restart
        graph = build_graph(sink, saver, cancel_check=mgr.is_cancel_requested)
        assert mgr.resume_run("crash1", graph) is RunStatus.SUCCEEDED

    events = sink.list_events("crash1")
    assert [e[1:] for e in normalise(events, drop_errors=True)] == [e[1:] for e in clean]
    _assert_no_duplicates(session_factory, "crash1")
    with pytest.raises(ValueError):  # finished runs do not resume
        mgr.resume_run("crash1", graph)


def test_resume_after_process_kill_matches_clean_run_exactly(session_factory, pg_url):
    clean = normalise(_clean_run(session_factory, pg_url, "clean2"))
    mgr, sink = _mgr(session_factory)
    mgr.start_run("kill", run_id="kill1")
    proc = subprocess.run(
        [sys.executable, "-m", "tests.runs.crash_worker", pg_url, "kill1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 137, proc.stderr
    assert mgr.get_run("kill1").status is RunStatus.RUNNING  # nobody got to update it
    partial = sink.list_events("kill1")
    assert partial[-1].event_type is EventType.TOOL_RESULT  # died inside node b

    with postgres_checkpointer(pg_url) as saver:
        graph = build_graph(sink, saver, cancel_check=mgr.is_cancel_requested)
        assert mgr.resume_run("kill1", graph) is RunStatus.SUCCEEDED

    # No error event exists after a hard kill, so seq numbers match too.
    assert normalise(sink.list_events("kill1")) == clean
    _assert_no_duplicates(session_factory, "kill1")


def test_cancel_stops_at_next_node(session_factory, pg_url):
    mgr, sink = _mgr(session_factory)
    mgr.start_run("cancel me", run_id="cancel1")

    def on_node(name: str) -> None:
        if name == "a":
            assert mgr.request_cancel("cancel1") is RunStatus.CANCELLING

    with postgres_checkpointer(pg_url) as saver:
        graph = build_graph(sink, saver, cancel_check=mgr.is_cancel_requested, on_node=on_node)
        assert mgr.run_graph("cancel1", graph, {"log": []}) is RunStatus.CANCELLED
    run = mgr.get_run("cancel1")
    assert run.status is RunStatus.CANCELLED and run.finished_at is not None
    kinds = [(e.event_type.value, e.node) for e in sink.list_events("cancel1")]
    assert kinds == [
        ("node_start", "a"),
        ("cancel_requested", None),
        ("node_end", "a"),
        ("cancelled", None),
    ]
    assert mgr.request_cancel("cancel1") is RunStatus.CANCELLED  # idempotent, no new event
    assert len(sink.list_events("cancel1")) == 4


def test_cancel_pending_run_and_status_not_clobbered(session_factory):
    mgr, sink = _mgr(session_factory)
    mgr.start_run("never started", run_id="pend")
    assert mgr.request_cancel("pend") is RunStatus.CANCELLED
    # the run row is already `cancelled` when the events are written: the sink must still take them
    assert [e.event_type.value for e in sink.list_events("pend")] == [
        "cancel_requested",
        "cancelled",
    ]
    assert mgr.request_cancel("pend") is RunStatus.CANCELLED
    assert len(sink.list_events("pend")) == 2


async def test_async_checkpointer_setup(pg_url):
    async with async_postgres_checkpointer(pg_url) as saver:
        assert await saver.aget_tuple({"configurable": {"thread_id": "none"}}) is None


def test_checkpoint_tables_live_in_app_schema(session_factory, pg_url):
    with postgres_checkpointer(pg_url):
        pass
    with session_factory() as s:
        tables = set(inspect(s.get_bind()).get_table_names(schema="app"))
    assert {"checkpoints", "checkpoint_writes", "checkpoint_blobs"} <= tables


def _assert_no_duplicates(sf: sessionmaker[Session], rid: str) -> None:
    with sf() as s:
        dup_seq = s.execute(
            text(
                "SELECT count(*) FROM (SELECT seq FROM app.run_event WHERE run_id=:r "
                "GROUP BY seq HAVING count(*)>1) t"
            ),
            {"r": rid},
        ).scalar_one()
        dup_key = s.execute(
            text(
                "SELECT count(*) FROM (SELECT idempotency_key FROM app.run_event WHERE run_id=:r "
                "AND idempotency_key IS NOT NULL GROUP BY idempotency_key HAVING count(*)>1) t"
            ),
            {"r": rid},
        ).scalar_one()
        assert (dup_seq, dup_key) == (0, 0)
        n = s.execute(select(func.count()).where(RunEvent.run_id == rid)).scalar_one()
        assert (
            s.execute(select(AnalysisRun.last_seq).where(AnalysisRun.id == rid)).scalar_one() == n
        )


def test_event_of_a_worker_finishing_after_cancel_is_not_written(session_factory, pg_url):
    mgr, sink = _mgr(session_factory)
    mgr.start_run("late", run_id="late1")

    def on_node(name: str) -> None:
        if name == "a":
            mgr.request_cancel("late1")

    with postgres_checkpointer(pg_url) as saver:
        graph = build_graph(sink, saver, cancel_check=mgr.is_cancel_requested, on_node=on_node)
        assert mgr.run_graph("late1", graph, {"log": []}) is RunStatus.CANCELLED
    n = len(sink.list_events("late1"))
    sink.emit("late1", EventType.LLM_CALL, node="investigator", duration_ms=5000)  # a worker
    sink.emit("late1", EventType.NODE_END, node="investigator")
    events = sink.list_events("late1")
    assert len(events) == n and events[-1].event_type is EventType.CANCELLED
