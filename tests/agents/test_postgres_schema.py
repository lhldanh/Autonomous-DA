"""Postgres-only checks: migration 0003 up/down, tag column, constraints and cascades."""

from __future__ import annotations

import uuid

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dataworker.agents import AgentRole, PostgresAgentRunRepository
from dataworker.db import AnalysisRun, EventType, RunEvent
from dataworker.events import PostgresEventSink, agent_scope
from tests.agents.conftest import wipe_runs

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _clean(session_factory):
    yield
    wipe_runs(session_factory)


def _run(sf: sessionmaker[Session]) -> str:
    rid = f"run_{uuid.uuid4().hex[:12]}"
    with sf.begin() as s:
        s.add(AnalysisRun(id=rid, objective="o"))
    return rid


def _event_columns(sf: sessionmaker[Session]) -> set[str]:
    with sf() as s:
        return {c["name"] for c in inspect(s.get_bind()).get_columns("run_event", schema="app")}


def test_migration_0003_up_and_down(pg_url: str, alembic_cfg: Config, session_factory):
    with session_factory() as s:
        insp = inspect(s.get_bind())
        assert "agent_run" in insp.get_table_names(schema="app")
        assert "ix_run_event_run_agent_seq" in {
            i["name"] for i in insp.get_indexes("run_event", schema="app")
        }
        # the old index and unique constraints are still there
        assert "ix_run_event_run_seq" in {
            i["name"] for i in insp.get_indexes("run_event", schema="app")
        }
        assert {u["name"] for u in insp.get_unique_constraints("run_event", schema="app")} >= {
            "uq_run_event_run_seq",
            "uq_run_event_run_idem",
        }
        cols = {c["name"]: c for c in insp.get_columns("run_event", schema="app")}
        assert cols["agent_run_id"]["nullable"] is True
    command.downgrade(alembic_cfg, "0002")
    assert "agent_run_id" not in _event_columns(session_factory)
    with session_factory() as s:
        tables = set(inspect(s.get_bind()).get_table_names(schema="app"))
        assert "agent_run" not in tables and {"plan_step", "run_event"} <= tables
    command.upgrade(alembic_cfg, "head")
    assert "agent_run_id" in _event_columns(session_factory)


def test_downgrade_keeps_existing_events(pg_url: str, alembic_cfg: Config, session_factory):
    rid = _run(session_factory)
    repo = PostgresAgentRunRepository(session_factory)
    repo.create(rid, AgentRole.ORCHESTRATOR, id="a1")
    sink = PostgresEventSink(session_factory)
    sink.emit(rid, EventType.NODE_START, agent_run_id="a1")
    sink.emit(rid, EventType.NODE_END)
    command.downgrade(alembic_cfg, "0002")
    with session_factory() as s:
        n = s.execute(text("SELECT count(*) FROM app.run_event WHERE run_id = :r"), {"r": rid})
        assert n.scalar_one() == 2
    command.upgrade(alembic_cfg, "head")


def test_check_constraints_and_foreign_keys(session_factory):
    rid = _run(session_factory)
    PostgresAgentRunRepository(session_factory).create(rid, AgentRole.ORCHESTRATOR, id="a1")
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(text("UPDATE app.agent_run SET role = 'boss' WHERE id = 'a1'"))
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(text("UPDATE app.agent_run SET status = 'bogus' WHERE id = 'a1'"))
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(text("UPDATE app.agent_run SET parent_agent_run_id = 'ghost' WHERE id = 'a1'"))
    sink = PostgresEventSink(session_factory)
    with pytest.raises(IntegrityError):
        sink.emit(rid, EventType.NODE_START, agent_run_id="ghost")


def test_deleting_a_run_cascades_to_agents_and_events(session_factory):
    rid = _run(session_factory)
    repo = PostgresAgentRunRepository(session_factory)
    repo.create(rid, AgentRole.ORCHESTRATOR, id="root")
    repo.create(rid, AgentRole.INVESTIGATOR, id="kid", parent_agent_run_id="root")
    PostgresEventSink(session_factory).emit(rid, EventType.NODE_START, agent_run_id="kid")
    with session_factory.begin() as s:
        s.execute(text("DELETE FROM app.analysis_run WHERE id = :r"), {"r": rid})
    assert repo.list(rid) == [] and repo.get("kid") is None
    with session_factory() as s:
        assert s.execute(select(RunEvent).where(RunEvent.run_id == rid)).first() is None


def test_deleting_a_parent_agent_cascades_to_children(session_factory):
    rid = _run(session_factory)
    repo = PostgresAgentRunRepository(session_factory)
    repo.create(rid, AgentRole.ORCHESTRATOR, id="root")
    repo.create(rid, AgentRole.INVESTIGATOR, id="kid", parent_agent_run_id="root")
    sink = PostgresEventSink(session_factory)
    with agent_scope("kid"):
        sink.emit(rid, EventType.NODE_START)
    with session_factory.begin() as s:
        s.execute(text("DELETE FROM app.agent_run WHERE id = 'root'"))
    assert repo.get("kid") is None
    [ev] = sink.list_events(rid)  # the event survives, untagged
    assert ev.agent_run_id is None


def test_unknown_run_is_lookup_error(session_factory):
    with pytest.raises(LookupError):
        PostgresAgentRunRepository(session_factory).create(
            "no-such-run", AgentRole.ORCHESTRATOR, id="a"
        )
