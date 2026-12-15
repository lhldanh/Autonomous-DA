"""Postgres-only checks: migration 0004 up/down, constraints, and that nothing is overwritten."""

from __future__ import annotations

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from dataworker.memory import MemoryKind, MemoryManager, MemoryStatus, PostgresMemoryStore
from dataworker.memory.orm import WorkspaceMemoryRow
from tests.memory.helpers import cand, ctx, known

pytestmark = pytest.mark.integration


def test_migration_0004_up_and_down(pg_url: str, alembic_cfg: Config, session_factory):
    with session_factory() as s:
        insp = inspect(s.get_bind())
        assert "workspace_memory" in insp.get_table_names(schema="app")
        cols = {c["name"] for c in insp.get_columns("workspace_memory", schema="app")}
        assert {
            "id", "workspace_id", "kind", "key", "content", "structured", "source_run_id",
            "source_agent_run_id", "source_finding_id", "source_step_id", "evidence",
            "confidence", "status", "created_at", "updated_at", "last_used_at", "expires_at",
            "hit_count", "superseded_by", "content_sha256", "version",
        } <= cols  # fmt: skip
        idx = {i["name"] for i in insp.get_indexes("workspace_memory", schema="app")}
        assert {"uq_workspace_memory_candidate_key", "uq_workspace_memory_live_key"} <= idx
    command.downgrade(alembic_cfg, "0003")
    with session_factory() as s:
        tables = set(inspect(s.get_bind()).get_table_names(schema="app"))
        assert "workspace_memory" not in tables
        assert {"analysis_run", "run_event", "agent_run"} <= tables  # earlier migrations intact
    command.upgrade(alembic_cfg, "head")
    with session_factory() as s:
        assert "workspace_memory" in inspect(s.get_bind()).get_table_names(schema="app")


def test_orm_model_matches_the_migration(pg_url: str, session_factory):
    """Every ORM column exists in the migrated table (catches drift between the two)."""
    with session_factory() as s:
        cols = {
            c["name"] for c in inspect(s.get_bind()).get_columns("workspace_memory", schema="app")
        }
    assert {c.name for c in WorkspaceMemoryRow.__table__.columns} == cols


def _insert_sql(**over):
    row = {
        "id": "m1", "ws": "w", "kind": "caveat", "key": "k", "ver": 1, "status": "approved",
        "content": "c", "conf": 0.5,
    }  # fmt: skip
    row.update(over)
    return text(
        "INSERT INTO app.workspace_memory (id, workspace_id, kind, key, version, status, content,"
        " content_sha256, confidence) VALUES (:id, :ws, :kind, :key, :ver, :status, :content,"
        " 'x', :conf)"
    ), row


@pytest.mark.parametrize(
    "over",
    [
        {"kind": "bogus"},
        {"status": "bogus"},
        {"conf": 1.5},
        {"conf": -0.1},
        {"ver": 0},
        {"content": "x" * 1001},
    ],
)
def test_check_constraints(session_factory, over):
    stmt, row = _insert_sql(id="ck-" + str(abs(hash(str(over)))), **over)
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(stmt, row)


def test_partial_unique_indexes_hold_at_the_database_level(session_factory):
    def go(**over):
        stmt, row = _insert_sql(ws="uniq-ws", **over)
        with session_factory.begin() as s:
            s.execute(stmt, row)

    go(id="u1", status="approved")
    go(id="u2", status="candidate", ver=2)
    for bad in (
        {"id": "u3", "status": "approved", "ver": 3},
        {"id": "u4", "status": "stale", "ver": 4},
        {"id": "u5", "status": "candidate", "ver": 5},
        {"id": "u6", "status": "superseded", "ver": 2},  # version collision
    ):
        with pytest.raises(IntegrityError):
            go(**bad)
    go(id="u7", status="rejected", ver=6)
    go(id="u8", status="superseded", ver=7)


def test_manager_end_to_end_on_postgres_never_overwrites(session_factory, evidence, clock, ws):
    store = PostgresMemoryStore(session_factory)
    m = MemoryManager(store, evidence=evidence, clock=clock)
    known(evidence)
    d = m.propose(cand(ws), ctx(ws))
    assert d.memory_id is not None
    new = m.edit(ws, d.memory_id, content="Revenue is the item price sum.", actor="a")
    m.approve(ws, new.id, actor="a")
    with session_factory() as s:
        rows = [
            tuple(r)
            for r in s.execute(
                text(
                    "SELECT version, status, superseded_by FROM app.workspace_memory"
                    " WHERE workspace_id = :w ORDER BY version"
                ),
                {"w": ws},
            )
        ]
    assert rows == [(1, "superseded", new.id), (2, "approved", None)]
    assert m.history(ws, MemoryKind.METRIC_DEFINITION, "revenue_definition")[0].status is (
        MemoryStatus.SUPERSEDED
    )
