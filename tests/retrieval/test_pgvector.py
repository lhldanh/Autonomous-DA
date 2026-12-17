"""pgvector index against a real server. Opt-in: set DW_TEST_PGVECTOR_URL to a SQLAlchemy URL of a
Postgres that has the `vector` extension (e.g. the pgvector/pgvector image); skipped otherwise.
Deliberately not marked `integration`: CI's integration job runs against plain postgres:16."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from alembic import command
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.engine import Engine, make_url

from dataworker.db import make_engine
from dataworker.memory.models import MemoryStatus
from dataworker.memory.retrieval import retrieve
from dataworker.memory.store import InMemoryMemoryStore
from dataworker.retrieval import (
    FakeEmbedder,
    MemoryVectorRanker,
    PgVectorIndex,
    VectorRanker,
    VectorRecord,
)
from dataworker.retrieval.memory import NAMESPACE
from tests.retrieval.test_hybrid_memory import T0, WS, mem
from tests.runs.conftest import _alembic_config

URL = os.environ.get("DW_TEST_PGVECTOR_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DW_TEST_PGVECTOR_URL not set")
DIM = 1536


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    assert URL
    base = make_url(URL)
    admin = psycopg.connect(
        base.set(drivername="postgresql").render_as_string(hide_password=False), autocommit=True
    )
    name = f"dw_pgv_test_{uuid.uuid4().hex[:10]}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = base.set(database=name).render_as_string(hide_password=False)
    eng = make_engine(url)
    try:
        command.upgrade(_alembic_config(url), "head")
        yield eng
    finally:
        eng.dispose()
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
        admin.close()


@pytest.fixture
def index(engine: Engine) -> PgVectorIndex:
    with engine.begin() as c:
        c.execute(text("TRUNCATE app.retrieval_vectors"))
    return PgVectorIndex(engine, dim=DIM)


def vec(*head: float) -> list[float]:
    return [*head, *([0.0] * (DIM - len(head)))]


def test_migration_created_table_and_extension(engine: Engine) -> None:
    assert PgVectorIndex.available(engine)
    with engine.connect() as c:
        assert c.execute(text("SELECT 1 FROM pg_extension WHERE extname='vector'")).first()


def test_upsert_query_cosine_scope_and_allowlist(index: PgVectorIndex) -> None:
    index.upsert(
        "w1", "n", [VectorRecord("x", vec(1, 0), "f1"), VectorRecord("y", vec(0.6, 0.8), "f1")]
    )
    index.upsert("w2", "n", [VectorRecord("z", vec(1, 0), "f1")])
    hits = index.query("w1", "n", vec(1, 0), 5)
    assert [h.id for h in hits] == ["x", "y"]
    assert hits[0].score == pytest.approx(1.0) and hits[1].score == pytest.approx(0.6)
    assert [h.id for h in index.query("w1", "n", vec(1, 0), 5, ids=["y"])] == ["y"]
    assert index.query("w1", "n", vec(1, 0), 5, ids=[]) == []
    assert index.query("w1", "other", vec(1, 0), 5) == []  # namespace scoped
    assert index.fingerprints("w1", "n") == {"x": "f1", "y": "f1"}


def test_upsert_replaces_and_delete_removes(index: PgVectorIndex) -> None:
    index.upsert("w", "n", [VectorRecord("a", vec(1, 0), "old")])
    index.upsert("w", "n", [VectorRecord("a", vec(0, 1), "new")])
    assert index.fingerprints("w", "n") == {"a": "new"}
    assert index.query("w", "n", vec(0, 1), 1)[0].score == pytest.approx(1.0)
    index.delete("w", "n", ["a", "missing"])
    assert index.fingerprints("w", "n") == {}


def test_wrong_dimension_is_rejected(index: PgVectorIndex) -> None:
    with pytest.raises(ValueError):
        index.upsert("w", "n", [VectorRecord("a", [1.0, 0.0], "f")])


def test_hybrid_memory_on_pgvector_drops_deprecated(index: PgVectorIndex) -> None:
    emb = FakeEmbedder(dim=DIM, aliases={"turnover": "revenue"})
    ranker = MemoryVectorRanker(VectorRanker(emb, index))
    store = InMemoryMemoryStore()
    store.insert(mem("m1", "revenue_definition", "Revenue sums item prices of delivered orders."))
    store.insert(mem("m2", "late_orders", "A late order is delivered after the estimated date."))
    store.insert(mem("c1", "k_c", "revenue turnover", status=MemoryStatus.CANDIDATE))
    got = retrieve(store, WS, "total turnover", now=T0, hybrid=ranker)
    assert [r.memory.id for r in got][:1] == ["m1"]
    assert set(index.fingerprints(WS, NAMESPACE)) == {"m1", "m2"}  # the candidate is never stored
    store.update_status(WS, "m1", MemoryStatus.STALE, reason="stale", now=T0)
    assert "m1" not in [r.memory.id for r in retrieve(store, WS, "turnover", now=T0, hybrid=ranker)]
    assert set(index.fingerprints(WS, NAMESPACE)) == {"m2"}
