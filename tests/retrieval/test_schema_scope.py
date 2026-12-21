"""Schema vectors are scoped by a datasource fingerprint: runs on different datasources do not
re-embed or overwrite each other's rows."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from dataworker.retrieval import (
    FakeEmbedder,
    InMemoryVectorIndex,
    PgVectorIndex,
    SchemaVectorRanker,
    VectorRanker,
    VectorRecord,
)
from dataworker.retrieval.schema import datasource_fingerprint


def connector(url: str, tables: list[str], kind: str = "jdbc") -> Any:
    return SimpleNamespace(
        capabilities=SimpleNamespace(kind=kind, dialect="postgres"),
        list_tables=lambda: tables,
        _source=SimpleNamespace(url=url),
    )


def test_fingerprint_separates_datasources_and_ignores_credentials() -> None:
    a = datasource_fingerprint(connector("jdbc:postgresql://alice:pw1@h:5432/olist", ["t"]))
    same = datasource_fingerprint(connector("jdbc:postgresql://bob:pw2@h:5432/olist?ssl=1", ["t"]))
    other_db = datasource_fingerprint(connector("jdbc:postgresql://h:5432/dw", ["t"]))
    other_tables = datasource_fingerprint(connector("jdbc:postgresql://h:5432/olist", ["t", "u"]))
    assert a == same
    assert len({a, other_db, other_tables}) == 3
    assert len(a) == 16 and "pw1" not in a
    assert datasource_fingerprint(SimpleNamespace()) == datasource_fingerprint(SimpleNamespace())


def test_two_datasources_keep_their_own_rows_in_one_index() -> None:
    emb = FakeEmbedder(dim=128, aliases={"zorp": "payment", "gizmo": "seller"})
    index = InMemoryVectorIndex()
    base = SchemaVectorRanker(VectorRanker(emb, index))
    a, b = base.for_datasource("aaaa"), base.for_datasource("bbbb")
    assert a.scope == "schema:aaaa" and b.scope == "schema:bbbb"
    docs_a = {"t": "payment amounts", "u": "customer address"}
    docs_b = {"t": "seller warehouse stock", "v": "shipping"}
    assert a.rank("table", docs_a, "zorp")[:1] == ["t"]
    b.rank("table", docs_b, "gizmo")
    n = len(emb.calls)
    assert a.rank("table", docs_a, "zorp")[:1] == ["t"]
    assert emb.calls[n:] == [1]  # only the query: a's rows were not re-embedded
    assert set(index.fingerprints("schema:aaaa", "schema_table")) == {"t", "u"}
    assert set(index.fingerprints("schema:bbbb", "schema_table")) == {"t", "v"}


class RecordingEngine:
    """Stands in for a SQLAlchemy engine: remembers the bound parameters of every statement."""

    def __init__(self) -> None:
        self.params: list[Any] = []

    def begin(self) -> Any:
        return self

    connect = begin

    def __enter__(self) -> RecordingEngine:
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def execute(self, stmt: Any, params: Any = None) -> list[Any]:
        self.params.append(params)
        return []


def test_pgvector_keys_every_statement_by_the_datasource_scope() -> None:
    eng = RecordingEngine()
    index = PgVectorIndex(eng, dim=2)
    scope = (
        SchemaVectorRanker(VectorRanker(FakeEmbedder(), InMemoryVectorIndex()))
        .for_datasource("0123456789abcdef")
        .scope
    )
    assert len(scope) <= 64  # the workspace_id column is varchar(64): no migration needed
    index.upsert(scope, "schema_table", [VectorRecord("t", [1.0, 0.0], "f")])
    index.delete(scope, "schema_table", ["t"])
    index.fingerprints(scope, "schema_table")
    index.query(scope, "schema_table", [1.0, 0.0], 3)
    flat = [p for p in eng.params]
    assert flat[0][0]["w"] == scope
    assert all((p[0] if isinstance(p, list) else p)["w"] == scope for p in flat)
