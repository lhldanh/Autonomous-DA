"""Vector indexes: id -> embedding, scoped by workspace and namespace, cosine similarity.

`InMemoryVectorIndex` is the default and the test double; `PgVectorIndex` stores the same data
in Postgres (pgvector, migration 0005). A record carries a fingerprint of the text and model it
was built from so callers re-embed only what changed."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol


@dataclass(frozen=True)
class VectorRecord:
    id: str
    vector: Sequence[float]
    fingerprint: str


class VectorHit(NamedTuple):
    id: str
    score: float  # cosine similarity, higher is closer


class VectorIndex(Protocol):
    def upsert(
        self, workspace_id: str, namespace: str, records: Sequence[VectorRecord]
    ) -> None: ...

    def delete(self, workspace_id: str, namespace: str, ids: Collection[str]) -> None: ...

    def fingerprints(self, workspace_id: str, namespace: str) -> dict[str, str]:
        """id -> fingerprint of everything currently stored in the scope."""
        ...

    def query(
        self,
        workspace_id: str,
        namespace: str,
        vector: Sequence[float],
        k: int,
        *,
        ids: Collection[str] | None = None,
    ) -> list[VectorHit]:
        """Top-`k` by cosine similarity, best first (ties by id); `ids` restricts the candidates."""
        ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryVectorIndex:
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], dict[str, VectorRecord]] = defaultdict(dict)

    def upsert(self, workspace_id: str, namespace: str, records: Sequence[VectorRecord]) -> None:
        scope = self._data[(workspace_id, namespace)]
        for r in records:
            scope[r.id] = VectorRecord(r.id, tuple(r.vector), r.fingerprint)

    def delete(self, workspace_id: str, namespace: str, ids: Collection[str]) -> None:
        scope = self._data.get((workspace_id, namespace), {})
        for i in ids:
            scope.pop(i, None)

    def fingerprints(self, workspace_id: str, namespace: str) -> dict[str, str]:
        return {i: r.fingerprint for i, r in self._data.get((workspace_id, namespace), {}).items()}

    def query(
        self,
        workspace_id: str,
        namespace: str,
        vector: Sequence[float],
        k: int,
        *,
        ids: Collection[str] | None = None,
    ) -> list[VectorHit]:
        allowed = None if ids is None else set(ids)
        hits = [
            VectorHit(r.id, cosine(vector, r.vector))
            for r in self._data.get((workspace_id, namespace), {}).values()
            if allowed is None or r.id in allowed
        ]
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[: max(k, 0)]


def _literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


class PgVectorIndex:
    """pgvector-backed index over `app.retrieval_vectors` (needs the `vector` extension and
    migration 0005; `PgVectorIndex.available(engine)` tells whether both are in place). Vectors
    are sent as text literals, so no Python pgvector package is needed."""

    TABLE = "app.retrieval_vectors"

    def __init__(self, engine: Any, *, dim: int = 1536) -> None:
        self._engine = engine
        self.dim = dim

    @staticmethod
    def available(engine: Any) -> bool:
        from sqlalchemy import text

        with engine.connect() as c:
            return (
                c.execute(text("SELECT to_regclass('app.retrieval_vectors')")).scalar() is not None
            )

    def _check(self, vector: Sequence[float]) -> None:
        if len(vector) != self.dim:
            raise ValueError(f"vector has {len(vector)} dimensions, the index has {self.dim}")

    def upsert(self, workspace_id: str, namespace: str, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        from sqlalchemy import text

        for r in records:
            self._check(r.vector)
        sql = text(
            f"INSERT INTO {self.TABLE} (workspace_id, namespace, item_id, fingerprint, embedding)"
            " VALUES (:w, :n, :i, :f, CAST(:v AS vector))"
            " ON CONFLICT (workspace_id, namespace, item_id) DO UPDATE"
            " SET fingerprint = EXCLUDED.fingerprint, embedding = EXCLUDED.embedding,"
            " updated_at = now()"
        )
        with self._engine.begin() as c:
            c.execute(
                sql,
                [
                    {
                        "w": workspace_id,
                        "n": namespace,
                        "i": r.id,
                        "f": r.fingerprint,
                        "v": _literal(r.vector),
                    }
                    for r in records
                ],
            )

    def delete(self, workspace_id: str, namespace: str, ids: Collection[str]) -> None:
        if not ids:
            return
        from sqlalchemy import text

        with self._engine.begin() as c:
            c.execute(
                text(
                    f"DELETE FROM {self.TABLE} WHERE workspace_id = :w AND namespace = :n"
                    " AND item_id = ANY(:ids)"
                ),
                {"w": workspace_id, "n": namespace, "ids": list(ids)},
            )

    def fingerprints(self, workspace_id: str, namespace: str) -> dict[str, str]:
        from sqlalchemy import text

        with self._engine.connect() as c:
            rows = c.execute(
                text(
                    f"SELECT item_id, fingerprint FROM {self.TABLE}"
                    " WHERE workspace_id = :w AND namespace = :n"
                ),
                {"w": workspace_id, "n": namespace},
            )
            return {r[0]: r[1] for r in rows}

    def query(
        self,
        workspace_id: str,
        namespace: str,
        vector: Sequence[float],
        k: int,
        *,
        ids: Collection[str] | None = None,
    ) -> list[VectorHit]:
        if k <= 0 or (ids is not None and not ids):
            return []
        from sqlalchemy import text

        self._check(vector)
        where = "workspace_id = :w AND namespace = :n"
        params: dict[str, Any] = {"w": workspace_id, "n": namespace, "v": _literal(vector), "k": k}
        if ids is not None:
            where += " AND item_id = ANY(:ids)"
            params["ids"] = list(ids)
        sql = text(
            f"SELECT item_id, 1 - (embedding <=> CAST(:v AS vector)) AS score FROM {self.TABLE}"
            f" WHERE {where} ORDER BY embedding <=> CAST(:v AS vector), item_id LIMIT :k"
        )
        with self._engine.connect() as c:
            return [VectorHit(r[0], float(r[1])) for r in c.execute(sql, params)]


__all__ = [
    "InMemoryVectorIndex",
    "PgVectorIndex",
    "VectorHit",
    "VectorIndex",
    "VectorRecord",
    "cosine",
]
