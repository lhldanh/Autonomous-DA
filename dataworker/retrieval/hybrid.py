"""Hybrid ranking: reciprocal-rank fusion of a keyword ranking and a vector ranking.

RRF scores an id by sum(weight / (k + rank)) over the rankings that contain it, so the two
scorers (BM25 and cosine) never need comparable scales. `VectorRanker` keeps an index in step
with the documents the caller says are eligible: it embeds what is new or changed, deletes what
is gone (that is how deprecated memories leave the index) and answers queries restricted to
the eligible ids."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dataworker.retrieval.embedder import Embedder
from dataworker.retrieval.vector import VectorIndex, VectorRecord

log = logging.getLogger(__name__)

RetrievalMode = Literal["keyword", "hybrid"]


@dataclass(frozen=True)
class HybridConfig:
    rrf_k: int = 60
    vector_k: int = 50  # candidates taken from the vector side
    min_similarity: float = 0.2  # a vector hit below this cosine is noise and is dropped
    keyword_weight: float = 1.0
    vector_weight: float = 1.0


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse best-first id lists; returns (id, score) best first, ties broken by id."""
    w = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(w) != len(rankings):
        raise ValueError("one weight per ranking")
    score: dict[str, float] = {}
    for ranking, weight in zip(rankings, w, strict=True):
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            score[item] = score.get(item, 0.0) + weight / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def fingerprint(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\0{text}".encode()).hexdigest()


class VectorRanker:
    def __init__(
        self, embedder: Embedder, index: VectorIndex, config: HybridConfig | None = None
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.config = config or HybridConfig()

    def sync(self, workspace_id: str, namespace: str, docs: Mapping[str, str]) -> None:
        """Make the scope hold exactly `docs` (id -> text): embed new/changed, delete the rest."""
        have = self.index.fingerprints(workspace_id, namespace)
        want = {i: fingerprint(self.embedder.model, t) for i, t in docs.items()}
        stale = [i for i in have if i not in want]
        if stale:
            self.index.delete(workspace_id, namespace, stale)
        todo = [i for i, f in want.items() if have.get(i) != f]
        if todo:
            vectors = self.embedder.embed([docs[i] for i in todo])
            self.index.upsert(
                workspace_id,
                namespace,
                [VectorRecord(i, v, want[i]) for i, v in zip(todo, vectors, strict=True)],
            )

    def rank(
        self,
        workspace_id: str,
        namespace: str,
        query: str,
        *,
        allowed: Sequence[str] | None = None,
        k: int | None = None,
    ) -> list[str]:
        """Ids by cosine similarity to `query`, best first, above `min_similarity`. Any embedder
        or index failure degrades to an empty ranking (keyword-only) and is logged by type."""
        try:
            (qv,) = self.embedder.embed([query])
            hits = self.index.query(
                workspace_id, namespace, qv, k or self.config.vector_k, ids=allowed
            )
        except Exception as e:
            log.warning("vector ranking failed, using keyword only: %s", type(e).__name__)
            return []
        return [h.id for h in hits if h.score >= self.config.min_similarity]


__all__ = [
    "HybridConfig",
    "RetrievalMode",
    "VectorRanker",
    "fingerprint",
    "reciprocal_rank_fusion",
]
