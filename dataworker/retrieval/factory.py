"""Assemble the hybrid retrieval pieces from settings (`PIPELINE_RETRIEVAL_MODE=hybrid`)."""

from __future__ import annotations

from dataclasses import dataclass

from dataworker.config import Settings, get_settings
from dataworker.retrieval.embedder import Embedder, embedder_from_settings
from dataworker.retrieval.hybrid import HybridConfig, VectorRanker
from dataworker.retrieval.memory import MemoryVectorRanker
from dataworker.retrieval.schema import SchemaVectorRanker
from dataworker.retrieval.vector import InMemoryVectorIndex, PgVectorIndex, VectorIndex


@dataclass(frozen=True)
class HybridRetrieval:
    """The vector rankers the pipeline hands to memory and schema retrieval."""

    memory: MemoryVectorRanker
    schema: SchemaVectorRanker


def make_vector_index(settings: Settings) -> VectorIndex:
    if settings.vector_store == "pgvector":
        from dataworker.db import make_engine

        return PgVectorIndex(make_engine(settings.database_url), dim=settings.embedding_dim)
    return InMemoryVectorIndex()


def make_hybrid(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    index: VectorIndex | None = None,
    config: HybridConfig | None = None,
) -> HybridRetrieval:
    s = settings or get_settings()
    ranker = VectorRanker(
        embedder or embedder_from_settings(s), index or make_vector_index(s), config
    )
    return HybridRetrieval(memory=MemoryVectorRanker(ranker), schema=SchemaVectorRanker(ranker))


__all__ = ["HybridRetrieval", "make_hybrid", "make_vector_index"]
