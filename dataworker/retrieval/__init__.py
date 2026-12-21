"""Hybrid retrieval (keyword + vector) for schema items and approved memories. Default off."""

from dataworker.retrieval.embedder import (
    Embedder,
    EmbeddingError,
    FakeEmbedder,
    OpenAIEmbedder,
    embedder_from_settings,
)
from dataworker.retrieval.factory import HybridRetrieval, make_hybrid, make_vector_index
from dataworker.retrieval.hybrid import (
    HybridConfig,
    RetrievalMode,
    VectorRanker,
    reciprocal_rank_fusion,
)
from dataworker.retrieval.memory import MemoryVectorRanker
from dataworker.retrieval.recall import (
    LabelledQuery,
    RecallReport,
    compare_retrievers,
    recall_at_k,
)
from dataworker.retrieval.schema import SchemaVectorRanker
from dataworker.retrieval.vector import (
    InMemoryVectorIndex,
    PgVectorIndex,
    VectorHit,
    VectorIndex,
    VectorRecord,
)

__all__ = [
    "Embedder",
    "EmbeddingError",
    "FakeEmbedder",
    "HybridConfig",
    "HybridRetrieval",
    "InMemoryVectorIndex",
    "LabelledQuery",
    "MemoryVectorRanker",
    "OpenAIEmbedder",
    "PgVectorIndex",
    "RecallReport",
    "RetrievalMode",
    "SchemaVectorRanker",
    "VectorHit",
    "VectorIndex",
    "VectorRanker",
    "VectorRecord",
    "compare_retrievers",
    "embedder_from_settings",
    "make_hybrid",
    "make_vector_index",
    "recall_at_k",
    "reciprocal_rank_fusion",
]
