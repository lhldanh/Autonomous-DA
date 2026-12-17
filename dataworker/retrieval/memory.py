"""Vector side of memory retrieval. The memory module hands over exactly the APPROVED, unexpired
memories (id -> text); each call syncs the workspace's index with that set, so a memory that is
deprecated (rejected, superseded, stale, expired, deleted) is evicted from the index, and the
query is restricted to the same ids. Nothing else is ever embedded."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from dataworker.retrieval.hybrid import HybridConfig, VectorRanker

log = logging.getLogger(__name__)
NAMESPACE = "memory"


class MemoryVectorRanker:
    def __init__(self, ranker: VectorRanker) -> None:
        self._ranker = ranker

    @property
    def config(self) -> HybridConfig:
        return self._ranker.config

    def rank(self, workspace_id: str, approved: Mapping[str, str], query: str) -> list[str]:
        """Ids of `approved` (id -> text; the workspace's whole approved set, not a kind-filtered
        subset, which would evict the rest of the index) most similar to `query`, best first."""
        try:
            self._ranker.sync(workspace_id, NAMESPACE, approved)
        except Exception as e:  # embedder or index down: keyword-only this time
            log.warning("memory index sync failed: %s", type(e).__name__)
            return []
        return self._ranker.rank(workspace_id, NAMESPACE, query, allowed=list(approved))


__all__ = ["NAMESPACE", "MemoryVectorRanker"]
