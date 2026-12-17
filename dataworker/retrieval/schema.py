"""Vector side of schema retrieval (tables and columns). The caller supplies the text of every
table and column; this keeps the index in step and ranks them for a question."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from typing import Literal

from dataworker.retrieval.hybrid import HybridConfig, VectorRanker

log = logging.getLogger(__name__)

Kind = Literal["table", "column"]


class SchemaVectorRanker:
    def __init__(self, ranker: VectorRanker, *, scope: str = "schema") -> None:
        self._ranker = ranker
        self.scope = scope  # the vector "workspace": one per schema / datasource
        self._synced: dict[Kind, str] = {}

    @property
    def config(self) -> HybridConfig:
        return self._ranker.config

    def rank(self, kind: Kind, docs: Mapping[str, str], question: str) -> list[str]:
        digest = hashlib.sha256("\n".join(f"{k}\0{v}" for k, v in sorted(docs.items())).encode())
        if self._synced.get(kind) != digest.hexdigest():
            try:
                self._ranker.sync(self.scope, f"schema_{kind}", docs)
            except Exception as e:
                log.warning("schema index sync failed: %s", type(e).__name__)
                return []
            self._synced[kind] = digest.hexdigest()
        return self._ranker.rank(self.scope, f"schema_{kind}", question, allowed=list(docs))


__all__ = ["Kind", "SchemaVectorRanker"]
