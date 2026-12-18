"""Vector side of schema retrieval (tables and columns). The caller supplies the text of every
table and column; this keeps the index in step and ranks them for a question."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

from dataworker.retrieval.hybrid import HybridConfig, VectorRanker

log = logging.getLogger(__name__)

Kind = Literal["table", "column"]


def _clean_location(value: Any) -> str:
    """A url or path with credentials, query and fragment removed (never part of the key)."""
    text = str(value)
    if "://" not in text:
        return text
    parts = urlsplit(re.sub(r"^jdbc:", "", text))
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


def datasource_fingerprint(connector: Any) -> str:
    """Short hash of what a connector reads: kind, dialect, location (url or file paths, without
    credentials) and table names. Two runs on the same datasource get the same value; runs on
    different datasources do not, so they never share (or overwrite) each other's vectors."""
    try:
        caps = connector.capabilities
        kind, dialect = str(caps.kind), str(caps.dialect)
    except Exception:
        kind = dialect = ""
    try:
        tables = sorted(connector.list_tables())
    except Exception:
        tables = []
    where: list[str] = []
    sources = [getattr(connector, "_source", None), *getattr(connector, "_sources", {}).values()]
    for src in sources:
        for attr in ("url", "path", "uri", "location"):
            if src is not None and getattr(src, attr, None):
                where.append(_clean_location(getattr(src, attr)))
    raw = "|".join([kind, dialect, ",".join(sorted(where)), ",".join(tables)])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class SchemaVectorRanker:
    def __init__(self, ranker: VectorRanker, *, scope: str = "schema") -> None:
        self._ranker = ranker
        self.scope = scope  # the vector "workspace": one per schema / datasource

    def for_datasource(self, fingerprint: str) -> SchemaVectorRanker:
        """The same ranker over a scope of its own: `schema:<fingerprint>` (fits the 64-character
        workspace key of the vector table, so no migration is needed)."""
        return SchemaVectorRanker(self._ranker, scope=f"{self.scope.split(':')[0]}:{fingerprint}")

    @property
    def config(self) -> HybridConfig:
        return self._ranker.config

    def rank(self, kind: Kind, docs: Mapping[str, str], question: str) -> list[str]:
        try:  # cheap when nothing changed: it compares fingerprints and embeds only the difference
            self._ranker.sync(self.scope, f"schema_{kind}", docs)
        except Exception as e:
            log.warning("schema index sync failed: %s", type(e).__name__)
            return []
        return self._ranker.rank(self.scope, f"schema_{kind}", question, allowed=list(docs))


__all__ = ["Kind", "SchemaVectorRanker", "datasource_fingerprint"]
