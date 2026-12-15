"""In-memory ``ArtifactStore`` (same contract as ``LocalArtifactStore``, nothing on disk).

For tests, the tool-selection eval and notebooks. Ids are derived exactly like the local store's,
so a derived artifact gets the same id for the same content, query id and SQL digest.
"""

from __future__ import annotations

import hashlib
import io
import re
import threading

import polars as pl

from dataworker.execution.artifacts import ArtifactRef, Provenance

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class InMemoryArtifactStore:
    def __init__(self) -> None:
        self._tables: dict[str, pl.DataFrame] = {}
        self._prov: dict[str, Provenance] = {}
        self._lock = threading.Lock()

    def put(self, table: pl.DataFrame, provenance: Provenance) -> ArtifactRef:
        buf = io.BytesIO()
        table.write_parquet(buf)
        raw = buf.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        run = f"{provenance.query_id}|{provenance.original_sql_sha256}|{digest}"
        artifact_id = "art-" + hashlib.sha256(run.encode()).hexdigest()[:20]
        final = provenance.model_copy(update={"artifact_id": artifact_id, "parquet_sha256": digest})
        with self._lock:
            self._tables[artifact_id] = table.clone()
            self._prov[artifact_id] = final
        return ArtifactRef(artifact_id=artifact_id, parquet_sha256=digest, size_bytes=len(raw))

    def _check(self, artifact_id: str) -> None:
        if not _ID.fullmatch(artifact_id):
            raise ValueError(f"invalid artifact id {artifact_id!r}")

    def read_table(self, artifact_id: str) -> pl.DataFrame:
        self._check(artifact_id)
        with self._lock:
            try:
                return self._tables[artifact_id].clone()
            except KeyError:
                raise FileNotFoundError(artifact_id) from None

    def read_provenance(self, artifact_id: str) -> Provenance:
        self._check(artifact_id)
        with self._lock:
            try:
                return self._prov[artifact_id]
            except KeyError:
                raise FileNotFoundError(artifact_id) from None
