"""Artifact storage for capped query results.

Written by trusted application code (polars), never by Spark: connectors are strictly
read-only and have no write path, so a prompt-injected query cannot make the engine write
anywhere. The agent only ever receives an ``artifact_id``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

import polars as pl
from pydantic import BaseModel

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class Provenance(BaseModel):
    """How an artifact was produced. Stored next to the data, returned with the result."""

    artifact_id: str | None = None
    parquet_sha256: str | None = None
    normalized_sql: str
    original_sql_sha256: str
    connector_kind: str
    dialect: str
    tables: list[str]
    columns: list[str]
    started_at: str  # UTC ISO-8601
    elapsed_ms: int
    row_count: int
    row_cap: int
    truncated: bool
    limit_enforced: int | None
    executor_version: str
    query_id: str


class ArtifactRef(BaseModel):
    artifact_id: str
    parquet_sha256: str
    size_bytes: int


@runtime_checkable
class ArtifactStore(Protocol):
    def put(self, table: pl.DataFrame, provenance: Provenance) -> ArtifactRef: ...

    def read_table(self, artifact_id: str) -> pl.DataFrame: ...

    def read_provenance(self, artifact_id: str) -> Provenance: ...


class LocalArtifactStore:
    """``<root>/<artifact_id>.parquet`` + ``<artifact_id>.json`` (provenance).

    Ids are derived from content and run (``art-`` + 20 hex of sha256), and every id is checked
    against a strict pattern before it touches the file system, so no id can escape ``root``.
    The JSON is written last: its presence means the artifact is complete.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, artifact_id: str, suffix: str) -> Path:
        if not _ID.fullmatch(artifact_id):
            raise ValueError(f"invalid artifact id {artifact_id!r}")
        path = (self.root / f"{artifact_id}{suffix}").resolve()
        if path.parent != self.root:
            raise ValueError(f"invalid artifact id {artifact_id!r}")
        return path

    def put(self, table: pl.DataFrame, provenance: Provenance) -> ArtifactRef:
        fd, tmp_name = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            table.write_parquet(tmp)
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            run = f"{provenance.query_id}|{provenance.original_sql_sha256}|{digest}"
            artifact_id = "art-" + hashlib.sha256(run.encode()).hexdigest()[:20]
            size = tmp.stat().st_size
            os.replace(tmp, self._path(artifact_id, ".parquet"))
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()
        final = provenance.model_copy(update={"artifact_id": artifact_id, "parquet_sha256": digest})
        meta_tmp = self._path(artifact_id, ".json").with_suffix(".json.tmp")
        meta_tmp.write_text(final.model_dump_json(indent=2))
        os.replace(meta_tmp, self._path(artifact_id, ".json"))
        return ArtifactRef(artifact_id=artifact_id, parquet_sha256=digest, size_bytes=size)

    def read_table(self, artifact_id: str) -> pl.DataFrame:
        return pl.read_parquet(self._path(artifact_id, ".parquet"))

    def read_provenance(self, artifact_id: str) -> Provenance:
        return Provenance.model_validate_json(self._path(artifact_id, ".json").read_text())
