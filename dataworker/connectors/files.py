"""Spark file connector: Parquet and CSV (incl. hive-partitioned) as read-only views (ADA-30).

Read-only by construction: files are only ever read by trusted registration code, queries are
restricted to SELECT over the registered views, and deployments should mount the data
directory read-only (``:ro`` in Compose) so the OS enforces it as well.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote

from pydantic import BaseModel, Field

from dataworker.connectors.base import (
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    PartitionStat,
    TableInfo,
)
from dataworker.connectors.spark_base import SparkConnectorBase, iter_partition_columns
from dataworker.connectors.spark_session import DEFAULT_POOL

if TYPE_CHECKING:
    from pyspark.sql import SparkSession  # pyright: ignore[reportMissingImports]

_VIEW_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class FileSource(BaseModel):
    """One logical table backed by a file, a directory of files, or a hive-partitioned root."""

    name: str
    path: Path
    format: Literal["parquet", "csv"] = "parquet"
    options: dict[str, str] = Field(default_factory=dict)  # e.g. {"header": "true"}


class SparkFilesConnector(SparkConnectorBase):
    _capabilities = ConnectorCapabilities(
        kind="files",
        supports_dry_run=True,
        supports_cancellation=True,
        max_rows=10_000,
        supports_partition_stats=True,
        read_only=True,
    )

    def __init__(
        self,
        sources: list[FileSource],
        *,
        pool: str = DEFAULT_POOL,
        spark: SparkSession | None = None,
    ) -> None:
        super().__init__(pool=pool, spark=spark)
        self._sources = {s.name: s for s in sources}
        for s in sources:
            if not _VIEW_NAME.match(s.name):
                raise ValueError(f"invalid table name {s.name!r}")
        self._registered = False

    def _ensure_ready(self) -> None:
        if self._registered:
            return
        for src in self._sources.values():
            if not src.path.exists():
                raise ConnectorError(
                    ErrorKind.SOURCE_UNAVAILABLE, f"path for table {src.name!r} does not exist"
                )
            reader = self.spark.read.format(src.format)
            if src.format == "csv":
                reader = reader.option("header", "true").option("inferSchema", "true")
            reader = reader.options(**src.options)
            if src.format == "parquet" and src.path.is_dir():
                # Keep year=/month= partition columns when the root dir is given.
                reader = reader.option("basePath", str(src.path))
            try:
                df = reader.load(str(src.path))
            except Exception as exc:
                raise self._map_error(exc) from exc
            self._register(src.name, df)
        self._registered = True

    def list_tables(self) -> list[str]:
        return sorted(self._sources)

    def describe_table(self, name: str) -> TableInfo:
        if name not in self._sources:
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")
        self._ensure_ready()
        info = super().describe_table(name)
        src = self._sources[name]
        files = _data_files(src)
        root = src.path if src.path.is_dir() else src.path.parent
        info.partition_columns = iter_partition_columns(root, files) if src.path.is_dir() else []
        info.file_count = len(files)
        info.size_bytes = sum(f.stat().st_size for f in files)
        return info

    def partition_stats(self, name: str) -> list[PartitionStat]:
        """Sizes per hive partition from the file listing only (no Spark job, no data read)."""
        if name not in self._sources:
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")
        src = self._sources[name]
        if not src.path.exists():
            raise ConnectorError(
                ErrorKind.SOURCE_UNAVAILABLE, f"path for table {name!r} does not exist"
            )
        return collect_partition_stats(src.path, _data_files(src))


def collect_partition_stats(root: Path, files: list[Path]) -> list[PartitionStat]:
    """Group data files by their ``key=value`` directories under ``root`` (pure, testable)."""
    if root.is_file():
        return []
    groups: dict[tuple[tuple[str, str], ...], list[int]] = {}
    for f in files:
        parts = f.relative_to(root).parts[:-1]
        key = tuple((k, unquote(v)) for k, v in (p.split("=", 1) for p in parts if "=" in p))
        agg = groups.setdefault(key, [0, 0])
        agg[0] += 1
        agg[1] += f.stat().st_size
    return [
        PartitionStat(values=dict(key), files=n, size_bytes=size)
        for key, (n, size) in sorted(groups.items())
    ]


def _data_files(src: FileSource) -> list[Path]:
    if src.path.is_file():
        return [src.path]
    suffix = "." + src.format
    return sorted(
        p
        for p in src.path.rglob("*")
        if p.is_file() and p.suffix == suffix and not p.name.startswith(("_", "."))
    )
