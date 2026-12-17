"""A directory of ingested data sources: ``<root>/<id>/{manifest.json,descriptions.json,data/}``."""

from __future__ import annotations

import datetime as dt
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from dataworker.connectors.files import FileSource
from dataworker.datasources.ingest import IngestLimits, ingest_file
from dataworker.datasources.models import TableMeta
from dataworker.text2sql.linking import CatalogDescriptions

DATASOURCE_ID = re.compile(r"^ds_[0-9a-f]{12}$")


class DataSource(BaseModel):
    id: str
    name: str
    kind: str
    created_at: str
    tables: list[TableMeta] = Field(default_factory=list)


class DataSourceNotFound(LookupError):
    pass


class DataSourceRegistry:
    def __init__(self, root: Path | str, limits: IngestLimits | None = None) -> None:
        self.root = Path(root)
        self.limits = limits or IngestLimits()
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, source_id: str) -> Path:
        if not DATASOURCE_ID.fullmatch(source_id):
            raise DataSourceNotFound(source_id)
        return self.root / source_id

    def add(self, upload: Path, original_name: str, name: str | None = None) -> DataSource:
        """Ingest ``upload`` (a file the caller owns) atomically; raises ``IngestError``."""
        source_id = f"ds_{uuid.uuid4().hex[:12]}"
        stage = Path(tempfile.mkdtemp(prefix=".ingest-", dir=self.root))
        try:
            result = ingest_file(upload, original_name, stage / "data", self.limits)
            source = DataSource(
                id=source_id,
                name=(name or Path(original_name).stem or "data source")[:80],
                kind=result.kind,
                created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                tables=result.tables,
            )
            (stage / "descriptions.json").write_text(
                result.descriptions.model_dump_json(indent=1), encoding="utf-8"
            )
            (stage / "manifest.json").write_text(source.model_dump_json(indent=1), encoding="utf-8")
            stage.rename(self._dir(source_id))
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return source

    def get(self, source_id: str) -> DataSource:
        path = self._dir(source_id) / "manifest.json"
        if not path.is_file():
            raise DataSourceNotFound(source_id)
        return DataSource.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[DataSource]:
        out = []
        for d in sorted(self.root.glob("ds_*")):
            try:
                out.append(self.get(d.name))
            except (DataSourceNotFound, ValueError):
                continue
        return sorted(out, key=lambda s: s.created_at, reverse=True)

    def delete(self, source_id: str) -> None:
        d = self._dir(source_id)
        if not d.is_dir():
            raise DataSourceNotFound(source_id)
        shutil.rmtree(d)

    def descriptions(self, source_id: str) -> CatalogDescriptions:
        self.get(source_id)
        return CatalogDescriptions.load(self._dir(source_id) / "descriptions.json")

    def file_sources(self, source_id: str) -> list[FileSource]:
        source = self.get(source_id)
        data = self._dir(source_id) / "data"
        return [
            FileSource(name=t.name, path=data / f"{t.name}.csv", format="csv")
            for t in source.tables
        ]
