"""`/datasources`: upload data files (SQLite/CSV/Excel, never SQL scripts) and list them.

Off unless ``DATASOURCES_ENABLED=1`` and never mounted in replay-only mode. When
``DATASOURCES_TOKEN`` is set, every call needs it in ``X-Datasources-Token`` (constant-time check).
Uploads are streamed to a temp file under a byte cap, ingested into read-only CSV tables and the
temp file is removed; nothing in the file is executed.
"""

from __future__ import annotations

import hmac
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, UploadFile
from pydantic import BaseModel

from dataworker.api.errors import ApiError
from dataworker.api.settings import ApiSettings
from dataworker.datasources import DataSource, DataSourceRegistry, IngestError
from dataworker.datasources.registry import DataSourceNotFound

TOKEN_HEADER = "X-Datasources-Token"
UPLOAD_PATH = "/datasources"


class DataSourceList(BaseModel):
    items: list[DataSource]


def install_datasource_routes(app: FastAPI, registry: DataSourceRegistry, cfg: ApiSettings) -> None:
    def authorised(
        token: Annotated[str | None, Header(alias=TOKEN_HEADER)] = None,
    ) -> None:
        if cfg.datasources_token and not hmac.compare_digest(
            (token or "").encode(), cfg.datasources_token.encode()
        ):
            raise ApiError(403, "datasources_forbidden", f"missing or wrong {TOKEN_HEADER}")

    router = APIRouter(prefix="/datasources", dependencies=[Depends(authorised)])

    @router.get("", response_model=DataSourceList)
    def list_sources() -> DataSourceList:
        return DataSourceList(items=registry.list())

    @router.get("/{source_id}", response_model=DataSource)
    def get_source(source_id: str) -> DataSource:
        try:
            return registry.get(source_id)
        except DataSourceNotFound:
            raise ApiError(404, "datasource_not_found", "no such data source") from None

    @router.post("", status_code=201, response_model=DataSource)
    async def upload(file: UploadFile, name: str | None = None) -> DataSource:
        cap = cfg.datasources_max_upload_bytes
        with tempfile.TemporaryDirectory(prefix="upload-") as tmp:
            path = Path(tmp) / "upload.bin"
            size = 0
            with path.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > cap:
                        raise ApiError(413, "upload_too_large", f"the file is over {cap} bytes")
                    out.write(chunk)
            if size == 0:
                raise ApiError(422, "empty_file", "the file is empty")
            try:
                return registry.add(path, file.filename or "upload", name)
            except IngestError as exc:
                raise ApiError(422, exc.code, str(exc)) from exc

    @router.delete("/{source_id}", status_code=204)
    def delete_source(source_id: str) -> None:
        try:
            registry.delete(source_id)
        except DataSourceNotFound:
            raise ApiError(404, "datasource_not_found", "no such data source") from None

    app.include_router(router)
