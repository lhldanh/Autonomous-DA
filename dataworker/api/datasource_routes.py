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
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from dataworker.api.errors import ApiError
from dataworker.api.settings import ApiSettings
from dataworker.datasources import DataSource, DataSourceRegistry, IngestError
from dataworker.datasources.live import (
    LiveConnection,
    LiveError,
    SecretBox,
    check_host_allowed,
    connect_and_describe,
)
from dataworker.datasources.registry import DataSourceNotFound
from dataworker.datasources.relations import RelationshipView

TOKEN_HEADER = "X-Datasources-Token"
UPLOAD_PATH = "/datasources"


class DataSourceList(BaseModel):
    items: list[DataSource]
    live_enabled: bool = False  # can this server connect to a live PostgreSQL/MySQL database


class RelationshipList(BaseModel):
    computed: bool  # False until the first run over this source has profiled it
    items: list[RelationshipView]


class LiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    connection: LiveConnection


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    decision: Literal["accepted", "rejected"] | None  # null clears the decision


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
        live = cfg.datasources_live_enabled and bool(cfg.datasources_secret_key)
        return DataSourceList(items=registry.list(), live_enabled=live)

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

    @router.post("/live", status_code=201, response_model=DataSource)
    def connect_live(body: LiveRequest) -> DataSource:
        if not cfg.datasources_live_enabled or not cfg.datasources_secret_key:
            raise ApiError(
                403,
                "live_disabled",
                "live connections are off (DATASOURCES_LIVE_ENABLED, DATASOURCES_SECRET_KEY)",
            )
        try:
            box = SecretBox(cfg.datasources_secret_key)
            check_host_allowed(body.connection.host, cfg.datasources_live_host_list)
            tables, descriptions = connect_and_describe(body.connection)
            return registry.add_live(body.name, body.connection, box, tables, descriptions)
        except LiveError as exc:
            status = 403 if exc.code in {"host_not_allowed", "role_not_read_only"} else 422
            raise ApiError(status, exc.code, str(exc)) from exc

    @router.get("/{source_id}/relationships", response_model=RelationshipList)
    def relationships(source_id: str) -> RelationshipList:
        try:
            computed = registry.relationships(source_id) is not None
            return RelationshipList(computed=computed, items=registry.relationship_views(source_id))
        except DataSourceNotFound:
            raise ApiError(404, "datasource_not_found", "no such data source") from None

    @router.post("/{source_id}/relationships", response_model=RelationshipList)
    def decide(source_id: str, body: DecisionRequest) -> RelationshipList:
        try:
            registry.decide(source_id, body.key, body.decision)
            return RelationshipList(computed=True, items=registry.relationship_views(source_id))
        except DataSourceNotFound:
            raise ApiError(404, "relationship_not_found", "no such data source or join") from None

    @router.delete("/{source_id}", status_code=204)
    def delete_source(source_id: str) -> None:
        try:
            registry.delete(source_id)
        except DataSourceNotFound:
            raise ApiError(404, "datasource_not_found", "no such data source") from None

    app.include_router(router)
