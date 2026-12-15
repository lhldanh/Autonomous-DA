"""`/memory`: the human review surface for workspace memory (ADA-307). See docs/api.md.

Everything goes through the `MemoryManager` as a `human_reviewer` actor; this module never touches
a store. Authorisation: the API has no user model, so the endpoints need the configured
`MEMORY_ADMIN_TOKEN` in the `X-Memory-Admin-Token` header (compared in constant time). Unset token:
403 `memory_admin_disabled`. Replay-only demo: 403 `demo_replay_only` for every `/memory` route.
Every response is redacted once more (secret-looking keys and values masked).
"""

from __future__ import annotations

import hmac
import json
import re
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from dataworker.api.errors import ApiError
from dataworker.api.ratelimit import InMemoryRateLimiter, RateLimiter
from dataworker.api.settings import ApiSettings
from dataworker.events.payload import default_redact
from dataworker.memory import (
    IllegalMemoryTransition,
    Memory,
    MemoryAccessDenied,
    MemoryActor,
    MemoryConflict,
    MemoryKind,
    MemoryManager,
    MemoryNotFound,
    MemoryStatus,
    StalenessContext,
    human_actor,
)
from dataworker.memory.models import MAX_CONTENT_CHARS, MAX_STRUCTURED_BYTES
from dataworker.memory.staleness import negative_feedback

DEFAULT_WORKSPACE = "default"
TOKEN_HEADER = "X-Memory-Admin-Token"
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_WORKSPACE = r"^[A-Za-z0-9_.-]{1,64}$"
MAX_PAGE = 100
MAX_SCAN = 10_000
Workspace = Annotated[str, Query(pattern=_WORKSPACE)]


class EvidenceOut(BaseModel):
    kind: str
    id: str
    run_id: str


class MemoryOut(BaseModel):
    id: str
    workspace_id: str
    kind: MemoryKind
    key: str
    version: int
    status: MemoryStatus
    content: str
    structured: dict[str, Any]
    confidence: float
    evidence: list[EvidenceOut]
    source_run_id: str | None
    source_agent_run_id: str | None
    dataset_hash: str | None
    conflicts_with: str | None
    superseded_by: str | None
    status_reason: str | None
    hit_count: int
    negative_feedback: int
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None


class MemoryPage(BaseModel):
    workspace_id: str
    items: list[MemoryOut]
    total: int
    limit: int
    offset: int


class MemoryDetail(BaseModel):
    memory: MemoryOut
    history: list[MemoryOut]  # every version of the key, oldest first (includes `memory`)
    evidence: list[EvidenceOut]


class EditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=MAX_CONTENT_CHARS)
    structured: dict[str, Any] | None = None


class ErasedRow(BaseModel):
    id: str
    version: int
    status: MemoryStatus


class DeleteResult(BaseModel):
    workspace_id: str
    kind: MemoryKind
    key: str
    deleted: int
    erased: list[ErasedRow]  # ids, versions and statuses only: the text is gone for good


class SweepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_hash: str | None = Field(default=None, max_length=128)
    schema_fingerprints: dict[str, str] = Field(default_factory=dict, max_length=500)


class SweepResult(BaseModel):
    workspace_id: str
    marked: list[MemoryOut]


def to_out(m: Memory) -> MemoryOut:
    safe: dict[str, Any] = default_redact(
        {"content": m.content, "structured": dict(m.structured), "key": m.key}
    )
    return MemoryOut(
        id=m.id,
        workspace_id=m.workspace_id,
        kind=m.kind,
        key=safe["key"],
        version=m.version,
        status=m.status,
        content=safe["content"],
        structured=safe["structured"],
        confidence=m.confidence,
        evidence=[EvidenceOut(kind=e.kind, id=e.id, run_id=e.run_id) for e in m.evidence],
        source_run_id=m.source_run_id,
        source_agent_run_id=m.source_agent_run_id,
        dataset_hash=m.dataset_hash,
        conflicts_with=m.conflicts_with,
        superseded_by=m.superseded_by,
        status_reason=m.status_reason,
        hit_count=m.hit_count,
        negative_feedback=negative_feedback(m),
        created_at=m.created_at,
        updated_at=m.updated_at,
        last_used_at=m.last_used_at,
        expires_at=m.expires_at,
    )


def _matches(m: Memory, q: str) -> bool:
    needle = q.casefold()
    return needle in m.key.casefold() or needle in m.content.casefold()


def install_memory_routes(
    app: FastAPI,
    manager: MemoryManager | None,
    cfg: ApiSettings,
    limiter: RateLimiter | None = None,
) -> None:
    """Mount `/memory`. With no manager every route answers 503 `memory_unavailable` (after the
    demo, rate-limit and token checks)."""
    rate = limiter or InMemoryRateLimiter(cfg.memory_rate_limit_per_minute)
    token = cfg.memory_admin_token.encode()

    def client_key(request: Request) -> str:
        if cfg.trust_forwarded_for and (fwd := request.headers.get("x-forwarded-for")):
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def guard(
        request: Request,
        x_memory_admin_token: Annotated[str | None, Header()] = None,
    ) -> None:
        if cfg.demo_replay_only:
            raise ApiError(403, "demo_replay_only", "this server is read-only (replay demo)")
        if (retry := rate.hit(client_key(request))) is not None:
            raise ApiError(
                429,
                "rate_limited",
                "too many memory requests; retry later",
                headers={"Retry-After": str(max(int(retry) + 1, 1))},
            )
        if not token:
            raise ApiError(403, "memory_admin_disabled", "memory review is not enabled")
        given = (x_memory_admin_token or "").encode()
        if not hmac.compare_digest(given, token):
            raise ApiError(401, "unauthorized", f"missing or invalid {TOKEN_HEADER}")

    def mgr() -> MemoryManager:
        if manager is None:
            raise ApiError(503, "memory_unavailable", "no memory store is configured")
        return manager

    def actor(workspace: str) -> MemoryActor:
        return human_actor(workspace, label="memory_admin")

    def check_id(memory_id: str) -> None:
        if not _ID.fullmatch(memory_id):
            raise ApiError(404, "memory_not_found", "no such memory")

    def fail(exc: Exception) -> ApiError:
        if isinstance(exc, MemoryNotFound):
            return ApiError(404, "memory_not_found", "no such memory")
        if isinstance(exc, IllegalMemoryTransition):
            return ApiError(409, "illegal_transition", str(exc))
        if isinstance(exc, MemoryConflict):
            return ApiError(409, "memory_conflict", "another memory holds this key")
        if isinstance(exc, MemoryAccessDenied):
            return ApiError(403, "memory_access_denied", "not allowed")
        if isinstance(exc, ValueError):
            return ApiError(422, "edit_refused", str(exc)[:300])
        raise exc

    router = APIRouter(prefix="/memory", dependencies=[Depends(guard)])

    @router.get("", response_model=MemoryPage)
    def list_memories(
        workspace: Workspace = DEFAULT_WORKSPACE,
        kind: MemoryKind | None = None,
        status: MemoryStatus | None = None,
        text: Annotated[str | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
        offset: Annotated[int, Query(ge=0, le=MAX_SCAN)] = 0,
    ) -> MemoryPage:
        m = mgr()
        rows = m.list(
            workspace,
            kinds=[kind] if kind else None,
            statuses=[status] if status else None,
            limit=MAX_SCAN,
            actor=actor(workspace),
        )
        if text and text.strip():
            rows = [r for r in rows if _matches(r, text.strip())]
        page = rows[offset : offset + limit]
        return MemoryPage(
            workspace_id=workspace,
            items=[to_out(r) for r in page],
            total=len(rows),
            limit=limit,
            offset=offset,
        )

    @router.post("/sweep", response_model=SweepResult)
    def sweep(
        body: SweepRequest | None = None, workspace: Workspace = DEFAULT_WORKSPACE
    ) -> SweepResult:
        m = mgr()
        ctx = None
        if body is not None and (body.dataset_hash or body.schema_fingerprints):
            ctx = StalenessContext(
                dataset_hash=body.dataset_hash, schema_fingerprints=body.schema_fingerprints
            )
        try:
            marked = m.sweep_stale(workspace, ctx, actor=actor(workspace))
        except Exception as exc:
            raise fail(exc) from exc
        return SweepResult(workspace_id=workspace, marked=[to_out(r) for r in marked])

    @router.get("/{memory_id}", response_model=MemoryDetail)
    def get_memory(memory_id: str, workspace: Workspace = DEFAULT_WORKSPACE) -> MemoryDetail:
        check_id(memory_id)
        m = mgr()
        try:
            row = m.get(workspace, memory_id, actor=actor(workspace))
            hist = m.history(workspace, row.kind, row.key, actor=actor(workspace))
        except Exception as exc:
            raise fail(exc) from exc
        out = to_out(row)
        return MemoryDetail(memory=out, history=[to_out(h) for h in hist], evidence=out.evidence)

    @router.post("/{memory_id}/approve", response_model=MemoryOut)
    def approve(memory_id: str, workspace: Workspace = DEFAULT_WORKSPACE) -> MemoryOut:
        check_id(memory_id)
        m = mgr()
        who = actor(workspace)
        try:
            row = m.get(workspace, memory_id, actor=who)
            if row.status is MemoryStatus.STALE:  # re-approve against the current snapshot
                out = m.revalidate(workspace, memory_id, actor=who)
            else:
                out = m.approve(workspace, memory_id, actor=who)
        except Exception as exc:
            raise fail(exc) from exc
        return to_out(out)

    @router.post("/{memory_id}/reject", response_model=MemoryOut)
    def reject(memory_id: str, workspace: Workspace = DEFAULT_WORKSPACE) -> MemoryOut:
        check_id(memory_id)
        try:
            out = mgr().reject(workspace, memory_id, actor=actor(workspace))
        except Exception as exc:
            raise fail(exc) from exc
        return to_out(out)

    @router.patch("/{memory_id}", response_model=MemoryOut)
    def edit(
        memory_id: str, body: EditRequest, workspace: Workspace = DEFAULT_WORKSPACE
    ) -> MemoryOut:
        check_id(memory_id)
        if body.structured is not None:
            size = len(json.dumps(body.structured, default=str).encode())
            if size > MAX_STRUCTURED_BYTES:
                raise ApiError(422, "structured_too_large", "structured exceeds the size limit")
        try:
            out = mgr().edit(
                workspace,
                memory_id,
                content=body.content,
                structured=body.structured,
                actor=actor(workspace),
            )
        except Exception as exc:
            raise fail(exc) from exc
        return to_out(out)

    @router.delete("/{memory_id}", response_model=DeleteResult)
    def delete(memory_id: str, workspace: Workspace = DEFAULT_WORKSPACE) -> DeleteResult:
        check_id(memory_id)
        m = mgr()
        who = actor(workspace)
        try:
            row = m.get(workspace, memory_id, actor=who)
            lineage = m.history(workspace, row.kind, row.key, actor=who)
            n = m.delete(workspace, memory_id, actor=who)
        except Exception as exc:
            raise fail(exc) from exc
        return DeleteResult(
            workspace_id=workspace,
            kind=row.kind,
            key=row.key,
            deleted=n,
            erased=[ErasedRow(id=r.id, version=r.version, status=r.status) for r in lineage],
        )

    app.include_router(router)
