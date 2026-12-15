"""ORM table for workspace memory (migration 0004). Not tied to runs: memory outlives them."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from dataworker.db.models import Base, _enum
from dataworker.memory.models import MAX_CONTENT_CHARS, MemoryKind, MemoryStatus


class WorkspaceMemoryRow(Base):
    __tablename__ = "workspace_memory"
    __table_args__ = (
        UniqueConstraint("workspace_id", "kind", "key", "version", name="uq_workspace_memory_ver"),
        # At most one pending candidate and one approved/stale row per key: a conflicting
        # proposal waits as a candidate next to the approved row until a human decides.
        Index(
            "uq_workspace_memory_candidate_key",
            "workspace_id",
            "kind",
            "key",
            unique=True,
            postgresql_where=text("status = 'candidate'"),
        ),
        Index(
            "uq_workspace_memory_live_key",
            "workspace_id",
            "kind",
            "key",
            unique=True,
            postgresql_where=text("status IN ('approved', 'stale')"),
        ),
        Index("ix_workspace_memory_ws_status", "workspace_id", "status", "kind"),
        Index("ix_workspace_memory_ws_sha", "workspace_id", "content_sha256"),
        Index("ix_workspace_memory_ws_run", "workspace_id", "source_run_id"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_workspace_memory_conf"),
        CheckConstraint("version >= 1", name="ck_workspace_memory_version"),
        CheckConstraint(
            f"char_length(content) <= {MAX_CONTENT_CHARS}", name="ck_workspace_memory_content_len"
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64))
    kind: Mapped[MemoryKind] = mapped_column(_enum(MemoryKind, "memory_kind"))
    key: Mapped[str] = mapped_column(String(120))  # normalized
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    status: Mapped[MemoryStatus] = mapped_column(
        _enum(MemoryStatus, "memory_status"), server_default="candidate"
    )
    content: Mapped[str] = mapped_column(Text)
    structured: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    content_sha256: Mapped[str] = mapped_column(String(64))
    source_run_id: Mapped[str | None] = mapped_column(String(64))
    source_agent_run_id: Mapped[str | None] = mapped_column(String(64))
    source_finding_id: Mapped[str | None] = mapped_column(String(128))
    source_step_id: Mapped[str | None] = mapped_column(String(64))
    evidence: Mapped[list[Any]] = mapped_column(JSONB, default=list, server_default="[]")
    confidence: Mapped[float] = mapped_column(Float)
    dataset_hash: Mapped[str | None] = mapped_column(String(128))
    conflicts_with: Mapped[str | None] = mapped_column(String(64))
    superseded_by: Mapped[str | None] = mapped_column(String(64))
    status_reason: Mapped[str | None] = mapped_column(String(32))
    hit_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
