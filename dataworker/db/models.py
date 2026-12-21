"""ORM models for run bookkeeping, all in schema `app` (owned by `app_rw`)."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "app"


class Base(DeclarativeBase):
    metadata = MetaData(schema=SCHEMA)


class RunStatus(enum.StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PARTIAL = "partial"


class EventType(enum.StrEnum):
    NODE_START = "node_start"
    NODE_END = "node_end"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    CHECKPOINT = "checkpoint"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    ERROR = "error"


class AgentRole(enum.StrEnum):
    ORCHESTRATOR = "orchestrator"
    INVESTIGATOR = "investigator"
    VERIFIER = "verifier"
    PLANNER = "planner"
    CRITIC = "critic"


class AgentStatus(enum.StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BUDGET_EXHAUSTED = "budget_exhausted"  # returned what it had; the run itself carries on


def _enum(cls: type[enum.StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK (not a native PG enum): adding a value is a plain migration.
    return Enum(
        cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=24,
        values_callable=lambda e: [m.value for m in e],
    )


class AnalysisRun(Base):
    __tablename__ = "analysis_run"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # idempotent run id
    objective: Mapped[str] = mapped_column(Text)
    status: Mapped[RunStatus] = mapped_column(
        _enum(RunStatus, "run_status"), default=RunStatus.PENDING, server_default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    error: Mapped[str | None] = mapped_column(Text)
    last_seq: Mapped[int] = mapped_column(Integer, default=0, server_default="0")  # event counter


class RunEvent(Base):
    __tablename__ = "run_event"
    __table_args__ = (
        UniqueConstraint("run_id", "seq", name="uq_run_event_run_seq"),
        UniqueConstraint("run_id", "idempotency_key", name="uq_run_event_run_idem"),
        Index("ix_run_event_run_seq", "run_id", "seq"),
        Index("ix_run_event_run_agent_seq", "run_id", "agent_run_id", "seq"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE")
    )
    seq: Mapped[int] = mapped_column(Integer)  # 1.. per run, gapless unless an emit rolled back
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    node: Mapped[str | None] = mapped_column(String(128))
    event_type: Mapped[EventType] = mapped_column(_enum(EventType, "event_type"))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    payload_truncated: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    # Deterministic per logical event; NULLs are distinct, so keyless events never collide.
    idempotency_key: Mapped[str | None] = mapped_column(String(200))
    # The agent that produced the event (NULL: the run itself, i.e. the orchestrator's own work).
    agent_run_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.agent_run.id", ondelete="SET NULL")
    )


class AgentRunRow(Base):
    """One agent invocation inside a run; `parent_agent_run_id` makes the tree (orchestrator ->
    investigators). Defined here, not next to the agents package, so the metadata always knows the
    table that `run_event.agent_run_id` points at."""

    __tablename__ = "agent_run"
    __table_args__ = (
        Index("ix_agent_run_run", "run_id"),
        Index("ix_agent_run_parent", "parent_agent_run_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE")
    )
    parent_agent_run_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.agent_run.id", ondelete="CASCADE")
    )
    role: Mapped[AgentRole] = mapped_column(_enum(AgentRole, "agent_role"))
    status: Mapped[AgentStatus] = mapped_column(
        _enum(AgentStatus, "agent_status"), default=AgentStatus.PENDING, server_default="pending"
    )
    brief: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    max_tokens: Mapped[int | None] = mapped_column(Integer)
    max_steps: Mapped[int | None] = mapped_column(Integer)
    max_sql_calls: Mapped[int | None] = mapped_column(Integer)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    steps_used: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    sql_calls_used: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result_summary: Mapped[str | None] = mapped_column(Text)
    findings_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    error: Mapped[str | None] = mapped_column(Text)


class RunFinding(Base):
    """Append-only findings ledger rows. The finding itself is a JSON document, so new optional
    `Finding` fields need no migration; `step_id` records which plan step produced it."""

    __tablename__ = "run_finding"
    __table_args__ = (Index("ix_run_finding_run_step", "run_id", "step_id"),)

    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE"), primary_key=True
    )
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, autoincrement=True, unique=True)
    step_id: Mapped[str | None] = mapped_column(String(64))
    finding: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
