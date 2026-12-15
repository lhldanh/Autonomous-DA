"""ORM tables for the plan tree (migration 0002). All rows are keyed by (run_id, rev)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from dataworker.db.models import SCHEMA, Base, _enum
from dataworker.planning.models import HypothesisStatus, StepStatus


class PlanRevisionRow(Base):
    __tablename__ = "plan_revision"

    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE"), primary_key=True
    )
    rev: Mapped[int] = mapped_column(Integer, primary_key=True)
    reason: Mapped[str | None] = mapped_column(Text)  # why this revision replaced the last one
    prompt_version: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PlanHypothesisRow(Base):
    __tablename__ = "plan_hypothesis"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "rev"],
            [f"{SCHEMA}.plan_revision.run_id", f"{SCHEMA}.plan_revision.rev"],
            ondelete="CASCADE",
        ),
    )

    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE"), primary_key=True
    )
    rev: Mapped[int] = mapped_column(Integer, primary_key=True)
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    position: Mapped[int] = mapped_column(Integer)  # order within the revision
    statement: Mapped[str] = mapped_column(Text)
    status: Mapped[HypothesisStatus] = mapped_column(
        _enum(HypothesisStatus, "hypothesis_status"),
        default=HypothesisStatus.OPEN,
        server_default="open",
    )
    confidence: Mapped[float | None] = mapped_column(Float)
    parent_id: Mapped[str | None] = mapped_column(String(40))
    # Set on every row of the old revision when a newer one is saved; rows are never deleted.
    superseded_by_rev: Mapped[int | None] = mapped_column(Integer)


class PlanStepRow(Base):
    __tablename__ = "plan_step"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "rev", "hypothesis_id"],
            [
                f"{SCHEMA}.plan_hypothesis.run_id",
                f"{SCHEMA}.plan_hypothesis.rev",
                f"{SCHEMA}.plan_hypothesis.id",
            ],
            ondelete="CASCADE",
        ),
        Index("ix_plan_step_run_rev", "run_id", "rev"),
    )

    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey(f"{SCHEMA}.analysis_run.id", ondelete="CASCADE"), primary_key=True
    )
    rev: Mapped[int] = mapped_column(Integer, primary_key=True)
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    hypothesis_id: Mapped[str] = mapped_column(String(40))
    position: Mapped[int] = mapped_column(Integer)
    description: Mapped[str] = mapped_column(Text)
    tool_hint: Mapped[str | None] = mapped_column(String(64))
    intent: Mapped[str | None] = mapped_column(String(64))
    depends_on: Mapped[list[Any]] = mapped_column(JSONB, default=list, server_default="[]")
    status: Mapped[StepStatus] = mapped_column(
        _enum(StepStatus, "plan_step_status"),
        default=StepStatus.PENDING,
        server_default="pending",
    )
    expected_evidence: Mapped[str | None] = mapped_column(Text)
    assigned_to: Mapped[str | None] = mapped_column(String(64))
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    result_summary_id: Mapped[str | None] = mapped_column(String(64))
    artifact_ids: Mapped[list[Any]] = mapped_column(JSONB, default=list, server_default="[]")
    caveat: Mapped[str | None] = mapped_column(Text)
    superseded_by_rev: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
