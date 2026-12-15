"""analysis_run and run_event tables

Revision ID: 0001
Revises:
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"
STATUSES = ["pending", "running", "cancelling", "cancelled", "succeeded", "failed", "partial"]
EVENT_TYPES = [
    "node_start",
    "node_end",
    "llm_call",
    "tool_call",
    "tool_result",
    "checkpoint",
    "cancel_requested",
    "cancelled",
    "error",
]


def _enum(values: list[str], name: str) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=24)


def upgrade() -> None:
    op.execute(f"CREATE SCHEMA IF NOT EXISTS {S}")
    op.create_table(
        "analysis_run",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("objective", sa.Text, nullable=False),
        sa.Column(
            "status", _enum(STATUSES, "run_status"), nullable=False, server_default="pending"
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("config", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("error", sa.Text),
        sa.Column("last_seq", sa.Integer, nullable=False, server_default="0"),
        schema=S,
    )
    op.create_table(
        "run_event",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column(
            "run_id",
            sa.String(64),
            sa.ForeignKey(f"{S}.analysis_run.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("node", sa.String(128)),
        sa.Column("event_type", _enum(EVENT_TYPES, "event_type"), nullable=False),
        sa.Column("payload", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("payload_truncated", sa.Boolean, nullable=False, server_default="false"),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("duration_ms", sa.Integer),
        sa.Column("idempotency_key", sa.String(200)),
        sa.UniqueConstraint("run_id", "seq", name="uq_run_event_run_seq"),
        sa.UniqueConstraint("run_id", "idempotency_key", name="uq_run_event_run_idem"),
        schema=S,
    )
    op.create_index("ix_run_event_run_seq", "run_event", ["run_id", "seq"], schema=S)
    # Local roles (infra/sql/00_roles.sql) may not exist, e.g. on a blank CI database.
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_rw') THEN
                GRANT USAGE ON SCHEMA {S} TO app_rw;
                GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {S} TO app_rw;
                GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {S} TO app_rw;
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_index("ix_run_event_run_seq", table_name="run_event", schema=S)
    op.drop_table("run_event", schema=S)
    op.drop_table("analysis_run", schema=S)
