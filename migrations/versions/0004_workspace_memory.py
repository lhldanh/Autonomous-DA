"""workspace_memory table

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"
KINDS = [
    "metric_definition",
    "schema_fact",
    "data_quirk",
    "user_preference",
    "query_pattern",
    "caveat",
]
STATUSES = ["candidate", "approved", "rejected", "stale", "superseded"]


def _enum(values: list[str], name: str) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=24)


def upgrade() -> None:
    op.create_table(
        "workspace_memory",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("kind", _enum(KINDS, "memory_kind"), nullable=False),
        sa.Column("key", sa.String(120), nullable=False),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column(
            "status", _enum(STATUSES, "memory_status"), nullable=False, server_default="candidate"
        ),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("structured", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("source_run_id", sa.String(64)),
        sa.Column("source_agent_run_id", sa.String(64)),
        sa.Column("source_finding_id", sa.String(128)),
        sa.Column("source_step_id", sa.String(64)),
        sa.Column("evidence", postgresql.JSONB, nullable=False, server_default="[]"),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("dataset_hash", sa.String(128)),
        sa.Column("conflicts_with", sa.String(64)),
        sa.Column("superseded_by", sa.String(64)),
        sa.Column("status_reason", sa.String(32)),
        sa.Column("hit_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("last_used_at", sa.DateTime(timezone=True)),
        sa.Column("expires_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint(
            "workspace_id", "kind", "key", "version", name="uq_workspace_memory_ver"
        ),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_workspace_memory_conf"),
        sa.CheckConstraint("version >= 1", name="ck_workspace_memory_version"),
        sa.CheckConstraint("char_length(content) <= 1000", name="ck_workspace_memory_content_len"),
        schema=S,
    )
    op.create_index(
        "uq_workspace_memory_candidate_key",
        "workspace_memory",
        ["workspace_id", "kind", "key"],
        unique=True,
        schema=S,
        postgresql_where=sa.text("status = 'candidate'"),
    )
    op.create_index(
        "uq_workspace_memory_live_key",
        "workspace_memory",
        ["workspace_id", "kind", "key"],
        unique=True,
        schema=S,
        postgresql_where=sa.text("status IN ('approved', 'stale')"),
    )
    op.create_index(
        "ix_workspace_memory_ws_status",
        "workspace_memory",
        ["workspace_id", "status", "kind"],
        schema=S,
    )
    op.create_index(
        "ix_workspace_memory_ws_sha",
        "workspace_memory",
        ["workspace_id", "content_sha256"],
        schema=S,
    )
    op.create_index(
        "ix_workspace_memory_ws_run",
        "workspace_memory",
        ["workspace_id", "source_run_id"],
        schema=S,
    )
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_rw') THEN
                GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {S} TO app_rw;
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_table("workspace_memory", schema=S)
