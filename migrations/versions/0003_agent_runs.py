"""agent_run table and run_event.agent_run_id

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"
ROLES = ["orchestrator", "investigator", "verifier", "planner", "critic"]
STATUSES = ["pending", "running", "succeeded", "failed", "cancelled", "budget_exhausted"]


def _enum(values: list[str], name: str) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=24)


def upgrade() -> None:
    op.create_table(
        "agent_run",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column(
            "run_id",
            sa.String(64),
            sa.ForeignKey(f"{S}.analysis_run.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "parent_agent_run_id",
            sa.String(64),
            sa.ForeignKey(f"{S}.agent_run.id", ondelete="CASCADE"),
        ),
        sa.Column("role", _enum(ROLES, "agent_role"), nullable=False),
        sa.Column(
            "status", _enum(STATUSES, "agent_status"), nullable=False, server_default="pending"
        ),
        sa.Column("brief", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("max_tokens", sa.Integer),
        sa.Column("max_steps", sa.Integer),
        sa.Column("max_sql_calls", sa.Integer),
        sa.Column("tokens_used", sa.Integer, nullable=False, server_default="0"),
        sa.Column("steps_used", sa.Integer, nullable=False, server_default="0"),
        sa.Column("sql_calls_used", sa.Integer, nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("result_summary", sa.Text),
        sa.Column("findings_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text),
        schema=S,
    )
    op.create_index("ix_agent_run_run", "agent_run", ["run_id"], schema=S)
    op.create_index("ix_agent_run_parent", "agent_run", ["parent_agent_run_id"], schema=S)
    # Additive and nullable: existing rows, keys and the (run_id, seq) ordering are untouched.
    op.add_column(
        "run_event",
        sa.Column(
            "agent_run_id",
            sa.String(64),
            sa.ForeignKey(f"{S}.agent_run.id", ondelete="SET NULL"),
        ),
        schema=S,
    )
    op.create_index(
        "ix_run_event_run_agent_seq", "run_event", ["run_id", "agent_run_id", "seq"], schema=S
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
    op.drop_index("ix_run_event_run_agent_seq", table_name="run_event", schema=S)
    op.drop_column("run_event", "agent_run_id", schema=S)
    op.drop_table("agent_run", schema=S)
