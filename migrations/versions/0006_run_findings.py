"""run_finding table: the durable, append-only findings ledger

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-17

One row per finding, keyed (run_id, id). The finding is a JSONB document so new optional fields
need no migration; `step_id` ties it to the plan step that produced it (resume skips such steps).
Rows are never updated (a trigger refuses it); they go only when the run is deleted.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"


def upgrade() -> None:
    op.create_table(
        "run_finding",
        sa.Column(
            "run_id",
            sa.String(64),
            sa.ForeignKey(f"{S}.analysis_run.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("seq", sa.BigInteger, sa.Identity(), nullable=False, unique=True),
        sa.Column("step_id", sa.String(64)),
        sa.Column("finding", postgresql.JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        schema=S,
    )
    op.create_index("ix_run_finding_run_step", "run_finding", ["run_id", "step_id"], schema=S)
    op.execute(
        f"""
        CREATE FUNCTION {S}.run_finding_append_only() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'run_finding is append-only';
        END;
        $$ LANGUAGE plpgsql
        """
    )
    op.execute(
        f"CREATE TRIGGER run_finding_no_update BEFORE UPDATE ON {S}.run_finding"
        f" FOR EACH ROW EXECUTE FUNCTION {S}.run_finding_append_only()"
    )


def downgrade() -> None:
    op.drop_table("run_finding", schema=S)
    op.execute(f"DROP FUNCTION IF EXISTS {S}.run_finding_append_only()")
