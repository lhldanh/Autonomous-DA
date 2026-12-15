"""plan tree: plan_revision, plan_hypothesis, plan_step

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"
HYPOTHESIS_STATUSES = ["open", "supported", "refuted", "inconclusive"]
STEP_STATUSES = ["pending", "running", "done", "failed", "skipped", "rejected"]


def _enum(values: list[str], name: str) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=24)


def _run_fk() -> sa.ForeignKey:
    return sa.ForeignKey(f"{S}.analysis_run.id", ondelete="CASCADE")


def upgrade() -> None:
    op.create_table(
        "plan_revision",
        sa.Column("run_id", sa.String(64), _run_fk(), primary_key=True),
        sa.Column("rev", sa.Integer, primary_key=True),
        sa.Column("reason", sa.Text),
        sa.Column("prompt_version", sa.String(32)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema=S,
    )
    op.create_table(
        "plan_hypothesis",
        sa.Column("run_id", sa.String(64), _run_fk(), primary_key=True),
        sa.Column("rev", sa.Integer, primary_key=True),
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("statement", sa.Text, nullable=False),
        sa.Column(
            "status",
            _enum(HYPOTHESIS_STATUSES, "hypothesis_status"),
            nullable=False,
            server_default="open",
        ),
        sa.Column("confidence", sa.Float),
        sa.Column("parent_id", sa.String(40)),
        sa.Column("superseded_by_rev", sa.Integer),
        sa.ForeignKeyConstraint(
            ["run_id", "rev"],
            [f"{S}.plan_revision.run_id", f"{S}.plan_revision.rev"],
            ondelete="CASCADE",
        ),
        schema=S,
    )
    op.create_table(
        "plan_step",
        sa.Column("run_id", sa.String(64), _run_fk(), primary_key=True),
        sa.Column("rev", sa.Integer, primary_key=True),
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("hypothesis_id", sa.String(40), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("tool_hint", sa.String(64)),
        sa.Column("intent", sa.String(64)),
        sa.Column("depends_on", postgresql.JSONB, nullable=False, server_default="[]"),
        sa.Column(
            "status",
            _enum(STEP_STATUSES, "plan_step_status"),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("expected_evidence", sa.Text),
        sa.Column("assigned_to", sa.String(64)),
        sa.Column("attempts", sa.Integer, nullable=False, server_default="0"),
        sa.Column("result_summary_id", sa.String(64)),
        sa.Column("artifact_ids", postgresql.JSONB, nullable=False, server_default="[]"),
        sa.Column("caveat", sa.Text),
        sa.Column("superseded_by_rev", sa.Integer),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["run_id", "rev", "hypothesis_id"],
            [f"{S}.plan_hypothesis.run_id", f"{S}.plan_hypothesis.rev", f"{S}.plan_hypothesis.id"],
            ondelete="CASCADE",
        ),
        schema=S,
    )
    op.create_index("ix_plan_step_run_rev", "plan_step", ["run_id", "rev"], schema=S)
    # New tables are not covered by 0001's grants; role may not exist on a blank CI database.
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
    op.drop_index("ix_plan_step_run_rev", table_name="plan_step", schema=S)
    op.drop_table("plan_step", schema=S)
    op.drop_table("plan_hypothesis", schema=S)
    op.drop_table("plan_revision", schema=S)
