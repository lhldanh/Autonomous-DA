"""plan_step.status accepts 'cancelled'

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-18

The orchestrator can drop a plan step that is still queued (`cancel_investigation`): the step
becomes `cancelled`, a terminal status that is never run. `status` is VARCHAR + CHECK (not a
native enum), so adding a value is a replaced CHECK constraint.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

S = "app"
OLD = ("pending", "running", "done", "failed", "skipped", "rejected")
NEW = (*OLD, "cancelled")


def _values(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def upgrade() -> None:
    op.execute(f"ALTER TABLE {S}.plan_step DROP CONSTRAINT plan_step_status")
    op.execute(
        f"ALTER TABLE {S}.plan_step ADD CONSTRAINT plan_step_status "
        f"CHECK (status IN ({_values(NEW)}))"
    )


def downgrade() -> None:
    # A cancelled step goes back to the state it was cancelled from: it never ran.
    op.execute(f"UPDATE {S}.plan_step SET status = 'pending' WHERE status = 'cancelled'")
    op.execute(f"ALTER TABLE {S}.plan_step DROP CONSTRAINT plan_step_status")
    op.execute(
        f"ALTER TABLE {S}.plan_step ADD CONSTRAINT plan_step_status "
        f"CHECK (status IN ({_values(OLD)}))"
    )
