"""Postgres-only checks: the migration, constraints, and that replans never delete rows."""

from __future__ import annotations

import uuid

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db import AnalysisRun
from dataworker.planning import PlanStep, PostgresPlanRepository, StepStatus
from dataworker.planning.orm import PlanHypothesisRow, PlanStepRow
from tests.planning.helpers import small_tree

pytestmark = pytest.mark.integration

PLAN_TABLES = {"plan_revision", "plan_hypothesis", "plan_step"}


def _run(sf: sessionmaker[Session]) -> str:
    rid = f"run_{uuid.uuid4().hex[:12]}"
    with sf.begin() as s:
        s.add(AnalysisRun(id=rid, objective="o"))
    return rid


def test_migration_0002_up_and_down(pg_url: str, alembic_cfg: Config, session_factory):
    with session_factory() as s:
        insp = inspect(s.get_bind())
        assert set(insp.get_table_names(schema="app")) >= PLAN_TABLES
        assert {"ix_plan_step_run_rev"} <= {
            i["name"] for i in insp.get_indexes("plan_step", schema="app")
        }
    command.downgrade(alembic_cfg, "0001")
    with session_factory() as s:
        tables = set(inspect(s.get_bind()).get_table_names(schema="app"))
        assert not PLAN_TABLES & tables
        assert {"analysis_run", "run_event"} <= tables  # 0001 untouched
    command.upgrade(alembic_cfg, "head")
    with session_factory() as s:
        assert set(inspect(s.get_bind()).get_table_names(schema="app")) >= PLAN_TABLES


def test_migration_0007_allows_cancelled_steps_and_downgrade_reverts_them(
    alembic_cfg: Config, session_factory
):
    repo = PostgresPlanRepository(session_factory)
    rid = _run(session_factory)
    tree = small_tree()
    repo.save_revision(rid, tree)
    repo.update_step(rid, tree.steps[0].id, StepStatus.CANCELLED)
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(text("UPDATE app.plan_step SET status = 'bogus' WHERE run_id = :r"), {"r": rid})

    command.downgrade(alembic_cfg, "0006")  # a cancelled step never ran: it goes back to pending
    with session_factory() as s:
        statuses = set(
            s.execute(
                text("SELECT status FROM app.plan_step WHERE run_id = :r"), {"r": rid}
            ).scalars()
        )
    assert "cancelled" not in statuses and "pending" in statuses
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(
            text("UPDATE app.plan_step SET status = 'cancelled' WHERE run_id = :r"), {"r": rid}
        )
    command.upgrade(alembic_cfg, "head")
    repo.update_step(rid, tree.steps[0].id, StepStatus.CANCELLED)


def test_rows_are_superseded_not_deleted(session_factory):
    repo = PostgresPlanRepository(session_factory)
    rid = _run(session_factory)
    repo.save_revision(rid, small_tree())
    repo.save_revision(rid, small_tree(rev=2, prefix="r2."), reason="why")
    with session_factory() as s:
        steps = s.execute(select(PlanStepRow).where(PlanStepRow.run_id == rid)).scalars().all()
        hyps = (
            s.execute(select(PlanHypothesisRow).where(PlanHypothesisRow.run_id == rid))
            .scalars()
            .all()
        )
    assert len(steps) == 6 and len(hyps) == 4
    assert {(r.rev, r.superseded_by_rev) for r in steps} == {(1, 2), (2, None)}
    assert {(r.rev, r.superseded_by_rev) for r in hyps} == {(1, 2), (2, None)}


def test_status_check_constraints_and_foreign_keys(session_factory):
    repo = PostgresPlanRepository(session_factory)
    rid = _run(session_factory)
    repo.save_revision(rid, small_tree())
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.execute(text("UPDATE app.plan_step SET status = 'bogus' WHERE run_id = :r"), {"r": rid})
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.add(
            PlanStepRow(
                run_id=rid,
                rev=1,
                id="orphan",
                hypothesis_id="no-such-hypothesis",
                position=9,
                description="d",
            )
        )
    with pytest.raises(IntegrityError), session_factory.begin() as s:
        s.add(PlanHypothesisRow(run_id="no-such-run", rev=1, id="h", position=0, statement="s"))


def test_deleting_a_run_cascades_to_the_plan(session_factory):
    repo = PostgresPlanRepository(session_factory)
    rid = _run(session_factory)
    repo.save_revision(rid, small_tree())
    with session_factory.begin() as s:
        s.execute(text("DELETE FROM app.analysis_run WHERE id = :r"), {"r": rid})
    with session_factory() as s:
        n = s.execute(
            select(func.count()).select_from(PlanStepRow).where(PlanStepRow.run_id == rid)
        ).scalar_one()
    assert n == 0


def test_save_for_unknown_run_is_lookup_error(session_factory):
    repo = PostgresPlanRepository(session_factory)
    with pytest.raises(LookupError):
        repo.save_revision("no-such-run", small_tree())


def test_roundtrip_of_all_step_fields(session_factory):
    repo = PostgresPlanRepository(session_factory)
    rid = _run(session_factory)
    tree = small_tree().model_copy(
        update={
            "steps": [
                PlanStep(
                    id="s1",
                    hypothesis_id="h1",
                    description="d",
                    tool_hint="run_sql",
                    intent="aggregate",
                    status=StepStatus.PENDING,
                    expected_evidence="e",
                    attempts=0,
                    artifact_ids=["a"],
                    caveat="c",
                ),
                *small_tree().steps[1:],
            ]
        }
    )
    repo.save_revision(rid, tree)
    assert repo.get_current(rid) == tree
