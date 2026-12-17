"""PostgresFindingsLedger against a real database (throwaway, migrated to head)."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from dataworker.db import AnalysisRun
from dataworker.investigator.ledger import Finding
from dataworker.investigator.pg_ledger import PostgresFindingsLedger
from tests.runs.conftest import alembic_cfg, pg_url, session_factory  # noqa: F401

pytestmark = pytest.mark.integration


def _run(sf) -> str:
    rid = f"run_{uuid.uuid4().hex[:12]}"
    with sf.begin() as s:
        s.add(AnalysisRun(id=rid, objective="ledger test"))
    return rid


def _finding(run_id: str, n: int) -> Finding:
    return Finding(
        id=f"f-{n}",
        run_id=run_id,
        claim=f"claim {n}",
        evidence_artifact_ids=[f"art-{n}"],
        caveat="small sample",
        confidence="high",
        agent="investigator",
        phase="execute",
    )


def test_findings_survive_a_new_ledger_object(session_factory) -> None:  # noqa: F811
    run = _run(session_factory)
    first = PostgresFindingsLedger(session_factory)
    written = [_finding(run, n) for n in range(3)]
    assert all(first.add(f) for f in written)
    assert first.add(written[0]) is False  # idempotent by id

    restarted = PostgresFindingsLedger(session_factory)  # a new process would build this
    assert restarted.list(run) == written  # insertion order, every field round-trips
    assert restarted.get(run, "f-1") == written[1]
    assert restarted.get(run, "nope") is None


def test_run_scoped_and_step_scoped(session_factory) -> None:  # noqa: F811
    a, b = _run(session_factory), _run(session_factory)
    ledger = PostgresFindingsLedger(session_factory)
    assert ledger.add_for_step([_finding(a, 1), _finding(a, 2)], "s1") == 2
    assert ledger.add_for_step([_finding(a, 2), _finding(a, 3)], "s2") == 1  # f-2 already there
    ledger.add(_finding(b, 1))

    fresh = PostgresFindingsLedger(session_factory)
    assert [f.id for f in fresh.step_findings(a, "s1")] == ["f-1", "f-2"]
    assert [f.id for f in fresh.step_findings(a, "s2")] == ["f-3"]
    assert fresh.step_findings(a, "s9") == []
    assert [f.id for f in fresh.list(b)] == ["f-1"]  # the same finding id in another run


def test_append_only_and_cascades_with_the_run(session_factory) -> None:  # noqa: F811
    run = _run(session_factory)
    ledger = PostgresFindingsLedger(session_factory)
    ledger.add(_finding(run, 1))
    with pytest.raises(DBAPIError), session_factory.begin() as s:
        s.execute(text("UPDATE app.run_finding SET step_id = 'x' WHERE run_id = :r"), {"r": run})
    with session_factory.begin() as s:
        s.execute(text("DELETE FROM app.analysis_run WHERE id = :r"), {"r": run})
    assert ledger.list(run) == []


def test_finding_needs_a_run(session_factory) -> None:  # noqa: F811
    with pytest.raises(IntegrityError):
        PostgresFindingsLedger(session_factory).add(_finding("no_such_run", 1))
