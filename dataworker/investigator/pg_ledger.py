"""Postgres findings ledger: findings survive a restart, so a resumed run still has them.

Same interface as `InMemoryFindingsLedger`, plus step-scoped writes: `add_for_step` stores a
step's findings in one transaction and `step_findings` reads them back, which is how a resumed
fan-out knows a step already finished its work and must not be run again. Rows are append-only and
run-scoped; the finding is a JSON document, so new optional `Finding` fields need no migration.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db.models import RunFinding
from dataworker.investigator.ledger import Finding


@runtime_checkable
class StepScopedLedger(Protocol):
    """A ledger that remembers which plan step produced each finding."""

    def add_for_step(self, findings: Sequence[Finding], step_id: str) -> int:
        """Store the findings of one step atomically; returns how many were new."""
        ...

    def step_findings(self, run_id: str, step_id: str) -> list[Finding]: ...


def _load(doc: dict[str, Any]) -> Finding:
    return Finding.model_validate(doc)


class PostgresFindingsLedger:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def add(self, finding: Finding) -> bool:
        return self._insert([finding], None) == 1

    def add_for_step(self, findings: Sequence[Finding], step_id: str) -> int:
        return self._insert(findings, step_id)

    def _insert(self, findings: Sequence[Finding], step_id: str | None) -> int:
        added = 0
        with self._sf.begin() as s:
            for f in findings:
                res = s.execute(
                    insert(RunFinding)
                    .values(
                        run_id=f.run_id,
                        id=f.id,
                        step_id=step_id,
                        finding=f.model_dump(mode="json"),
                    )
                    .on_conflict_do_nothing(index_elements=["run_id", "id"])
                    .returning(RunFinding.id)
                )
                added += 1 if res.first() is not None else 0
        return added

    def get(self, run_id: str, finding_id: str) -> Finding | None:
        with self._sf() as s:
            doc = s.scalar(
                select(RunFinding.finding).where(
                    RunFinding.run_id == run_id, RunFinding.id == finding_id
                )
            )
        return _load(doc) if doc is not None else None

    def list(self, run_id: str) -> list[Finding]:
        with self._sf() as s:
            docs = s.scalars(
                select(RunFinding.finding)
                .where(RunFinding.run_id == run_id)
                .order_by(RunFinding.seq)
            ).all()
        return [_load(d) for d in docs]

    def step_findings(self, run_id: str, step_id: str) -> list[Finding]:
        with self._sf() as s:
            docs = s.scalars(
                select(RunFinding.finding)
                .where(RunFinding.run_id == run_id, RunFinding.step_id == step_id)
                .order_by(RunFinding.seq)
            ).all()
        return [_load(d) for d in docs]


__all__ = ["PostgresFindingsLedger", "StepScopedLedger"]
