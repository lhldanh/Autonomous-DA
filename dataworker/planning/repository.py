"""Plan persistence: a protocol and two implementations with identical semantics.

Revisions: every plan (first or replan) is a full snapshot saved as revision N+1. Saving marks the
older revision's rows superseded; nothing is ever deleted, so a run's planning history can be
replayed. Reads and updates act on the CURRENT (highest) revision only; old revisions are frozen.
State changes are computed by the pure functions in `models`, so both implementations agree.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db.models import AnalysisRun
from dataworker.planning.models import (
    Hypothesis,
    HypothesisStatus,
    PlanStep,
    PlanTree,
    StepStatus,
    UnknownStep,
    mark_hypothesis,
    mark_step,
)
from dataworker.planning.orm import PlanHypothesisRow, PlanRevisionRow, PlanStepRow


class PlanRevisionConflict(Exception):
    """`save_revision` was given a tree whose `rev` is not the next revision of the run."""


@dataclass(frozen=True)
class RevisionInfo:
    rev: int
    reason: str | None
    prompt_version: str | None
    superseded: bool  # a newer revision exists


class PlanRepository(Protocol):
    def save_revision(
        self,
        run_id: str,
        tree: PlanTree,
        *,
        reason: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        """Store `tree` as the next revision (`tree.rev == latest + 1`, first is 1) and mark the
        previous revision superseded. Raises PlanRevisionConflict otherwise."""
        ...

    def get_current(self, run_id: str) -> PlanTree | None: ...

    def get_revision(self, run_id: str, rev: int) -> PlanTree | None: ...

    def list_revisions(self, run_id: str) -> list[RevisionInfo]: ...

    def update_step(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        *,
        result_summary_id: str | None = None,
        artifact_ids: Sequence[str] | None = None,
        caveat: str | None = None,
        assigned_to: str | None = None,
    ) -> PlanStep:
        """Apply `mark_step` to the current revision. Raises UnknownStep / IllegalTransition."""
        ...

    def update_hypothesis(
        self,
        run_id: str,
        hypothesis_id: str,
        status: HypothesisStatus,
        *,
        confidence: float | None = None,
    ) -> Hypothesis: ...


def _check_next_rev(latest: int, tree: PlanTree) -> None:
    if tree.rev != latest + 1:
        raise PlanRevisionConflict(f"tree.rev is {tree.rev}, expected {latest + 1}")


class InMemoryPlanRepository:
    def __init__(self) -> None:
        self._runs: dict[str, list[tuple[PlanTree, str | None, str | None]]] = {}
        self._lock = threading.Lock()

    def save_revision(
        self,
        run_id: str,
        tree: PlanTree,
        *,
        reason: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        with self._lock:
            revs = self._runs.setdefault(run_id, [])
            _check_next_rev(len(revs), tree)
            revs.append((tree, reason, prompt_version))

    def get_current(self, run_id: str) -> PlanTree | None:
        with self._lock:
            revs = self._runs.get(run_id)
            return revs[-1][0] if revs else None

    def get_revision(self, run_id: str, rev: int) -> PlanTree | None:
        with self._lock:
            revs = self._runs.get(run_id, [])
            return revs[rev - 1][0] if 1 <= rev <= len(revs) else None

    def list_revisions(self, run_id: str) -> list[RevisionInfo]:
        with self._lock:
            revs = self._runs.get(run_id, [])
            return [
                RevisionInfo(i + 1, reason, pv, superseded=i + 1 < len(revs))
                for i, (_, reason, pv) in enumerate(revs)
            ]

    def _replace_current(self, run_id: str, tree: PlanTree) -> None:
        revs = self._runs[run_id]
        revs[-1] = (tree, revs[-1][1], revs[-1][2])

    def update_step(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        *,
        result_summary_id: str | None = None,
        artifact_ids: Sequence[str] | None = None,
        caveat: str | None = None,
        assigned_to: str | None = None,
    ) -> PlanStep:
        with self._lock:
            tree = self._current(run_id, step_id)
            new = mark_step(
                tree,
                step_id,
                status,
                result_summary_id=result_summary_id,
                artifact_ids=artifact_ids,
                caveat=caveat,
                assigned_to=assigned_to,
            )
            self._replace_current(run_id, new)
            return new.step(step_id)

    def update_hypothesis(
        self,
        run_id: str,
        hypothesis_id: str,
        status: HypothesisStatus,
        *,
        confidence: float | None = None,
    ) -> Hypothesis:
        with self._lock:
            tree = self._current(run_id, hypothesis_id)
            new = mark_hypothesis(tree, hypothesis_id, status, confidence=confidence)
            self._replace_current(run_id, new)
            return new.hypothesis(hypothesis_id)

    def _current(self, run_id: str, what: str) -> PlanTree:
        revs = self._runs.get(run_id)
        if not revs:
            raise UnknownStep(f"no plan for run {run_id!r} (looking for {what!r})")
        return revs[-1][0]


class PostgresPlanRepository:
    """Writes lock the run row (as the event sink does), so plan writes for a run are serial."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    # -- reads ---------------------------------------------------------------------------
    def get_current(self, run_id: str) -> PlanTree | None:
        with self._sf() as s:
            rev = _latest_rev(s, run_id)
            return _load(s, run_id, rev) if rev else None

    def get_revision(self, run_id: str, rev: int) -> PlanTree | None:
        with self._sf() as s:
            return _load(s, run_id, rev)

    def list_revisions(self, run_id: str) -> list[RevisionInfo]:
        with self._sf() as s:
            rows = (
                s.execute(
                    select(PlanRevisionRow)
                    .where(PlanRevisionRow.run_id == run_id)
                    .order_by(PlanRevisionRow.rev)
                )
                .scalars()
                .all()
            )
            latest = rows[-1].rev if rows else 0
            return [RevisionInfo(r.rev, r.reason, r.prompt_version, r.rev < latest) for r in rows]

    # -- writes --------------------------------------------------------------------------
    def save_revision(
        self,
        run_id: str,
        tree: PlanTree,
        *,
        reason: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        try:
            with self._sf.begin() as s:
                _lock_run(s, run_id)
                latest = _latest_rev(s, run_id)
                _check_next_rev(latest, tree)
                s.add(
                    PlanRevisionRow(
                        run_id=run_id, rev=tree.rev, reason=reason, prompt_version=prompt_version
                    )
                )
                s.flush()  # FK order: revision, then hypotheses, then steps
                if latest:
                    for row in (PlanHypothesisRow, PlanStepRow):
                        s.execute(
                            update(row)
                            .where(row.run_id == run_id, row.superseded_by_rev.is_(None))
                            .values(superseded_by_rev=tree.rev)
                        )
                s.add_all(
                    PlanHypothesisRow(
                        run_id=run_id,
                        rev=tree.rev,
                        id=h.id,
                        position=i,
                        statement=h.statement,
                        status=h.status,
                        confidence=h.confidence,
                        parent_id=h.parent,
                    )
                    for i, h in enumerate(tree.hypotheses)
                )
                s.flush()
                s.add_all(
                    PlanStepRow(
                        run_id=run_id,
                        rev=tree.rev,
                        id=st.id,
                        hypothesis_id=st.hypothesis_id,
                        position=i,
                        description=st.description,
                        tool_hint=st.tool_hint,
                        intent=st.intent,
                        depends_on=list(st.depends_on),
                        status=st.status,
                        expected_evidence=st.expected_evidence,
                        assigned_to=st.assigned_to,
                        attempts=st.attempts,
                        result_summary_id=st.result_summary_id,
                        artifact_ids=list(st.artifact_ids),
                        caveat=st.caveat,
                    )
                    for i, st in enumerate(tree.steps)
                )
        except IntegrityError as exc:  # a concurrent writer took this revision number
            raise PlanRevisionConflict(str(exc.orig)) from exc

    def update_step(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        *,
        result_summary_id: str | None = None,
        artifact_ids: Sequence[str] | None = None,
        caveat: str | None = None,
        assigned_to: str | None = None,
    ) -> PlanStep:
        with self._sf.begin() as s:
            _lock_run(s, run_id)
            rev = _latest_rev(s, run_id)
            tree = _load(s, run_id, rev) if rev else None
            if tree is None:
                raise UnknownStep(f"no plan for run {run_id!r} (looking for {step_id!r})")
            new = mark_step(
                tree,
                step_id,
                status,
                result_summary_id=result_summary_id,
                artifact_ids=artifact_ids,
                caveat=caveat,
                assigned_to=assigned_to,
            )
            st = new.step(step_id)
            s.execute(
                update(PlanStepRow)
                .where(
                    PlanStepRow.run_id == run_id, PlanStepRow.rev == rev, PlanStepRow.id == step_id
                )
                .values(
                    status=st.status,
                    attempts=st.attempts,
                    assigned_to=st.assigned_to,
                    result_summary_id=st.result_summary_id,
                    artifact_ids=list(st.artifact_ids),
                    caveat=st.caveat,
                )
            )
            return st

    def update_hypothesis(
        self,
        run_id: str,
        hypothesis_id: str,
        status: HypothesisStatus,
        *,
        confidence: float | None = None,
    ) -> Hypothesis:
        with self._sf.begin() as s:
            _lock_run(s, run_id)
            rev = _latest_rev(s, run_id)
            tree = _load(s, run_id, rev) if rev else None
            if tree is None:
                raise UnknownStep(f"no plan for run {run_id!r} (looking for {hypothesis_id!r})")
            new = mark_hypothesis(tree, hypothesis_id, status, confidence=confidence)
            h = new.hypothesis(hypothesis_id)
            s.execute(
                update(PlanHypothesisRow)
                .where(
                    PlanHypothesisRow.run_id == run_id,
                    PlanHypothesisRow.rev == rev,
                    PlanHypothesisRow.id == hypothesis_id,
                )
                .values(status=h.status, confidence=h.confidence)
            )
            return h


def _lock_run(s: Session, run_id: str) -> None:
    locked = s.execute(
        select(AnalysisRun.id).where(AnalysisRun.id == run_id).with_for_update()
    ).scalar_one_or_none()
    if locked is None:
        raise LookupError(f"unknown run {run_id!r}")


def _latest_rev(s: Session, run_id: str) -> int:
    return s.execute(
        select(func.coalesce(func.max(PlanRevisionRow.rev), 0)).where(
            PlanRevisionRow.run_id == run_id
        )
    ).scalar_one()


def _load(s: Session, run_id: str, rev: int) -> PlanTree | None:
    hyps = (
        s.execute(
            select(PlanHypothesisRow)
            .where(PlanHypothesisRow.run_id == run_id, PlanHypothesisRow.rev == rev)
            .order_by(PlanHypothesisRow.position)
        )
        .scalars()
        .all()
    )
    if not hyps:
        return None
    steps = (
        s.execute(
            select(PlanStepRow)
            .where(PlanStepRow.run_id == run_id, PlanStepRow.rev == rev)
            .order_by(PlanStepRow.position)
        )
        .scalars()
        .all()
    )
    return PlanTree(
        rev=rev,
        hypotheses=[
            Hypothesis(
                id=h.id,
                statement=h.statement,
                status=HypothesisStatus(h.status),
                confidence=h.confidence,
                parent=h.parent_id,
            )
            for h in hyps
        ],
        steps=[
            PlanStep(
                id=r.id,
                hypothesis_id=r.hypothesis_id,
                description=r.description,
                tool_hint=r.tool_hint,
                intent=r.intent,
                depends_on=list(r.depends_on),
                status=StepStatus(r.status),
                expected_evidence=r.expected_evidence,
                assigned_to=r.assigned_to,
                attempts=r.attempts,
                result_summary_id=r.result_summary_id,
                artifact_ids=list(r.artifact_ids),
                caveat=r.caveat,
            )
            for r in steps
        ],
    )
