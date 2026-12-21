"""Memory persistence: a protocol and two implementations with identical semantics.

Every method takes the workspace id and only ever sees that workspace's rows: an id from another
workspace behaves exactly like an unknown id (`MemoryNotFound`). Rows are never overwritten. A
change is `replace` (old row -> `superseded`, new row inserted), so history stays queryable. The
store itself has no policy; it is internal to the `MemoryManager`, the only writer. Everything
else gets the read-only `MemoryReader` view.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from dataworker.memory.models import (
    FEEDBACK_KEY,
    LIVE_STATUSES,
    OCCURRENCES_KEY,
    EvidenceRef,
    Memory,
    MemoryConflict,
    MemoryKind,
    MemoryNotFound,
    MemoryStatus,
    check_transition,
)
from dataworker.memory.orm import WorkspaceMemoryRow

DEFAULT_LIMIT = 500


@runtime_checkable
class MemoryReader(Protocol):
    def get(self, workspace_id: str, memory_id: str) -> Memory | None: ...

    def list(
        self,
        workspace_id: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        statuses: Collection[MemoryStatus] | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> list[Memory]:
        """Newest first (`created_at`, then id), at most `limit` rows."""
        ...

    def history(self, workspace_id: str, kind: MemoryKind, key: str) -> list[Memory]:
        """Every version of one key, oldest first, whatever its status."""
        ...

    def count_from_run(self, workspace_id: str, run_id: str) -> int:
        """Rows (any status, any version) whose source is `run_id`."""
        ...


@runtime_checkable
class MemoryStore(MemoryReader, Protocol):
    def insert(self, memory: Memory) -> Memory:
        """Raises MemoryConflict if the key already has a live row of that status class or the
        version is taken."""
        ...

    def replace(self, workspace_id: str, old_id: str, new: Memory, *, now: datetime) -> Memory:
        """Atomically mark `old_id` superseded (`superseded_by = new.id`) and insert `new`."""
        ...

    def update_status(
        self,
        workspace_id: str,
        memory_id: str,
        status: MemoryStatus,
        *,
        reason: str,
        now: datetime,
    ) -> Memory:
        """Raises MemoryNotFound / IllegalMemoryTransition."""
        ...

    def approve(self, workspace_id: str, memory_id: str, *, reason: str, now: datetime) -> Memory:
        """candidate|stale -> approved. An approved/stale row of the same key is superseded by
        it in the same transaction (this is how a conflicting candidate takes over)."""
        ...

    def record_hits(self, workspace_id: str, ids: Sequence[str], now: datetime) -> None: ...

    def bump_feedback(self, workspace_id: str, memory_id: str) -> Memory:
        """Add one to the memory's `structured["negative_feedback"]` counter (an approved or
        stale row; no status change, no new version). Raises MemoryNotFound."""
        ...

    def bump_occurrence(self, workspace_id: str, memory_id: str) -> Memory:
        """Add one to the memory's `structured["occurrences"]` counter (any live row; no status
        change, no new version). Raises MemoryNotFound."""
        ...

    def delete_lineage(self, workspace_id: str, kind: MemoryKind, key: str) -> int:
        """Hard-delete every version of a key (the user's right to erase). Returns the count."""
        ...


def _counter(structured: Mapping[str, Any], key: str) -> int:
    v = structured.get(key, 0)
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _feedback(structured: Mapping[str, Any]) -> int:
    return _counter(structured, FEEDBACK_KEY)


def _newest_first(rows: list[Memory]) -> list[Memory]:
    return sorted(rows, key=lambda m: (m.created_at, m.id), reverse=True)


class InMemoryMemoryStore:
    def __init__(self) -> None:
        self._rows: dict[str, Memory] = {}
        self._lock = threading.RLock()

    # -- reads ---------------------------------------------------------------------------
    def get(self, workspace_id: str, memory_id: str) -> Memory | None:
        with self._lock:
            m = self._rows.get(memory_id)
            return m if m is not None and m.workspace_id == workspace_id else None

    def list(
        self,
        workspace_id: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        statuses: Collection[MemoryStatus] | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> list[Memory]:
        with self._lock:
            rows = [
                m
                for m in self._rows.values()
                if m.workspace_id == workspace_id
                and (kinds is None or m.kind in kinds)
                and (statuses is None or m.status in statuses)
            ]
        return _newest_first(rows)[:limit]

    def history(self, workspace_id: str, kind: MemoryKind, key: str) -> list[Memory]:
        with self._lock:
            rows = [
                m
                for m in self._rows.values()
                if m.workspace_id == workspace_id and m.kind == kind and m.key == key
            ]
        return sorted(rows, key=lambda m: m.version)

    def count_from_run(self, workspace_id: str, run_id: str) -> int:
        with self._lock:
            return sum(
                1
                for m in self._rows.values()
                if m.workspace_id == workspace_id and m.source_run_id == run_id
            )

    # -- writes --------------------------------------------------------------------------
    def _check_insert(self, m: Memory) -> None:
        if m.id in self._rows:
            raise MemoryConflict(f"id {m.id!r} exists")
        for o in self._rows.values():
            if (o.workspace_id, o.kind, o.key) != (m.workspace_id, m.kind, m.key):
                continue
            if o.version == m.version:
                raise MemoryConflict(f"version {m.version} of {m.key!r} exists")
            if _class(o.status) is not None and _class(o.status) == _class(m.status):
                raise MemoryConflict(f"{m.key!r} already has a {o.status.value} row")

    def insert(self, memory: Memory) -> Memory:
        with self._lock:
            self._check_insert(memory)
            self._rows[memory.id] = memory
            return memory

    def _require(self, workspace_id: str, memory_id: str) -> Memory:
        m = self.get(workspace_id, memory_id)
        if m is None:
            raise MemoryNotFound(memory_id)
        return m

    def replace(self, workspace_id: str, old_id: str, new: Memory, *, now: datetime) -> Memory:
        with self._lock:
            old = self._require(workspace_id, old_id)
            if new.workspace_id != workspace_id:
                raise MemoryNotFound(old_id)
            check_transition(old.status, MemoryStatus.SUPERSEDED)
            self._rows[old_id] = old.model_copy(
                update={
                    "status": MemoryStatus.SUPERSEDED,
                    "superseded_by": new.id,
                    "status_reason": "superseded",
                    "updated_at": now,
                }
            )
            try:
                self._check_insert(new)
            except MemoryConflict:
                self._rows[old_id] = old
                raise
            self._rows[new.id] = new
            return new

    def update_status(
        self,
        workspace_id: str,
        memory_id: str,
        status: MemoryStatus,
        *,
        reason: str,
        now: datetime,
    ) -> Memory:
        with self._lock:
            m = self._require(workspace_id, memory_id)
            check_transition(m.status, status)
            new = m.model_copy(
                update={"status": status, "status_reason": reason, "updated_at": now}
            )
            if status in (MemoryStatus.APPROVED, MemoryStatus.STALE, MemoryStatus.CANDIDATE):
                self._rows.pop(memory_id)
                try:
                    self._check_insert(new)
                except MemoryConflict:
                    self._rows[memory_id] = m
                    raise
            self._rows[memory_id] = new
            return new

    def approve(self, workspace_id: str, memory_id: str, *, reason: str, now: datetime) -> Memory:
        with self._lock:
            m = self._require(workspace_id, memory_id)
            check_transition(m.status, MemoryStatus.APPROVED)
            for o in list(self._rows.values()):
                if (
                    o.id != m.id
                    and (o.workspace_id, o.kind, o.key) == (m.workspace_id, m.kind, m.key)
                    and o.status in (MemoryStatus.APPROVED, MemoryStatus.STALE)
                ):
                    self._rows[o.id] = o.model_copy(
                        update={
                            "status": MemoryStatus.SUPERSEDED,
                            "superseded_by": m.id,
                            "status_reason": "superseded",
                            "updated_at": now,
                        }
                    )
            new = m.model_copy(
                update={
                    "status": MemoryStatus.APPROVED,
                    "status_reason": reason,
                    "updated_at": now,
                    "conflicts_with": None,
                }
            )
            self._rows[m.id] = new
            return new

    def record_hits(self, workspace_id: str, ids: Sequence[str], now: datetime) -> None:
        with self._lock:
            for i in ids:
                m = self.get(workspace_id, i)
                if m is not None:
                    self._rows[i] = m.model_copy(
                        update={"hit_count": m.hit_count + 1, "last_used_at": now}
                    )

    def bump_feedback(self, workspace_id: str, memory_id: str) -> Memory:
        with self._lock:
            m = self._require(workspace_id, memory_id)
            new = m.model_copy(
                update={"structured": {**m.structured, FEEDBACK_KEY: _feedback(m.structured) + 1}}
            )
            self._rows[memory_id] = new
            return new

    def bump_occurrence(self, workspace_id: str, memory_id: str) -> Memory:
        with self._lock:
            m = self._require(workspace_id, memory_id)
            n = _counter(m.structured, OCCURRENCES_KEY) + 1
            new = m.model_copy(update={"structured": {**m.structured, OCCURRENCES_KEY: n}})
            self._rows[memory_id] = new
            return new

    def delete_lineage(self, workspace_id: str, kind: MemoryKind, key: str) -> int:
        with self._lock:
            ids = [
                m.id
                for m in self._rows.values()
                if m.workspace_id == workspace_id and m.kind == kind and m.key == key
            ]
            for i in ids:
                del self._rows[i]
            return len(ids)


def _class(status: MemoryStatus) -> str | None:
    """Which partial unique index a status falls under (None: unconstrained)."""
    if status is MemoryStatus.CANDIDATE:
        return "candidate"
    if status in (MemoryStatus.APPROVED, MemoryStatus.STALE):
        return "live"
    return None


def _to_model(r: WorkspaceMemoryRow) -> Memory:
    return Memory(
        id=r.id,
        workspace_id=r.workspace_id,
        kind=MemoryKind(r.kind),
        key=r.key,
        version=r.version,
        status=MemoryStatus(r.status),
        content=r.content,
        structured=dict(r.structured),
        content_sha256=r.content_sha256,
        source_run_id=r.source_run_id,
        source_agent_run_id=r.source_agent_run_id,
        source_finding_id=r.source_finding_id,
        source_step_id=r.source_step_id,
        evidence=tuple(EvidenceRef(**e) for e in r.evidence),
        confidence=r.confidence,
        dataset_hash=r.dataset_hash,
        conflicts_with=r.conflicts_with,
        superseded_by=r.superseded_by,
        status_reason=r.status_reason,
        hit_count=r.hit_count,
        created_at=r.created_at,
        updated_at=r.updated_at,
        last_used_at=r.last_used_at,
        expires_at=r.expires_at,
    )


def _to_row(m: Memory) -> WorkspaceMemoryRow:
    return WorkspaceMemoryRow(
        id=m.id,
        workspace_id=m.workspace_id,
        kind=m.kind,
        key=m.key,
        version=m.version,
        status=m.status,
        content=m.content,
        structured=dict(m.structured),
        content_sha256=m.content_sha256,
        source_run_id=m.source_run_id,
        source_agent_run_id=m.source_agent_run_id,
        source_finding_id=m.source_finding_id,
        source_step_id=m.source_step_id,
        evidence=[e.as_json() for e in m.evidence],
        confidence=m.confidence,
        dataset_hash=m.dataset_hash,
        conflicts_with=m.conflicts_with,
        superseded_by=m.superseded_by,
        status_reason=m.status_reason,
        hit_count=m.hit_count,
        created_at=m.created_at,
        updated_at=m.updated_at,
        last_used_at=m.last_used_at,
        expires_at=m.expires_at,
    )


class PostgresMemoryStore:
    """Uniqueness is enforced by the database (partial unique indexes), so concurrent writers
    from several processes cannot both win a key; the loser gets `MemoryConflict`."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def _row(self, s: Session, workspace_id: str, memory_id: str) -> WorkspaceMemoryRow:
        r = s.execute(
            select(WorkspaceMemoryRow)
            .where(
                WorkspaceMemoryRow.workspace_id == workspace_id, WorkspaceMemoryRow.id == memory_id
            )
            .with_for_update()
        ).scalar_one_or_none()
        if r is None:
            raise MemoryNotFound(memory_id)
        return r

    # -- reads ---------------------------------------------------------------------------
    def get(self, workspace_id: str, memory_id: str) -> Memory | None:
        with self._sf() as s:
            r = s.execute(
                select(WorkspaceMemoryRow).where(
                    WorkspaceMemoryRow.workspace_id == workspace_id,
                    WorkspaceMemoryRow.id == memory_id,
                )
            ).scalar_one_or_none()
            return _to_model(r) if r else None

    def list(
        self,
        workspace_id: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        statuses: Collection[MemoryStatus] | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> list[Memory]:
        stmt = select(WorkspaceMemoryRow).where(WorkspaceMemoryRow.workspace_id == workspace_id)
        if kinds is not None:
            stmt = stmt.where(WorkspaceMemoryRow.kind.in_(list(kinds)))
        if statuses is not None:
            stmt = stmt.where(WorkspaceMemoryRow.status.in_(list(statuses)))
        stmt = stmt.order_by(WorkspaceMemoryRow.created_at.desc(), WorkspaceMemoryRow.id.desc())
        with self._sf() as s:
            return [_to_model(r) for r in s.execute(stmt.limit(limit)).scalars()]

    def history(self, workspace_id: str, kind: MemoryKind, key: str) -> list[Memory]:
        with self._sf() as s:
            rows = s.execute(
                select(WorkspaceMemoryRow)
                .where(
                    WorkspaceMemoryRow.workspace_id == workspace_id,
                    WorkspaceMemoryRow.kind == kind,
                    WorkspaceMemoryRow.key == key,
                )
                .order_by(WorkspaceMemoryRow.version)
            ).scalars()
            return [_to_model(r) for r in rows]

    def count_from_run(self, workspace_id: str, run_id: str) -> int:
        with self._sf() as s:
            return s.execute(
                select(func.count())
                .select_from(WorkspaceMemoryRow)
                .where(
                    WorkspaceMemoryRow.workspace_id == workspace_id,
                    WorkspaceMemoryRow.source_run_id == run_id,
                )
            ).scalar_one()

    # -- writes --------------------------------------------------------------------------
    def insert(self, memory: Memory) -> Memory:
        try:
            with self._sf.begin() as s:
                s.add(_to_row(memory))
        except IntegrityError as exc:
            raise MemoryConflict(str(exc.orig)) from exc
        return memory

    def replace(self, workspace_id: str, old_id: str, new: Memory, *, now: datetime) -> Memory:
        if new.workspace_id != workspace_id:
            raise MemoryNotFound(old_id)
        try:
            with self._sf.begin() as s:
                old = self._row(s, workspace_id, old_id)
                check_transition(MemoryStatus(old.status), MemoryStatus.SUPERSEDED)
                old.status = MemoryStatus.SUPERSEDED
                old.superseded_by = new.id
                old.status_reason = "superseded"
                old.updated_at = now
                s.flush()  # frees the key's live slot before the new row takes it
                s.add(_to_row(new))
        except IntegrityError as exc:
            raise MemoryConflict(str(exc.orig)) from exc
        return new

    def update_status(
        self,
        workspace_id: str,
        memory_id: str,
        status: MemoryStatus,
        *,
        reason: str,
        now: datetime,
    ) -> Memory:
        try:
            with self._sf.begin() as s:
                r = self._row(s, workspace_id, memory_id)
                check_transition(MemoryStatus(r.status), status)
                r.status = status
                r.status_reason = reason
                r.updated_at = now
                s.flush()
                return _to_model(r)
        except IntegrityError as exc:
            raise MemoryConflict(str(exc.orig)) from exc

    def approve(self, workspace_id: str, memory_id: str, *, reason: str, now: datetime) -> Memory:
        try:
            with self._sf.begin() as s:
                r = self._row(s, workspace_id, memory_id)
                check_transition(MemoryStatus(r.status), MemoryStatus.APPROVED)
                s.execute(
                    update(WorkspaceMemoryRow)
                    .where(
                        WorkspaceMemoryRow.workspace_id == workspace_id,
                        WorkspaceMemoryRow.kind == r.kind,
                        WorkspaceMemoryRow.key == r.key,
                        WorkspaceMemoryRow.id != r.id,
                        WorkspaceMemoryRow.status.in_([MemoryStatus.APPROVED, MemoryStatus.STALE]),
                    )
                    .values(
                        status=MemoryStatus.SUPERSEDED,
                        superseded_by=r.id,
                        status_reason="superseded",
                        updated_at=now,
                    )
                )
                r.status = MemoryStatus.APPROVED
                r.status_reason = reason
                r.updated_at = now
                r.conflicts_with = None
                s.flush()
                return _to_model(r)
        except IntegrityError as exc:
            raise MemoryConflict(str(exc.orig)) from exc

    def record_hits(self, workspace_id: str, ids: Sequence[str], now: datetime) -> None:
        if not ids:
            return
        with self._sf.begin() as s:
            s.execute(
                update(WorkspaceMemoryRow)
                .where(
                    WorkspaceMemoryRow.workspace_id == workspace_id,
                    WorkspaceMemoryRow.id.in_(list(ids)),
                )
                .values(hit_count=WorkspaceMemoryRow.hit_count + 1, last_used_at=now)
            )

    def bump_feedback(self, workspace_id: str, memory_id: str) -> Memory:
        with self._sf.begin() as s:
            r = self._row(s, workspace_id, memory_id)
            r.structured = {**r.structured, FEEDBACK_KEY: _feedback(r.structured) + 1}
            s.flush()
            return _to_model(r)

    def bump_occurrence(self, workspace_id: str, memory_id: str) -> Memory:
        with self._sf.begin() as s:
            r = self._row(s, workspace_id, memory_id)
            n = _counter(r.structured, OCCURRENCES_KEY) + 1
            r.structured = {**r.structured, OCCURRENCES_KEY: n}
            s.flush()
            return _to_model(r)

    def delete_lineage(self, workspace_id: str, kind: MemoryKind, key: str) -> int:
        with self._sf.begin() as s:
            gone = s.execute(
                delete(WorkspaceMemoryRow)
                .where(
                    WorkspaceMemoryRow.workspace_id == workspace_id,
                    WorkspaceMemoryRow.kind == kind,
                    WorkspaceMemoryRow.key == key,
                )
                .returning(WorkspaceMemoryRow.id)
            ).all()
            return len(gone)


__all__ = [
    "DEFAULT_LIMIT",
    "LIVE_STATUSES",
    "InMemoryMemoryStore",
    "MemoryReader",
    "MemoryStore",
    "PostgresMemoryStore",
]
