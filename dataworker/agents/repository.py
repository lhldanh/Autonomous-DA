"""Agent run persistence: one protocol, an in-memory and a Postgres implementation.

`create` is idempotent on `id` (use `agent_run_id(...)` for a stable one), so a child started again
after a resume returns the existing row. Status changes follow `models.TRANSITIONS`; a finished
agent never changes again. `tree`/`children` are the trace-viewer queries.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from dataworker.agents.models import (
    MAX_ERROR_CHARS,
    MAX_SUMMARY_CHARS,
    AgentBudget,
    AgentNode,
    AgentRun,
    AgentUsage,
    IllegalAgentTransition,
    UnknownAgentRun,
    bound_brief,
    build_tree,
    check_transition,
    clip,
)
from dataworker.db.models import AgentRole, AgentRunRow, AgentStatus, AnalysisRun


class AgentRunRepository(Protocol):
    def create(
        self,
        run_id: str,
        role: AgentRole,
        *,
        id: str,
        parent_agent_run_id: str | None = None,
        brief: dict[str, Any] | None = None,
        budget: AgentBudget | None = None,
    ) -> AgentRun:
        """Insert a pending agent run, or return the existing one with this id. LookupError for an
        unknown run or parent; ValueError when the parent belongs to another run or the brief is
        too large."""
        ...

    def get(self, id: str) -> AgentRun | None: ...

    def start(self, id: str) -> AgentRun:
        """pending -> running (sets `started_at`). Starting a running agent is a no-op."""
        ...

    def add_usage(self, id: str, usage: AgentUsage) -> AgentRun:
        """Accumulate usage on an agent that is not finished."""
        ...

    def finish(
        self,
        id: str,
        status: AgentStatus,
        *,
        result_summary: str | None = None,
        findings_count: int | None = None,
        usage: AgentUsage | None = None,
        error: str | None = None,
    ) -> AgentRun:
        """running (or pending, for cancelled) -> a terminal status. `usage`, when given, is the
        final total and replaces what `add_usage` accumulated."""
        ...

    def children(self, parent_agent_run_id: str) -> list[AgentRun]: ...

    def list(self, run_id: str) -> list[AgentRun]:
        """Every agent run of the run, oldest first."""
        ...

    def tree(self, run_id: str) -> list[AgentNode]: ...


def _check_create(
    run_id: str, parent: AgentRun | None, parent_id: str | None, brief: dict[str, Any] | None
) -> dict[str, Any]:
    if parent_id is not None:
        if parent is None:
            raise UnknownAgentRun(f"unknown parent agent run {parent_id!r}")
        if parent.run_id != run_id:
            raise ValueError("parent agent run belongs to a different run")
    return bound_brief(brief)


class InMemoryAgentRunRepository:
    def __init__(self, known_runs: set[str] | None = None) -> None:
        """`known_runs`: when given, creating under any other run id is a LookupError (the
        Postgres FK); None accepts every run id."""
        self._rows: dict[str, AgentRun] = {}
        self._order: list[str] = []
        self._known = known_runs
        self._lock = threading.RLock()

    def _get(self, id: str) -> AgentRun:
        row = self._rows.get(id)
        if row is None:
            raise UnknownAgentRun(f"unknown agent run {id!r}")
        return row

    def create(
        self,
        run_id: str,
        role: AgentRole,
        *,
        id: str,
        parent_agent_run_id: str | None = None,
        brief: dict[str, Any] | None = None,
        budget: AgentBudget | None = None,
    ) -> AgentRun:
        with self._lock:
            if id in self._rows:
                return self._rows[id]
            if self._known is not None and run_id not in self._known:
                raise LookupError(f"unknown run {run_id!r}")
            parent = self._rows.get(parent_agent_run_id) if parent_agent_run_id else None
            data = _check_create(run_id, parent, parent_agent_run_id, brief)
            row = AgentRun(
                id=id,
                run_id=run_id,
                parent_agent_run_id=parent_agent_run_id,
                role=role,
                brief=data,
                budget=budget or AgentBudget(),
                created_at=datetime.now(UTC),
            )
            self._rows[id] = row
            self._order.append(id)
            return row

    def get(self, id: str) -> AgentRun | None:
        with self._lock:
            return self._rows.get(id)

    def _put(self, row: AgentRun) -> AgentRun:
        self._rows[row.id] = row
        return row

    def start(self, id: str) -> AgentRun:
        with self._lock:
            row = self._get(id)
            if row.status is AgentStatus.RUNNING:
                return row
            check_transition(row.status, AgentStatus.RUNNING)
            return self._put(
                row.model_copy(
                    update={"status": AgentStatus.RUNNING, "started_at": datetime.now(UTC)}
                )
            )

    def add_usage(self, id: str, usage: AgentUsage) -> AgentRun:
        with self._lock:
            row = self._get(id)
            _require_open(row)
            return self._put(row.model_copy(update={"usage": row.usage.plus(usage)}))

    def finish(
        self,
        id: str,
        status: AgentStatus,
        *,
        result_summary: str | None = None,
        findings_count: int | None = None,
        usage: AgentUsage | None = None,
        error: str | None = None,
    ) -> AgentRun:
        with self._lock:
            row = self._get(id)
            check_transition(row.status, status)
            upd: dict[str, Any] = {
                "status": status,
                "finished_at": datetime.now(UTC),
                "result_summary": clip(result_summary, MAX_SUMMARY_CHARS),
                "error": clip(error, MAX_ERROR_CHARS),
            }
            if findings_count is not None:
                upd["findings_count"] = findings_count
            if usage is not None:
                upd["usage"] = usage
            return self._put(row.model_copy(update=upd))

    def children(self, parent_agent_run_id: str) -> list[AgentRun]:
        with self._lock:
            return [
                r
                for i in self._order
                if (r := self._rows[i]).parent_agent_run_id == parent_agent_run_id
            ]

    def list(self, run_id: str) -> list[AgentRun]:
        with self._lock:
            return [r for i in self._order if (r := self._rows[i]).run_id == run_id]

    def tree(self, run_id: str) -> list[AgentNode]:
        return build_tree(self.list(run_id))


def _require_open(row: AgentRun) -> None:
    if row.status not in (AgentStatus.PENDING, AgentStatus.RUNNING):
        raise IllegalAgentTransition(f"agent run {row.id} is already {row.status.value}")


def _to_model(r: AgentRunRow) -> AgentRun:
    return AgentRun(
        id=r.id,
        run_id=r.run_id,
        parent_agent_run_id=r.parent_agent_run_id,
        role=AgentRole(r.role),
        status=AgentStatus(r.status),
        brief=r.brief,
        budget=AgentBudget(
            max_tokens=r.max_tokens, max_steps=r.max_steps, max_sql_calls=r.max_sql_calls
        ),
        usage=AgentUsage(tokens=r.tokens_used, steps=r.steps_used, sql_calls=r.sql_calls_used),
        created_at=r.created_at,
        started_at=r.started_at,
        finished_at=r.finished_at,
        result_summary=r.result_summary,
        findings_count=r.findings_count,
        error=r.error,
    )


class PostgresAgentRunRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def _load(self, s: Session, id: str, *, lock: bool = False) -> AgentRunRow:
        stmt = select(AgentRunRow).where(AgentRunRow.id == id)
        row = s.execute(stmt.with_for_update() if lock else stmt).scalar_one_or_none()
        if row is None:
            raise UnknownAgentRun(f"unknown agent run {id!r}")
        return row

    def create(
        self,
        run_id: str,
        role: AgentRole,
        *,
        id: str,
        parent_agent_run_id: str | None = None,
        brief: dict[str, Any] | None = None,
        budget: AgentBudget | None = None,
    ) -> AgentRun:
        with self._sf.begin() as s:
            existing = s.get(AgentRunRow, id)
            if existing is not None:
                return _to_model(existing)
            if s.get(AnalysisRun, run_id) is None:
                raise LookupError(f"unknown run {run_id!r}")
            parent = s.get(AgentRunRow, parent_agent_run_id) if parent_agent_run_id else None
            data = _check_create(
                run_id, _to_model(parent) if parent else None, parent_agent_run_id, brief
            )
            b = budget or AgentBudget()
            row = AgentRunRow(
                id=id,
                run_id=run_id,
                parent_agent_run_id=parent_agent_run_id,
                role=role,
                status=AgentStatus.PENDING,
                created_at=datetime.now(UTC),  # not now(): that is the transaction start
                brief=data,
                max_tokens=b.max_tokens,
                max_steps=b.max_steps,
                max_sql_calls=b.max_sql_calls,
            )
            s.add(row)
            s.flush()
            s.refresh(row)
            return _to_model(row)

    def get(self, id: str) -> AgentRun | None:
        with self._sf() as s:
            row = s.get(AgentRunRow, id)
            return _to_model(row) if row else None

    def start(self, id: str) -> AgentRun:
        with self._sf.begin() as s:
            row = self._load(s, id, lock=True)
            if row.status is AgentStatus.RUNNING:
                return _to_model(row)
            check_transition(AgentStatus(row.status), AgentStatus.RUNNING)
            row.status = AgentStatus.RUNNING
            row.started_at = datetime.now(UTC)
            s.flush()
            return _to_model(row)

    def add_usage(self, id: str, usage: AgentUsage) -> AgentRun:
        with self._sf.begin() as s:
            row = self._load(s, id, lock=True)
            _require_open(_to_model(row))
            s.execute(
                update(AgentRunRow)
                .where(AgentRunRow.id == id)
                .values(
                    tokens_used=AgentRunRow.tokens_used + usage.tokens,
                    steps_used=AgentRunRow.steps_used + usage.steps,
                    sql_calls_used=AgentRunRow.sql_calls_used + usage.sql_calls,
                )
            )
            s.refresh(row)
            return _to_model(row)

    def finish(
        self,
        id: str,
        status: AgentStatus,
        *,
        result_summary: str | None = None,
        findings_count: int | None = None,
        usage: AgentUsage | None = None,
        error: str | None = None,
    ) -> AgentRun:
        with self._sf.begin() as s:
            row = self._load(s, id, lock=True)
            check_transition(AgentStatus(row.status), status)
            row.status = status
            row.finished_at = datetime.now(UTC)
            row.result_summary = clip(result_summary, MAX_SUMMARY_CHARS)
            row.error = clip(error, MAX_ERROR_CHARS)
            if findings_count is not None:
                row.findings_count = findings_count
            if usage is not None:
                row.tokens_used, row.steps_used, row.sql_calls_used = (
                    usage.tokens,
                    usage.steps,
                    usage.sql_calls,
                )
            s.flush()
            return _to_model(row)

    def children(self, parent_agent_run_id: str) -> list[AgentRun]:
        with self._sf() as s:
            rows = s.execute(
                select(AgentRunRow)
                .where(AgentRunRow.parent_agent_run_id == parent_agent_run_id)
                .order_by(AgentRunRow.created_at, AgentRunRow.id)
            ).scalars()
            return [_to_model(r) for r in rows]

    def list(self, run_id: str) -> list[AgentRun]:
        with self._sf() as s:
            rows = s.execute(
                select(AgentRunRow)
                .where(AgentRunRow.run_id == run_id)
                .order_by(AgentRunRow.created_at, AgentRunRow.id)
            ).scalars()
            return [_to_model(r) for r in rows]

    def tree(self, run_id: str) -> list[AgentNode]:
        return build_tree(self.list(run_id))
