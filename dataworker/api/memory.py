"""A `RunManager` that keeps run rows in memory: local development and offline tests.

It reuses the real manager's graph driving (`run_graph`, `answer`, cancel handling); only the
storage of the `analysis_run` rows differs. Postgres is not needed.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import NoResultFound

from dataworker.db.models import AnalysisRun, EventType, RunStatus
from dataworker.events.sink import EventSink
from dataworker.runs import RunManager, derive_run_id


class InMemoryRunManager(RunManager):
    def __init__(self, sink: EventSink) -> None:
        self._sink = sink
        self._rows: dict[str, AnalysisRun] = {}
        self._lock = threading.RLock()

    def start_run(
        self,
        objective: str,
        *,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        run_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> tuple[AnalysisRun, bool]:
        rid = run_id or derive_run_id(objective, params, idempotency_key)
        with self._lock:
            if rid in self._rows:
                return self._rows[rid], False
            row = AnalysisRun(
                id=rid,
                objective=objective,
                status=RunStatus.PENDING,
                config={**(config or {}), "params": params},
                created_at=datetime.now(UTC),
                last_seq=0,
            )
            self._rows[rid] = row
            return row, True

    def get_run(self, run_id: str) -> AnalysisRun:
        with self._lock:
            try:
                return self._rows[run_id]
            except KeyError:
                raise NoResultFound(f"unknown run {run_id!r}") from None

    def request_cancel(self, run_id: str) -> RunStatus:
        with self._lock:
            run = self.get_run(run_id)
            if run.status not in (RunStatus.PENDING, RunStatus.RUNNING):
                return run.status
            was_pending = run.status is RunStatus.PENDING
            run.status = RunStatus.CANCELLED if was_pending else RunStatus.CANCELLING
            if was_pending:
                run.finished_at = datetime.now(UTC)
            status = run.status
        self._sink.emit(run_id, EventType.CANCEL_REQUESTED, idempotency_key="run:cancel_requested")
        if status is RunStatus.CANCELLED:  # never started: nothing else will say it ended
            self._close(run_id)
            self._sink.emit(run_id, EventType.CANCELLED, idempotency_key="run:cancelled")
        return status

    def _mark(self, run_id: str, status: RunStatus, error: str | None = None) -> None:
        with self._lock:
            run = self.get_run(run_id)
            now = datetime.now(UTC)
            if status is RunStatus.RUNNING:
                if run.started_at is None:
                    run.started_at = now
                if run.status not in (RunStatus.CANCELLING, RunStatus.CANCELLED):
                    run.status, run.error = status, error
            elif run.status is not RunStatus.CANCELLED:
                run.status, run.error, run.finished_at = status, error, now
