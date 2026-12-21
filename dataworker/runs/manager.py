"""Run lifecycle: idempotent start, cancel at node boundaries, resume from the checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from dataworker.config import Settings
from dataworker.db.models import AnalysisRun, EventType, RunStatus
from dataworker.events.node import RunCancelled
from dataworker.events.sink import EventSink

TERMINAL = frozenset({RunStatus.SUCCEEDED, RunStatus.CANCELLED})
RESUMABLE = frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.PARTIAL})


class Invokable(Protocol):
    """The slice of a compiled LangGraph graph the manager needs."""

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any: ...
    def get_state(self, config: RunnableConfig) -> Any: ...


def derive_run_id(
    objective: str, params: dict[str, Any] | None = None, idempotency_key: str | None = None
) -> str:
    """Stable id: the same objective + params + idempotency key always map to the same run."""
    blob = json.dumps(
        {"objective": objective, "params": params or {}, "key": idempotency_key},
        sort_keys=True,
        default=str,
    )
    return "run_" + hashlib.sha256(blob.encode()).hexdigest()[:32]


def git_sha() -> str | None:
    if sha := os.environ.get("GIT_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def config_snapshot(settings: Settings, budgets: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the run was started with, for replay and reproducibility. No secrets."""
    return {"model": settings.llm_model, "budgets": budgets or {}, "git_sha": git_sha()}


class RunManager:
    def __init__(self, session_factory: sessionmaker[Session], sink: EventSink) -> None:
        self._sf = session_factory
        self._sink = sink

    # --- start ---
    def start_run(
        self,
        objective: str,
        *,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        run_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> tuple[AnalysisRun, bool]:
        """Create the run, or return the existing one. Returns (run, created)."""
        rid = run_id or derive_run_id(objective, params, idempotency_key)
        with self._sf.begin() as s:
            inserted = s.execute(
                pg_insert(AnalysisRun)
                .values(id=rid, objective=objective, config={**(config or {}), "params": params})
                .on_conflict_do_nothing(index_elements=[AnalysisRun.id])
                .returning(AnalysisRun.id)
            ).scalar_one_or_none()
            run = s.execute(select(AnalysisRun).where(AnalysisRun.id == rid)).scalar_one()
            return run, inserted is not None

    def get_run(self, run_id: str) -> AnalysisRun:
        with self._sf() as s:
            return s.execute(select(AnalysisRun).where(AnalysisRun.id == run_id)).scalar_one()

    # --- cancel ---
    def request_cancel(self, run_id: str) -> RunStatus:
        """Flip a live run to `cancelling`; the next node boundary stops it. A run that never
        started is cancelled immediately; finished runs are left alone."""
        with self._sf.begin() as s:
            run = s.execute(
                select(AnalysisRun).where(AnalysisRun.id == run_id).with_for_update()
            ).scalar_one()
            if run.status in (RunStatus.PENDING, RunStatus.RUNNING):
                run.status = (
                    RunStatus.CANCELLED if run.status is RunStatus.PENDING else RunStatus.CANCELLING
                )
                if run.status is RunStatus.CANCELLED:
                    run.finished_at = datetime.now(UTC)
                changed = True
            else:
                changed = False
            status = run.status
        if changed:
            self._sink.emit(
                run_id, EventType.CANCEL_REQUESTED, idempotency_key="run:cancel_requested"
            )
            if status is RunStatus.CANCELLED:  # never started: nothing else will say it ended
                self._close(run_id)
                self._sink.emit(run_id, EventType.CANCELLED, idempotency_key="run:cancelled")
        return status

    def is_cancel_requested(self, run_id: str) -> bool:
        return self.get_run(run_id).status in (RunStatus.CANCELLING, RunStatus.CANCELLED)

    # --- run / resume ---
    def run_graph(
        self, run_id: str, graph: Invokable, input: Any = None, *, resume_value: Any = None
    ) -> RunStatus:
        """Start the graph, or continue it from its last checkpoint (thread_id = run_id).

        Finished runs are a no-op, so calling this twice for the same id is safe. A graph that
        pauses on an `interrupt()` (e.g. the Clarify question) leaves the run `running`, not
        `succeeded`: it is waiting for input, see `is_paused`. Pass the user's answer as
        `resume_value` (or use `answer`) to continue it."""
        status = self.get_run(run_id).status
        if status in TERMINAL:
            return status
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        snapshot = graph.get_state(config)
        has_checkpoint = snapshot.created_at is not None
        if status is RunStatus.CANCELLING:
            return self._finish_cancelled(run_id)
        self._mark(run_id, RunStatus.RUNNING)
        if self.get_run(run_id).status in (RunStatus.CANCELLING, RunStatus.CANCELLED):
            return self._finish_cancelled(run_id)  # a cancel landed between the read and the mark
        self._reopen(run_id)
        try:
            if has_checkpoint and not snapshot.next:
                pass  # every node already ran; only the final status write was lost
            else:
                if resume_value is not None:
                    graph_input: Any = Command(resume=resume_value)
                else:
                    graph_input = None if has_checkpoint else input
                graph.invoke(graph_input, config)
                if graph.get_state(config).next and self._interrupted(graph, config):
                    return RunStatus.RUNNING  # paused for input; not finished
        except RunCancelled:
            return self._finish_cancelled(run_id)
        except Exception as exc:
            self._close(run_id)
            self._mark(run_id, RunStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            raise
        self._mark(run_id, RunStatus.SUCCEEDED)
        return RunStatus.SUCCEEDED

    def is_paused(self, run_id: str, graph: Invokable) -> bool:
        """True while the graph waits on an interrupt (e.g. an unanswered clarification)."""
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        return self._interrupted(graph, config)

    def answer(self, run_id: str, graph: Invokable, value: Any) -> RunStatus:
        """Deliver the user's answer to a paused run and continue it."""
        if not self.is_paused(run_id, graph):
            raise ValueError(f"run {run_id} is not waiting for input")
        return self.run_graph(run_id, graph, resume_value=value)

    @staticmethod
    def _interrupted(graph: Invokable, config: RunnableConfig) -> bool:
        snapshot = graph.get_state(config)
        return any(getattr(t, "interrupts", ()) for t in getattr(snapshot, "tasks", ()))

    def resume_run(self, run_id: str, graph: Invokable) -> RunStatus:
        """Continue a crashed, failed or partial run; refuses finished or never-started runs."""
        status = self.get_run(run_id).status
        if status not in RESUMABLE:
            raise ValueError(f"run {run_id} is {status.value}; only {sorted(RESUMABLE)} resume")
        return self.run_graph(run_id, graph)

    # --- internals ---
    def _mark(self, run_id: str, status: RunStatus, error: str | None = None) -> None:
        """Set status without ever overwriting a cancel (RUNNING must not undo `cancelling`,
        and a finish must not undo `cancelled`)."""
        now = datetime.now(UTC)
        with self._sf.begin() as s:
            if status is RunStatus.RUNNING:
                s.execute(
                    update(AnalysisRun)
                    .where(AnalysisRun.id == run_id, AnalysisRun.started_at.is_(None))
                    .values(started_at=now)
                )
                values: dict[str, Any] = {"status": status, "error": error}
                guard = AnalysisRun.status.not_in((RunStatus.CANCELLING, RunStatus.CANCELLED))
            else:
                values = {"status": status, "error": error, "finished_at": now}
                guard = AnalysisRun.status != RunStatus.CANCELLED
            s.execute(update(AnalysisRun).where(AnalysisRun.id == run_id, guard).values(**values))

    def _close(self, run_id: str) -> None:
        """Stop the run's event stream (sinks without the hook decide from the run status)."""
        if (close := getattr(self._sink, "close", None)) is not None:
            close(run_id)

    def _reopen(self, run_id: str) -> None:
        if (reopen := getattr(self._sink, "reopen", None)) is not None:
            reopen(run_id)

    def _finish_cancelled(self, run_id: str) -> RunStatus:
        self._close(run_id)
        self._mark(run_id, RunStatus.CANCELLED)
        self._sink.emit(run_id, EventType.CANCELLED, idempotency_key="run:cancelled")
        return RunStatus.CANCELLED
