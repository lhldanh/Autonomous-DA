"""Event sinks: where run events are persisted. Ordered, self-contained, deduplicated."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from dataworker.db.models import AnalysisRun, EventType, RunEvent, RunStatus
from dataworker.events.payload import MAX_PAYLOAD_BYTES, Redactor, default_redact, prepare_payload
from dataworker.events.tagging import current_agent_run_id


@dataclass(frozen=True, slots=True)
class EventRecord:
    run_id: str
    seq: int
    ts: datetime
    event_type: EventType
    node: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    payload_truncated: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int | None = None
    idempotency_key: str | None = None
    agent_run_id: str | None = None  # None: the run itself


@runtime_checkable
class EventSink(Protocol):
    def emit(
        self,
        run_id: str,
        event_type: EventType,
        *,
        node: str | None = None,
        payload: Any = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        duration_ms: int | None = None,
        idempotency_key: str | None = None,
        agent_run_id: str | None = None,
    ) -> EventRecord:
        """Append an event. With an idempotency key already stored for this run, nothing is
        written and the stored record is returned (so re-running a node after resume is safe).
        `agent_run_id` defaults to the ambient `agent_scope`, else None."""
        ...

    def list_events(self, run_id: str, *, agent_run_id: str | None = None) -> list[EventRecord]:
        """Events in seq order; with `agent_run_id`, only those tagged with it."""
        ...


# After a run is `cancelled` or `failed` its stream is closed: a worker thread that was mid-call
# when the run ended must not append (`llm_call`, `node_end`, ...) behind the terminal event. Only
# the `cancelled` event itself may still be written, and a resume reopens a failed run.
CLOSED_STATUSES = frozenset({RunStatus.CANCELLED, RunStatus.FAILED})
# The run manager's own cancel events: a run cancelled while still pending commits `cancelled`
# before it announces `cancel_requested`, and both are idempotent (`run:cancel_requested`).
ALLOWED_WHEN_CLOSED = frozenset({EventType.CANCELLED, EventType.CANCEL_REQUESTED})


def _dropped(run_id: str, event_type: EventType, node: str | None) -> EventRecord:
    """What `emit` returns for an event refused after the run's terminal status (not stored)."""
    return EventRecord(
        run_id=run_id,
        seq=0,
        ts=datetime.now(UTC),
        event_type=event_type,
        node=node,
        payload={"after_terminal": True},
    )


def _record(e: RunEvent) -> EventRecord:
    return EventRecord(
        run_id=e.run_id,
        seq=e.seq,
        ts=e.ts,
        event_type=EventType(e.event_type),
        node=e.node,
        payload=e.payload,
        payload_truncated=e.payload_truncated,
        input_tokens=e.input_tokens,
        output_tokens=e.output_tokens,
        duration_ms=e.duration_ms,
        idempotency_key=e.idempotency_key,
        agent_run_id=e.agent_run_id,
    )


class PostgresEventSink:
    """Seq is assigned inside one transaction that locks the run row, so concurrent emitters
    get distinct, increasing numbers and a duplicate key consumes no seq."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        redactor: Redactor = default_redact,
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
    ) -> None:
        self._sf = session_factory
        self._redactor = redactor
        self._max = max_payload_bytes

    def emit(
        self,
        run_id: str,
        event_type: EventType,
        *,
        node: str | None = None,
        payload: Any = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        duration_ms: int | None = None,
        idempotency_key: str | None = None,
        agent_run_id: str | None = None,
    ) -> EventRecord:
        data, truncated = prepare_payload(payload, self._redactor, self._max)
        tag = agent_run_id if agent_run_id is not None else current_agent_run_id()
        with self._sf.begin() as s:
            locked = s.execute(
                select(AnalysisRun.id, AnalysisRun.status)
                .where(AnalysisRun.id == run_id)
                .with_for_update()
            ).one_or_none()
            if locked is None:
                raise LookupError(f"unknown run {run_id!r}")
            if locked.status in CLOSED_STATUSES and event_type not in ALLOWED_WHEN_CLOSED:
                return _dropped(run_id, event_type, node)
            if idempotency_key is not None:
                existing = s.execute(
                    select(RunEvent).where(
                        RunEvent.run_id == run_id, RunEvent.idempotency_key == idempotency_key
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    return _record(existing)
            seq = s.execute(
                update(AnalysisRun)
                .where(AnalysisRun.id == run_id)
                .values(last_seq=AnalysisRun.last_seq + 1)
                .returning(AnalysisRun.last_seq)
            ).scalar_one()
            row = RunEvent(
                run_id=run_id,
                seq=seq,
                event_type=event_type,
                node=node,
                payload=data,
                payload_truncated=truncated,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                duration_ms=duration_ms,
                idempotency_key=idempotency_key,
                agent_run_id=tag,
            )
            s.add(row)
            s.flush()
            s.refresh(row)
            return _record(row)

    def list_events(self, run_id: str, *, agent_run_id: str | None = None) -> list[EventRecord]:
        stmt = select(RunEvent).where(RunEvent.run_id == run_id)
        if agent_run_id is not None:
            stmt = stmt.where(RunEvent.agent_run_id == agent_run_id)
        with self._sf() as s:
            return [_record(r) for r in s.execute(stmt.order_by(RunEvent.seq)).scalars()]


class InMemoryEventSink:
    """Same semantics as `PostgresEventSink`, for unit tests and local runs."""

    def __init__(
        self, *, redactor: Redactor = default_redact, max_payload_bytes: int = MAX_PAYLOAD_BYTES
    ) -> None:
        self._events: dict[str, list[EventRecord]] = {}
        self._closed: set[str] = set()
        self._lock = threading.Lock()
        self._redactor = redactor
        self._max = max_payload_bytes

    def emit(
        self,
        run_id: str,
        event_type: EventType,
        *,
        node: str | None = None,
        payload: Any = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        duration_ms: int | None = None,
        idempotency_key: str | None = None,
        agent_run_id: str | None = None,
    ) -> EventRecord:
        data, truncated = prepare_payload(payload, self._redactor, self._max)
        tag = agent_run_id if agent_run_id is not None else current_agent_run_id()
        with self._lock:
            if run_id in self._closed and event_type not in ALLOWED_WHEN_CLOSED:
                return _dropped(run_id, event_type, node)
            events = self._events.setdefault(run_id, [])
            if idempotency_key is not None:
                for e in events:
                    if e.idempotency_key == idempotency_key:
                        return e
            rec = EventRecord(
                run_id=run_id,
                seq=len(events) + 1,
                ts=datetime.now(UTC),
                event_type=event_type,
                node=node,
                payload=data,
                payload_truncated=truncated,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                duration_ms=duration_ms,
                idempotency_key=idempotency_key,
                agent_run_id=tag,
            )
            events.append(rec)
            return rec

    def close(self, run_id: str) -> None:
        """Refuse every later event of the run except `cancelled` (the run ended)."""
        with self._lock:
            self._closed.add(run_id)

    def reopen(self, run_id: str) -> None:
        with self._lock:
            self._closed.discard(run_id)

    def list_events(self, run_id: str, *, agent_run_id: str | None = None) -> list[EventRecord]:
        with self._lock:
            events = list(self._events.get(run_id, []))
        if agent_run_id is None:
            return events
        return [e for e in events if e.agent_run_id == agent_run_id]
