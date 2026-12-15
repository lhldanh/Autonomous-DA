"""Replay-only demo endpoints and the adapter that answers `/runs/{id}...` for replay sessions.

Active only with `DEMO_REPLAY_ONLY=1`. Nothing here touches the run store, the event store, the
artifact store, a model or a data source: sessions are `dataworker.replay` engines over fixtures
that were loaded and validated at startup, and artifact previews are rebuilt from the recorded
events. See docs/replay.md.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dataworker.api.agent_tree import synthesize_agents
from dataworker.api.errors import ApiError
from dataworker.api.models import (
    AgentList,
    ArtifactDetail,
    ArtifactList,
    ArtifactPreview,
    ArtifactSummary,
    CancelResponse,
    EventsPage,
    EventView,
    RunView,
)
from dataworker.api.settings import ApiSettings
from dataworker.db.models import EventType
from dataworker.events import default_redact
from dataworker.replay import (
    FixtureStore,
    NotWaitingForAnswer,
    ReplaySession,
    ReplaySessions,
    SessionLimits,
    SessionRefused,
    Step,
)

MAX_CELL_CHARS = 200
Sleep = Callable[[float], Awaitable[None]]


class CreateReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fixture_id: str = Field(min_length=1, max_length=64)
    speed: Literal["1x", "4x", "instant"] = "1x"


class ReplayAccepted(BaseModel):
    run_id: str
    status: str
    created: bool = True
    links: dict[str, str]
    fixture_id: str
    speed: str
    expires_in_s: int


def _cell(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, bool | int | float):
        return v
    s = str(v)
    return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 3] + "..."


class ReplayHub:
    def __init__(
        self,
        store: FixtureStore,
        sessions: ReplaySessions,
        *,
        sse_heartbeat_s: float = 15.0,
        sse_poll_s: float = 0.25,
        sse_max_s: float = 3600.0,
        preview_rows: int = 20,
        preview_max_rows: int = 100,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.store = store
        self.sessions = sessions
        self._heartbeat = sse_heartbeat_s
        self._poll = sse_poll_s
        self._max_s = sse_max_s
        self._rows = preview_rows
        self._max_rows = preview_max_rows
        self._sleep = sleep

    @classmethod
    def from_settings(cls, cfg: ApiSettings) -> ReplayHub:
        return cls(
            FixtureStore(cfg.replay_fixtures_dir, max_bytes=cfg.replay_max_fixture_bytes),
            ReplaySessions(
                SessionLimits(
                    max_active=cfg.replay_max_sessions,
                    max_active_per_client=cfg.replay_max_sessions_per_client,
                    ttl_s=cfg.replay_session_ttl_s,
                )
            ),
            sse_heartbeat_s=cfg.sse_heartbeat_s,
            sse_poll_s=min(cfg.sse_poll_s, 0.25),
            sse_max_s=cfg.sse_max_s,
            preview_rows=cfg.artifact_preview_rows,
            preview_max_rows=cfg.artifact_preview_max_rows,
        )

    # --- catalog and sessions ----------------------------------------------------------------
    def catalog(self) -> dict[str, Any]:
        return {"fixtures": self.store.catalog()}

    def create(self, fixture_id: str, speed: str, client: str) -> ReplayAccepted:
        fixture = self.store.get(fixture_id)
        if fixture is None:
            raise ApiError(404, "fixture_not_found", "no such demo run")
        try:
            s = self.sessions.create(fixture, speed, client)
        except SessionRefused as exc:
            status = 503 if exc.code == "replay_busy" else 429
            raise ApiError(
                status,
                exc.code,
                str(exc),
                headers={"Retry-After": str(max(int(exc.retry_after), 1))},
            ) from exc
        base = f"/runs/{s.id}"
        return ReplayAccepted(
            run_id=s.id,
            status=s.engine.snapshot().status,
            links={"self": base, "events": f"{base}/events", "artifacts": f"{base}/artifacts"},
            fixture_id=fixture_id,
            speed=speed,
            expires_in_s=int(self.sessions.remaining_s(s)),
        )

    def owns(self, run_id: str) -> bool:
        return self.sessions.is_session_id(run_id)

    def find(self, run_id: str) -> ReplaySession:
        s = self.sessions.get(run_id) if self.sessions.is_session_id(run_id) else None
        if s is None:
            raise ApiError(404, "run_not_found", "no such run")
        return s

    # --- run view ----------------------------------------------------------------------------
    @staticmethod
    def _artifact_ids(steps: list[Step]) -> list[str]:
        seen: dict[str, None] = {}
        for s in steps:
            p = s.event.payload
            aid = p.get("artifact_id")
            if (
                s.event.event_type is EventType.TOOL_RESULT
                and p.get("status") == "ok"
                and isinstance(aid, str)
            ):
                seen.setdefault(aid)
        return list(seen)

    def view(self, run_id: str) -> RunView:
        s = self.find(run_id)
        snap = s.engine.snapshot()
        steps = s.engine.events_after(0)
        report = report_kind = None
        for st in reversed(steps):
            if st.event.payload.get("kind") == "final_report":
                report = str(st.event.payload.get("markdown") or "") or None
                report_kind = st.event.payload.get("report_kind")
                break
        phases = [
            st.event.node
            for st in steps
            if st.event.event_type is EventType.NODE_START and st.event.node
        ]
        finished = snap.status not in ("running", "paused")
        return RunView(
            run_id=s.id,
            objective=s.fixture.script.objective,
            status=snap.status,
            phase=phases[-1] if phases else None,
            created_at=steps[0].event.ts if steps else None,
            started_at=steps[0].event.ts if steps else None,
            finished_at=steps[-1].event.ts if steps and finished else None,
            last_seq=snap.last_seq,
            question=snap.question,
            report=default_redact(report),
            report_kind=report_kind,
            artifact_count=len(self._artifact_ids(steps)),
        )

    # --- controls ----------------------------------------------------------------------------
    def answer(self, run_id: str, text: str) -> CancelResponse:
        s = self.find(run_id)
        try:
            s.engine.answer(text)
        except NotWaitingForAnswer as exc:
            raise ApiError(409, "not_waiting_for_answer", str(exc)) from exc
        return CancelResponse(run_id=s.id, status="running")

    def cancel(self, run_id: str) -> CancelResponse:
        s = self.find(run_id)
        s.engine.cancel()
        return CancelResponse(run_id=s.id, status=s.engine.snapshot().status)

    def set_paused(self, run_id: str, paused: bool) -> dict[str, Any]:
        s = self.find(run_id)
        if paused:
            s.engine.pause()
        else:
            s.engine.resume()
        return {"run_id": s.id, "viewer_paused": s.engine.snapshot().viewer_paused}

    # --- events ------------------------------------------------------------------------------
    @staticmethod
    def event_view(step: Step) -> EventView:
        e = step.event
        return EventView(
            seq=e.seq,
            ts=e.ts,
            event_type=e.event_type.value,
            node=e.node,
            payload=default_redact(e.payload),
            payload_truncated=e.payload_truncated,
            input_tokens=e.input_tokens,
            output_tokens=e.output_tokens,
            duration_ms=e.duration_ms,
            agent_run_id=e.agent_run_id,
        )

    def events_page(self, run_id: str, after: int, limit: int) -> EventsPage:
        s = self.find(run_id)
        snap = s.engine.snapshot()  # status first: events read after it are complete
        rows = s.engine.events_after(after)
        page = rows[:limit]
        return EventsPage(
            run_id=s.id,
            status=snap.status,
            events=[self.event_view(r) for r in page],
            next_after=page[-1].event.seq if page else after,
            done=snap.done and len(rows) <= limit,
        )

    async def sse(self, run_id: str, cursor: int) -> AsyncIterator[str]:
        """Same frames as the live stream: `run_event`, heartbeats, a final `end`."""
        clock = self.sessions.clock
        started = last_write = clock()
        yield "retry: 3000\n\n"
        while True:
            s = self.sessions.get(run_id)
            if s is None:
                end = json.dumps({"status": "cancelled", "reason": "expired", "last_seq": cursor})
                yield f"event: end\ndata: {end}\n\n"
                return
            snap = s.engine.snapshot()  # before the events: nothing is missed
            rows = s.engine.events_after(cursor)
            for st in rows:
                data = self.event_view(st).model_dump_json()
                yield f"id: {st.event.seq}\nevent: run_event\ndata: {data}\n\n"
                cursor = st.event.seq
            now = clock()
            if rows:
                last_write = now
            if snap.done or now - started >= self._max_s:
                reason = snap.status if snap.done else "timeout"
                end = json.dumps({"status": snap.status, "reason": reason, "last_seq": cursor})
                yield f"event: end\ndata: {end}\n\n"
                return
            if now - last_write >= self._heartbeat:
                yield ": heartbeat\n\n"
                last_write = now
            await self._sleep(self._poll)

    # --- agents ------------------------------------------------------------------------------
    def agents(self, run_id: str) -> AgentList:
        """A tree rebuilt from the tagged events of the recording (`[]` if none are tagged)."""
        s = self.find(run_id)
        events = [st.event for st in s.engine.events_after(0)]
        return AgentList(run_id=s.id, agents=synthesize_agents(events))

    # --- artifacts ---------------------------------------------------------------------------
    def list_artifacts(self, run_id: str) -> ArtifactList:
        s = self.find(run_id)
        out: list[ArtifactSummary] = []
        for aid in self._artifact_ids(s.engine.events_after(0)):
            a = s.fixture.artifacts.get(aid)
            out.append(
                ArtifactSummary(
                    artifact_id=aid,
                    row_count=a["row_count"] if a else None,
                    truncated=a["truncated"] if a else None,
                    tables=list(a["tables"]) if a else [],
                )
            )
        return ArtifactList(run_id=s.id, artifacts=out)

    def artifact_detail(self, run_id: str, artifact_id: str, limit: int | None) -> ArtifactDetail:
        s = self.find(run_id)
        owned = artifact_id in self._artifact_ids(s.engine.events_after(0))
        a = s.fixture.artifacts.get(artifact_id) if owned else None
        if a is None:
            raise ApiError(404, "artifact_not_found", "no such artifact in this run")
        n = min(limit or self._rows, self._max_rows)
        cols: list[str] = a["columns"]
        rows: list[list[Any]] = []
        for raw in a["rows"][:n]:
            masked = default_redact({c: _cell(v) for c, v in zip(cols, raw, strict=False)})
            rows.append([masked.get(c) for c in cols])
        return ArtifactDetail(
            artifact_id=artifact_id,
            run_id=s.id,
            row_count=a["row_count"],
            truncated=a["truncated"],
            sql=str(default_redact(a["sql"])),
            tables=list(a["tables"]),
            elapsed_ms=a["elapsed_ms"],
            preview=ArtifactPreview(
                columns=cols,
                rows=rows,
                preview_rows=len(rows),
                preview_truncated=a["row_count"] > len(rows),
            ),
        )
