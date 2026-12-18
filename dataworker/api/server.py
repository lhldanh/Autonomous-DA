"""`create_app(deps)`: the HTTP surface. See docs/api.md."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import anyio.to_thread
from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from dataworker.api.datasource_routes import UPLOAD_PATH, install_datasource_routes
from dataworker.api.errors import ApiError, install_error_handlers
from dataworker.api.memory_routes import install_memory_routes
from dataworker.api.models import (
    AgentList,
    AnswerRequest,
    ArtifactDetail,
    ArtifactList,
    CancelResponse,
    CreateRunRequest,
    EventsPage,
    RunAccepted,
    RunView,
    UsageSummary,
)
from dataworker.api.ratelimit import InMemoryRateLimiter
from dataworker.api.replay import CreateReplayRequest, ReplayAccepted, ReplayHub
from dataworker.api.service import ApiDeps, ConflictError, RunService, ThreadRunner
from dataworker.api.settings import ApiSettings
from dataworker.api.static import mount_web
from dataworker.api.streams import StreamSlots, guard
from dataworker.db.models import AnalysisRun
from dataworker.memory import MemoryManager
from dataworker.observability import init_tracing_from_env, shutdown_tracing
from dataworker.replay import BodyLimitMiddleware, SecurityHeadersMiddleware, console_csp

_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ARTIFACT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def create_app(
    deps: ApiDeps, settings: ApiSettings | None = None, memory: MemoryManager | None = None
) -> FastAPI:
    cfg = settings or ApiSettings()
    runner = deps.runner or ThreadRunner(cfg.max_concurrent_runs)
    limiter = deps.rate_limiter or InMemoryRateLimiter(cfg.rate_limit_per_minute)
    service = RunService(deps, runner)
    slots = StreamSlots(cfg.sse_max_streams, cfg.sse_max_streams_per_client)
    hub: ReplayHub | None = None
    if cfg.demo_replay_only:  # curated fixtures are loaded and validated now, not on a request
        hub = deps.replay or ReplayHub.from_settings(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        traced = init_tracing_from_env()  # OTEL_ENABLED (+ LANGFUSE_* keys): docs/observability.md
        yield
        if traced:
            shutdown_tracing()
        if isinstance(runner, ThreadRunner):
            runner.shutdown()
        if deps.on_shutdown is not None:
            deps.on_shutdown()

    app = FastAPI(title="DataWorker API", version="0.1.0", lifespan=lifespan)
    datasources_on = deps.datasources is not None and not cfg.demo_replay_only
    app.state.service = service
    app.state.stream_slots = slots
    install_error_handlers(app)
    if origins := cfg.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "OPTIONS", *(["DELETE"] if datasources_on else [])],
            allow_headers=[
                "Content-Type",
                "Last-Event-ID",
                *(["X-Datasources-Token"] if datasources_on else []),
            ],
            allow_credentials=False,
            max_age=600,
        )
    # Outermost (also covers CORS preflights and error responses), in live mode as well as in the
    # replay demo: a body is otherwise read in full before validation, and the console and API
    # answers would carry no nosniff / no-store / referrer headers. In live mode the cap leaves
    # room for the longest objective the settings allow (4 bytes per character in UTF-8).
    body_cap = cfg.max_request_bytes
    if not cfg.demo_replay_only:
        body_cap = max(body_cap, 4 * cfg.max_objective_chars + 4096)
    upload_limits = (
        {UPLOAD_PATH: cfg.datasources_max_upload_bytes + 65_536} if datasources_on else None
    )
    app.add_middleware(BodyLimitMiddleware, max_bytes=body_cap, path_limits=upload_limits)
    app.add_middleware(SecurityHeadersMiddleware, csp=console_csp(cfg.csp_connect_src_list))

    if datasources_on:
        assert deps.datasources is not None
        install_datasource_routes(app, deps.datasources, cfg)

    # --- helpers ---
    def writable(request: Request) -> None:
        if cfg.demo_replay_only:
            rid = request.path_params.get("run_id")
            replayed = hub is not None and isinstance(rid, str) and hub.owns(rid)
            if replayed and request.url.path.endswith(("/answer", "/cancel")):
                return  # steering a replay session: it changes nothing but that session
            raise ApiError(403, "demo_replay_only", "this server is read-only (replay demo)")

    def client_key(request: Request) -> str:
        if cfg.trust_forwarded_for and (fwd := request.headers.get("x-forwarded-for")):
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def load(run_id: str) -> AnalysisRun:
        run = service.find(run_id) if _RUN_ID.fullmatch(run_id) else None
        if run is None:
            raise ApiError(404, "run_not_found", "no such run")
        return run

    def links(run_id: str) -> dict[str, str]:
        base = f"/runs/{run_id}"
        return {"self": base, "events": f"{base}/events", "artifacts": f"{base}/artifacts"}

    # --- health ---
    @app.get("/healthz")
    @app.get("/health", include_in_schema=False)
    def healthz() -> dict[str, object]:
        return {"status": "ok", "demo_replay_only": cfg.demo_replay_only}

    # --- runs ---
    @app.post(
        "/runs", status_code=202, response_model=RunAccepted, dependencies=[Depends(writable)]
    )
    def create_run(body: CreateRunRequest, request: Request) -> RunAccepted:
        if len(body.objective) > cfg.max_objective_chars:
            raise ApiError(
                422,
                "objective_too_long",
                f"objective is {len(body.objective)} characters; the limit is "
                f"{cfg.max_objective_chars}",
            )
        if body.options.datasource_id is not None:
            try:
                if deps.datasources is None:
                    raise LookupError
                deps.datasources.get(body.options.datasource_id)
            except LookupError:
                raise ApiError(404, "datasource_not_found", "no such data source") from None
        if (retry := limiter.hit(client_key(request))) is not None:
            raise ApiError(
                429,
                "rate_limited",
                "too many runs started; retry later",
                headers={"Retry-After": str(max(int(retry) + 1, 1))},
            )
        run, created = service.start(body.objective, body.options, body.idempotency_key)
        return RunAccepted(
            run_id=run.id, status=service.api_status(run), created=created, links=links(run.id)
        )

    @app.get("/runs/{run_id}", response_model=RunView)
    def get_run(run_id: str) -> RunView:
        if hub is not None and hub.owns(run_id):
            return hub.view(run_id)  # a replayed fixture has no trace
        view = service.view(load(run_id))
        return view.model_copy(update={"trace_url": cfg.trace_url(view.run_id)})

    @app.post(
        "/runs/{run_id}/cancel", response_model=CancelResponse, dependencies=[Depends(writable)]
    )
    def cancel_run(run_id: str) -> CancelResponse:
        if hub is not None and hub.owns(run_id):
            return hub.cancel(run_id)
        run = load(run_id)
        return CancelResponse(run_id=run.id, status=service.cancel(run))

    @app.post(
        "/runs/{run_id}/answer",
        status_code=202,
        response_model=CancelResponse,
        dependencies=[Depends(writable)],
    )
    def answer_run(run_id: str, body: AnswerRequest) -> CancelResponse:
        if hub is not None and hub.owns(run_id):
            return hub.answer(run_id, body.answer)
        run = load(run_id)
        try:
            service.answer(run, body.answer)
        except ConflictError as exc:
            raise ApiError(409, "not_waiting_for_answer", str(exc)) from exc
        return CancelResponse(run_id=run.id, status="running")

    @app.post(
        "/runs/{run_id}/resume",
        status_code=202,
        response_model=CancelResponse,
        dependencies=[Depends(writable)],
    )
    def resume_run(run_id: str) -> CancelResponse:
        run = load(run_id)
        try:
            service.resume(run)
        except ConflictError as exc:
            raise ApiError(409, "not_resumable", str(exc)) from exc
        return CancelResponse(run_id=run.id, status="running")

    # --- replay demo (DEMO_REPLAY_ONLY=1 only) ---
    if hub is not None:
        replay_hub = hub

        @app.get("/demo/runs")
        def demo_catalog() -> dict[str, object]:
            return replay_hub.catalog()

        @app.post("/demo/runs", status_code=202, response_model=ReplayAccepted)
        def demo_start(body: CreateReplayRequest, request: Request) -> ReplayAccepted:
            if (retry := limiter.hit(client_key(request))) is not None:
                raise ApiError(
                    429,
                    "rate_limited",
                    "too many replays started; retry later",
                    headers={"Retry-After": str(max(int(retry) + 1, 1))},
                )
            return replay_hub.create(body.fixture_id, body.speed, client_key(request))

        @app.post("/demo/runs/{run_id}/pause")
        def demo_pause(run_id: str) -> dict[str, object]:
            return replay_hub.set_paused(run_id, True)

        @app.post("/demo/runs/{run_id}/resume")
        def demo_resume(run_id: str) -> dict[str, object]:
            return replay_hub.set_paused(run_id, False)

    # --- events ---
    @app.get("/runs/{run_id}/events", response_model=None)
    def run_events(
        run_id: str,
        request: Request,
        after: Annotated[int | None, Query(ge=0)] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> EventsPage | StreamingResponse:
        replayed = hub is not None and hub.owns(run_id)
        run = hub.find(run_id) if replayed and hub is not None else load(run_id)
        if after is not None:  # JSON polling variant
            if replayed and hub is not None:
                return hub.events_page(run.id, after, limit)
            return service.events_page(run.id, after, limit)
        cursor = 0
        if last_event_id:
            # ASCII digits only (str.isdigit also accepts "²"), and bounded: int() of a very long
            # digit string raises, which would be a 500.
            if not (
                last_event_id.isascii() and last_event_id.isdigit() and len(last_event_id) <= 18
            ):
                raise ApiError(400, "invalid_last_event_id", "Last-Event-ID must be an event seq")
            cursor = int(last_event_id)
        slot = slots.acquire(client_key(request))
        if slot is None:
            raise ApiError(
                429,
                "too_many_streams",
                "too many open event streams; close one or retry later",
                headers={"Retry-After": str(cfg.sse_retry_after_s)},
            )
        body = hub.sse(run.id, cursor) if replayed and hub is not None else _sse(run.id, cursor)
        # `guard` releases the slot when the body ends or is cancelled; the background task is the
        # backstop for a body that was never iterated (release is idempotent).
        return StreamingResponse(
            guard(body, slot),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            background=BackgroundTask(slot.release),
        )

    def _poll_once(run_id: str, cursor: int) -> tuple[str, bool, list[str], int]:
        """One blocking read (database): frames after `cursor`, in a worker thread."""
        run = service.deps.runs.get_run(run_id)
        status, stopped = service.stopped(run)  # status before events: nothing is missed
        frames: list[str] = []
        for e in service.events_after(run_id, cursor):
            data = service.event_view(e).model_dump_json()
            frames.append(f"id: {e.seq}\nevent: run_event\ndata: {data}\n\n")
            cursor = e.seq
        return status, stopped, frames, cursor

    async def _sse(run_id: str, cursor: int) -> AsyncIterator[str]:
        # Async so a disconnect cancels it at an await (a sync generator keeps a pool thread
        # until the next poll and is only closed when garbage collected).
        started = last_write = time.monotonic()
        yield "retry: 3000\n\n"
        while True:
            status, stopped, frames, cursor = await anyio.to_thread.run_sync(
                _poll_once, run_id, cursor
            )
            if frames:
                yield "".join(frames)
            now = time.monotonic()
            if frames:
                last_write = now
            if stopped or now - started >= cfg.sse_max_s:
                reason = status if stopped else "timeout"
                end = json.dumps({"status": status, "reason": reason, "last_seq": cursor})
                yield f"event: end\ndata: {end}\n\n"
                return
            if now - last_write >= cfg.sse_heartbeat_s:
                yield ": heartbeat\n\n"
                last_write = now
            await anyio.sleep(cfg.sse_poll_s)

    # --- agents ---
    @app.get("/runs/{run_id}/agents", response_model=AgentList)
    def list_agents(run_id: str) -> AgentList:
        if hub is not None and hub.owns(run_id):
            return hub.agents(run_id)
        return service.agents(load(run_id).id)

    @app.get("/runs/{run_id}/usage", response_model=UsageSummary)
    def run_usage(run_id: str) -> UsageSummary:
        return service.usage(load(run_id).id)

    # --- artifacts ---
    @app.get("/runs/{run_id}/artifacts", response_model=ArtifactList)
    def list_artifacts(run_id: str) -> ArtifactList:
        if hub is not None and hub.owns(run_id):
            return hub.list_artifacts(run_id)
        return service.list_artifacts(load(run_id).id)

    @app.get("/runs/{run_id}/artifacts/{artifact_id}", response_model=ArtifactDetail)
    def get_artifact(
        run_id: str,
        artifact_id: str,
        limit: Annotated[int | None, Query(ge=1)] = None,
    ) -> ArtifactDetail:
        if hub is not None and hub.owns(run_id):
            if not _ARTIFACT_ID.fullmatch(artifact_id):
                raise ApiError(404, "artifact_not_found", "no such artifact in this run")
            return hub.artifact_detail(run_id, artifact_id, limit)
        run = load(run_id)
        if not _ARTIFACT_ID.fullmatch(artifact_id) or not service.owns_artifact(
            run.id, artifact_id
        ):
            raise ApiError(404, "artifact_not_found", "no such artifact in this run")
        rows = min(limit or cfg.artifact_preview_rows, cfg.artifact_preview_max_rows)
        try:
            return service.artifact_detail(run.id, artifact_id, rows)
        except (OSError, ValueError, KeyError) as exc:
            raise ApiError(404, "artifact_not_found", "artifact data is not available") from exc

    install_memory_routes(app, memory, cfg)  # /memory review API (docs/api.md)
    mount_web(app)  # last: the static console at `/` must not shadow any API route
    return app
