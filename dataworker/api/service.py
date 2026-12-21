"""Run orchestration behind the HTTP layer: background execution, status, events, artifacts.

Everything external arrives through `ApiDeps`, so the service runs offline with fakes. Run state
that must survive a restart lives in the run store and the event log; the in-process caches
(`Pipeline` objects, last results) only avoid rebuilding a graph and are safe to lose.
"""

from __future__ import annotations

import logging
import math
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.exc import NoResultFound

from dataworker.agents import AgentRunRepository
from dataworker.api.agent_tree import agent_views
from dataworker.api.errors import clip
from dataworker.api.models import (
    AgentList,
    ApiStatus,
    ArtifactDetail,
    ArtifactList,
    ArtifactPreview,
    ArtifactSummary,
    BudgetsUsed,
    EventsPage,
    EventView,
    RunOptions,
    RunView,
    TierUsageView,
    UsageSummary,
)
from dataworker.api.ratelimit import RateLimiter
from dataworker.api.replay import ReplayHub
from dataworker.datasources import DataSourceRegistry
from dataworker.db.models import AnalysisRun, EventType, RunStatus
from dataworker.events import EventRecord, EventSink, default_redact
from dataworker.execution import ArtifactStore
from dataworker.llm import PriceTable, UsageRow, summarize_by_tier, total_cost
from dataworker.pipeline import Pipeline, PipelineResult
from dataworker.runs import RunManager, derive_run_id

log = logging.getLogger(__name__)

Runner = Callable[[Callable[[], None]], None]
PipelineFactory = Callable[[str, RunOptions], Pipeline]

FINISHED = frozenset(
    {RunStatus.SUCCEEDED, RunStatus.CANCELLED, RunStatus.FAILED, RunStatus.PARTIAL}
)
MAX_CELL_CHARS = 200
CACHE_SIZE = 64


class ThreadRunner:
    """Runs jobs on a small thread pool; a run keeps going when the HTTP client disconnects."""

    def __init__(self, max_workers: int = 4) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dw-run")

    def __call__(self, job: Callable[[], None]) -> None:
        self._pool.submit(job)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class ApiDeps:
    pipeline_factory: PipelineFactory  # (run_id, options) -> a built pipeline
    runs: RunManager  # run rows: start, cancel, resume, answer
    sink: EventSink  # event reader (and the sink the pipelines write to)
    artifacts: ArtifactStore
    rate_limiter: RateLimiter | None = None  # default: in-memory, from settings
    runner: Runner | None = None  # default: `ThreadRunner`; tests pass a synchronous one
    replay: ReplayHub | None = None  # replay-only demo; default: built from settings
    agents: AgentRunRepository | None = None  # agent_run tree for GET /runs/{id}/agents
    datasources: DataSourceRegistry | None = None  # uploaded files; None = feature off
    prices: PriceTable | None = None  # LLM prices for GET /runs/{id}/usage; default: built-in
    on_shutdown: Callable[[], None] | None = field(default=None, repr=False)


class ConflictError(Exception):
    pass


class RunService:
    def __init__(self, deps: ApiDeps, runner: Runner) -> None:
        self.deps = deps
        self._runner = runner
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._pipelines: OrderedDict[str, Pipeline] = OrderedDict()
        self._results: OrderedDict[str, PipelineResult] = OrderedDict()

    # --- lookup ---------------------------------------------------------------------------
    def find(self, run_id: str) -> AnalysisRun | None:
        try:
            return self.deps.runs.get_run(run_id)
        except (NoResultFound, LookupError):
            return None

    def events_after(self, run_id: str, after: int = 0) -> list[EventRecord]:
        return [e for e in self.deps.sink.list_events(run_id) if e.seq > after]

    def _cached(self, run_id: str) -> Pipeline | None:
        with self._lock:
            return self._pipelines.get(run_id)

    def _pipeline(self, run_id: str, options: RunOptions) -> Pipeline:
        with self._lock:
            pipe = self._pipelines.get(run_id)
            if pipe is not None:
                self._pipelines.move_to_end(run_id)
                return pipe
        pipe = self.deps.pipeline_factory(run_id, options)
        with self._lock:
            self._pipelines[run_id] = pipe
            while len(self._pipelines) > CACHE_SIZE:
                self._pipelines.popitem(last=False)
        return pipe

    def _options_of(self, run: AnalysisRun) -> RunOptions:
        params = (run.config or {}).get("params") or {}
        try:
            return RunOptions.model_validate(params)
        except ValueError:
            return RunOptions()

    # --- status ---------------------------------------------------------------------------
    def is_active(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._active

    def is_paused(self, run: AnalysisRun, events: list[EventRecord] | None = None) -> bool:
        """Waiting for a clarification answer. Only a run that is not executing can be paused."""
        if run.status is not RunStatus.RUNNING or self.is_active(run.id):
            return False
        pipe = self._cached(run.id)
        if pipe is not None:
            try:
                return self.deps.runs.is_paused(run.id, pipe.graph)
            except Exception:
                log.exception("pause check failed for %s", run.id)
        kinds = [
            e.payload.get("kind")
            for e in (events if events is not None else self.events_after(run.id))
            if e.node == "clarify" and e.event_type is EventType.CHECKPOINT
        ]
        asked = "clarification_asked"
        resolved = {"clarification_resolved", "clarification_assumed"}
        return asked in kinds and not (resolved & set(kinds[kinds.index(asked) :]))

    def api_status(self, run: AnalysisRun, events: list[EventRecord] | None = None) -> ApiStatus:
        if self.is_paused(run, events):
            return "paused"
        return run.status.value  # type: ignore[return-value]

    @staticmethod
    def _budgets(events: list[EventRecord], state: Any | None) -> BudgetsUsed | None:
        """Budgets used: the persisted events (survive a restart) merged with the graph state.

        Each counter is the larger of the two, so it never drops after a restart or while a
        resumed run's checkpoint catches up. `None` only for a run with no events at all.
        """
        if not events and state is None:
            return None
        tokens = sum(
            (e.input_tokens or 0) + (e.output_tokens or 0)
            for e in events
            if e.event_type is EventType.LLM_CALL
        )
        steps = sum(1 for e in events if e.event_type is EventType.NODE_START)
        elapsed = (events[-1].ts - events[0].ts).total_seconds() if events else 0.0
        return BudgetsUsed(
            steps=max(steps, getattr(state, "steps", 0)),
            tokens=max(tokens, getattr(state, "tokens", 0)),
            elapsed_s=max(elapsed, getattr(state, "elapsed_s", 0.0)),
            retries_total=getattr(state, "retries_total", 0),
        )

    def view(self, run: AnalysisRun) -> RunView:
        events = self.events_after(run.id)
        status = self.api_status(run, events)
        pipe = self._cached(run.id)
        report = report_kind = None
        state_budget = None
        if pipe is not None:
            try:
                state = pipe.state()
                state_budget = state.budget
                report, report_kind = state.report, state.report_kind
            except Exception:
                log.debug("no graph state for %s", run.id, exc_info=True)
        budgets = self._budgets(events, state_budget)
        if report is None and run.status in FINISHED:
            for e in reversed(events):
                if e.payload.get("kind") == "final_report":
                    report = str(e.payload.get("markdown") or "") or None
                    report_kind = e.payload.get("report_kind")
                    break
        phases = [e.node for e in events if e.event_type is EventType.NODE_START and e.node]
        return RunView(
            run_id=run.id,
            objective=run.objective,
            status=status,
            phase=phases[-1] if phases else None,
            budgets_used=budgets,
            created_at=run.created_at,
            started_at=run.started_at,
            finished_at=run.finished_at,
            last_seq=events[-1].seq if events else 0,
            question=self._question(run.id, status, events),
            report=default_redact(report),
            report_kind=report_kind,
            error=clip(default_redact(run.error), 500) if run.error else None,
            artifact_count=len(self._artifact_ids(events)),
        )

    def _question(self, run_id: str, status: ApiStatus, events: list[EventRecord]) -> str | None:
        if status != "paused":
            return None
        with self._lock:
            last = self._results.get(run_id)
        if last is not None and last.question:
            return last.question
        pipe = self._cached(run_id)
        if pipe is not None:
            q = getattr(pipe.state(), "clarification_question", None)
            if q:
                return str(q)
        for e in reversed(events):
            if e.payload.get("kind") == "clarification_asked":
                qs = e.payload.get("questions") or []
                return "\n".join(str(q.get("text", "")) for q in qs if isinstance(q, dict)) or None
        return None

    # --- start / cancel / answer / resume -------------------------------------------------
    def start(
        self, objective: str, options: RunOptions, idempotency_key: str | None
    ) -> tuple[AnalysisRun, bool]:
        params = options.model_dump(exclude_none=True)
        run_id = derive_run_id(objective, params, idempotency_key or uuid.uuid4().hex)
        run, created = self.deps.runs.start_run(objective, params=params, run_id=run_id)
        if created:
            self._submit(run_id, lambda: self._execute_start(run_id, objective, options, params))
        return run, created

    def cancel(self, run: AnalysisRun) -> ApiStatus:
        status = self.deps.runs.request_cancel(run.id)
        if status is RunStatus.CANCELLING and not self.is_active(run.id):
            # Paused (or orphaned): no node boundary will ever see the flag, so finish it here.
            try:
                pipe = self._pipeline(run.id, self._options_of(run))
                self.deps.runs.run_graph(run.id, pipe.graph)
            except Exception:
                log.exception("could not finish cancel for %s", run.id)
        return self.api_status(self.deps.runs.get_run(run.id))

    def answer(self, run: AnalysisRun, text: str) -> None:
        if self.is_active(run.id):
            raise ConflictError("the run is executing; it is not waiting for an answer")
        if not self.is_paused(run):
            raise ConflictError("the run is not waiting for an answer")
        options = self._options_of(run)
        self._submit(run.id, lambda: self._execute_answer(run.id, options, text))

    def resume(self, run: AnalysisRun) -> None:
        if self.is_active(run.id):
            raise ConflictError("the run is already executing")
        if run.status not in (RunStatus.FAILED, RunStatus.PARTIAL, RunStatus.RUNNING):
            raise ConflictError(f"a {run.status.value} run cannot be resumed")
        if self.is_paused(run):
            raise ConflictError("the run is waiting for an answer; POST /runs/{id}/answer")
        options = self._options_of(run)
        self._submit(run.id, lambda: self._execute_resume(run.id, options))

    # --- background jobs ------------------------------------------------------------------
    def _submit(self, run_id: str, job: Callable[[], None]) -> None:
        with self._lock:
            if run_id in self._active:
                raise ConflictError("the run is already executing")
            self._active.add(run_id)

        def wrapped() -> None:
            try:
                job()
            except Exception as exc:
                log.exception("run %s failed", run_id)
                self._fail_if_unfinished(run_id, exc)
            finally:
                with self._lock:
                    self._active.discard(run_id)

        self._runner(wrapped)

    def _fail_if_unfinished(self, run_id: str, exc: Exception) -> None:
        run = self.find(run_id)
        if run is not None and run.status in (RunStatus.PENDING, RunStatus.RUNNING):
            # run_graph already records failures of the graph; this covers setup errors.
            self.deps.runs._mark(  # pyright: ignore[reportPrivateUsage]
                run_id, RunStatus.FAILED, error=f"{type(exc).__name__}: {exc}"
            )

    def _remember(self, result: PipelineResult) -> None:
        with self._lock:
            self._results[result.run_id] = result
            while len(self._results) > CACHE_SIZE * 4:
                self._results.popitem(last=False)

    def _execute_start(
        self, run_id: str, objective: str, options: RunOptions, params: dict[str, Any]
    ) -> None:
        pipe = self._pipeline(run_id, options)
        self._remember(pipe.run(objective, manager=self.deps.runs, params=params))

    def _execute_answer(self, run_id: str, options: RunOptions, text: str) -> None:
        pipe = self._pipeline(run_id, options)
        self._remember(pipe.answer(text, manager=self.deps.runs))

    def _execute_resume(self, run_id: str, options: RunOptions) -> None:
        pipe = self._pipeline(run_id, options)
        self.deps.runs.resume_run(run_id, pipe.graph)

    # --- events ---------------------------------------------------------------------------
    @staticmethod
    def event_view(e: EventRecord) -> EventView:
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

    def stopped(self, run: AnalysisRun) -> tuple[ApiStatus, bool]:
        """(status, no more events until someone acts): finished, or paused for an answer."""
        status = self.api_status(run)
        return status, run.status in FINISHED or status == "paused"

    def events_page(self, run_id: str, after: int, limit: int) -> EventsPage:
        run = self.deps.runs.get_run(run_id)
        status, stopped = self.stopped(run)  # status first: events read after it are complete
        rows = self.events_after(run_id, after)
        page = rows[:limit]
        return EventsPage(
            run_id=run_id,
            status=status,
            events=[self.event_view(e) for e in page],
            next_after=page[-1].seq if page else after,
            done=stopped and len(rows) <= limit,
        )

    # --- usage ----------------------------------------------------------------------------
    def usage(self, run_id: str) -> UsageSummary:
        """Tokens and cost per model tier, from the run's persisted `llm_call` events."""
        rows = [
            UsageRow(
                e.node or "",
                (e.payload or {}).get("model"),
                e.input_tokens or 0,
                e.output_tokens or 0,
            )
            for e in self.deps.sink.list_events(run_id)
            if e.event_type is EventType.LLM_CALL
        ]
        by_tier = summarize_by_tier(rows, self.deps.prices)
        return UsageSummary(
            run_id=run_id,
            tiers=[
                TierUsageView(
                    tier=t,
                    calls=u.calls,
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    cost_usd=u.cost_usd,
                    models=list(u.models),
                )
                for t, u in sorted(by_tier.items())
            ],
            total_tokens=sum(u.total_tokens for u in by_tier.values()),
            total_cost_usd=total_cost(by_tier),
        )

    # --- agents ---------------------------------------------------------------------------
    def agents(self, run_id: str) -> AgentList:
        """The agent tree from the repository; `[]` without one (the default single-agent run)."""
        repo = self.deps.agents
        if repo is None:
            return AgentList(run_id=run_id, agents=[])
        try:
            return AgentList(run_id=run_id, agents=agent_views(repo.tree(run_id)))
        except Exception:
            log.exception("could not read the agent tree of %s", run_id)
            return AgentList(run_id=run_id, agents=[])

    # --- artifacts ------------------------------------------------------------------------
    @staticmethod
    def _artifact_ids(events: list[EventRecord]) -> list[str]:
        seen: dict[str, None] = {}
        for e in events:
            p = e.payload
            if e.event_type is not EventType.TOOL_RESULT or p.get("status", "ok") != "ok":
                continue
            # the tool gateway records `artifact_ids`; older events carry one `artifact_id`
            ids = [p.get("artifact_id"), *(p.get("artifact_ids") or [])]
            for aid in ids:
                if isinstance(aid, str):
                    seen.setdefault(aid)
        return list(seen)

    def owns_artifact(self, run_id: str, artifact_id: str) -> bool:
        return artifact_id in self._artifact_ids(self.events_after(run_id))

    def list_artifacts(self, run_id: str) -> ArtifactList:
        out: list[ArtifactSummary] = []
        for aid in self._artifact_ids(self.events_after(run_id)):
            try:
                prov = self.deps.artifacts.read_provenance(aid)
                out.append(
                    ArtifactSummary(
                        artifact_id=aid,
                        row_count=prov.row_count,
                        truncated=prov.truncated,
                        tables=prov.tables,
                    )
                )
            except Exception:
                out.append(ArtifactSummary(artifact_id=aid))
        return ArtifactList(run_id=run_id, artifacts=out)

    def artifact_detail(self, run_id: str, artifact_id: str, limit: int) -> ArtifactDetail:
        store = self.deps.artifacts
        prov = store.read_provenance(artifact_id)
        frame = store.read_table(artifact_id)
        head = frame.head(limit)
        cols = list(head.columns)
        rows: list[list[Any]] = []
        for raw in head.rows():
            masked = default_redact({c: _cell(v) for c, v in zip(cols, raw, strict=True)})
            rows.append([masked[c] for c in cols])
        return ArtifactDetail(
            artifact_id=artifact_id,
            run_id=run_id,
            row_count=prov.row_count,
            truncated=prov.truncated,
            sql=str(default_redact(prov.normalized_sql)),
            tables=prov.tables,
            elapsed_ms=prov.elapsed_ms,
            preview=ArtifactPreview(
                columns=cols,
                rows=rows,
                preview_rows=len(rows),
                preview_truncated=frame.height > len(rows),
            ),
        )


def _cell(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, bool | int | float):
        return v
    s = str(v)
    return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 3] + "..."
