"""Parallel investigators for the Execute phase (ADA-183, ADA-187). See docs/orchestrator-fanout.md.

`FanOut.execute` is an ordinary `OrchestratorNodes.execute` node (`GraphState -> NodeResult`):

  1. read the plan's ready, independent steps (`next_ready_steps`), in waves
  2. carve a sub-budget per investigator from what is left of the run budget, keeping a reserve
     for verify / report, with a hard per-agent cap (`carve_sub_budgets`, pure)
  3. build one `InvestigatorBrief` per step and one `agent_run` row (role investigator, parent =
     the orchestrator's agent run)
  4. run them on a bounded thread pool (`max_parallel`); the node thread polls the run's cancel
     signal and per-investigator timeouts and settles each agent run as it finishes
  5. collect: merge findings into the run ledger in step-id order, mark steps done/failed, charge
     tokens to the run budget through `NodeResult.tokens_used`

Why a thread pool and not LangGraph `Send`: the node contract returns a closed `NodeResult` and
the graph's `budget` channel has no reducer (a `Send` map would need parallel writers on it, the
single-writer rule the graph relies on). A pool inside the node keeps `graph.py` untouched, keeps
GraphState to ids, and gives one place for the timeout / cancel / budget logic. Each investigator
is still the unchanged W3 subgraph run through `run_with_brief`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Protocol

from dataworker.agents import (
    AgentBudget,
    AgentRunRepository,
    AgentUsage,
    InvestigatorBrief,
    agent_run_id,
    finish_from_result,
    run_with_brief,
)
from dataworker.agents.models import TERMINAL
from dataworker.db.models import AgentRole, AgentStatus, EventType
from dataworker.events import RunCancelled, agent_scope
from dataworker.events.sink import EventSink
from dataworker.investigator.execute_node import to_node_result
from dataworker.investigator.graph import Investigator
from dataworker.investigator.ledger import FindingsLedger, InMemoryFindingsLedger
from dataworker.investigator.pg_ledger import StepScopedLedger
from dataworker.investigator.state import InvestigatorConfig, InvestigatorResult
from dataworker.orchestrator.budget import BudgetConfig, BudgetUsage
from dataworker.orchestrator.nodes import Node, OrchestratorNodes
from dataworker.orchestrator.state import FindingRef, GraphState, NodeResult, Verdict
from dataworker.planning.models import PlanStep, PlanTree, StepStatus, next_ready_steps
from dataworker.planning.replan import (
    ReplanChoice,
    ReplanDecision,
    ReplanPolicy,
    StepFailure,
    count_replans,
    emit_replan_verdict,
    evaluate_replan,
)
from dataworker.planning.repository import PlanRepository
from dataworker.repair.classify import FailureClass
from dataworker.repair.loop import RepairOutcome
from dataworker.text2sql.linking import SchemaSlice

NODE = "execute"
EVENT_FAN_OUT_STARTED = "fan_out_started"
EVENT_INVESTIGATOR_STARTED = "investigator_started"
EVENT_INVESTIGATOR_FINISHED = "investigator_finished"
EVENT_COLLECTED = "fan_out_collected"
ORCHESTRATOR_KEY = "orchestrator"
MAX_WAVE_SLOTS = 30  # invocation numbers: base + wave * 30 + index, so waves * 30 < 1000
_MAX_WAVES = 30
_ATTEMPTS = 10  # agent-run keys tried when earlier rows of the same slot are already finished
_MAX_ERRORS = 50
_MAX_ARTIFACTS = 20


# -- configuration and budget carving (pure) ------------------------------------------------
@dataclass(frozen=True)
class FanOutConfig:
    max_parallel: int = 3  # investigators running at once
    max_investigators: int = 6  # launched per wave (ready steps beyond it wait for the next wave)
    max_waves: int = 4  # a wave is the ready steps; later waves run steps unlocked by earlier ones
    timeout_s: float = 120.0  # per investigator, measured from when it starts running
    reserve_fraction: float = 0.25  # of the remaining run budget, kept for verify / report
    per_agent_max_tokens: int = 60_000  # hard cap per investigator, whatever the run has left
    per_agent_max_steps: int = 12  # hard cap on model calls per investigator
    min_agent_tokens: int = 2_000  # below this an investigator cannot do useful work: do not start
    poll_interval_s: float = 0.05
    stop_grace_s: float = 5.0  # how long a stopped (timed out / cancelled) agent may take to exit

    def __post_init__(self) -> None:
        if self.max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
        if not 1 <= self.max_investigators <= MAX_WAVE_SLOTS:
            raise ValueError(f"max_investigators must be 1..{MAX_WAVE_SLOTS}")
        if not 1 <= self.max_waves <= _MAX_WAVES:
            raise ValueError(f"max_waves must be 1..{_MAX_WAVES}")
        if not 0.0 <= self.reserve_fraction < 1.0:
            raise ValueError("reserve_fraction must be in [0, 1)")
        if self.timeout_s <= 0 or self.min_agent_tokens < 1 or self.poll_interval_s <= 0:
            raise ValueError("timeout_s, min_agent_tokens and poll_interval_s must be positive")


@dataclass(frozen=True)
class SubBudgets:
    """How many investigators may start and what each gets. `launch == 0`: nothing may start."""

    launch: int
    per_agent: AgentBudget = field(default_factory=AgentBudget)
    timeout_s: float = 0.0
    note: str | None = None


def carve_sub_budgets(
    ready: int, config: FanOutConfig, budgets: BudgetConfig, usage: BudgetUsage
) -> SubBudgets:
    """Split what is left of the run budget over the investigators about to start.

    `reserve_fraction` of the remaining tokens and seconds is never handed out (verify / report
    still need it). The rest is shared equally, capped per agent; when it cannot give every ready
    step `min_agent_tokens`, fewer start and the others wait. The sum of sub-budgets never
    exceeds the spendable part, so parallel agents cannot overspend the run in aggregate.
    """
    spendable = int(max(0, budgets.max_tokens - usage.tokens) * (1.0 - config.reserve_fraction))
    seconds = max(0.0, budgets.max_seconds - usage.elapsed_s) * (1.0 - config.reserve_fraction)
    if ready <= 0:
        return SubBudgets(0)
    if spendable < config.min_agent_tokens:
        return SubBudgets(0, note=f"token budget too low for investigators ({spendable} spendable)")
    if seconds <= 0:
        return SubBudgets(0, note="time budget used up")
    launch = min(ready, config.max_investigators, spendable // config.min_agent_tokens)
    per_tokens = min(config.per_agent_max_tokens, spendable // launch)
    return SubBudgets(
        launch=launch,
        per_agent=AgentBudget(max_tokens=per_tokens, max_steps=config.per_agent_max_steps),
        timeout_s=min(config.timeout_s, seconds),
        note=f"{ready - launch} ready step(s) deferred" if launch < ready else None,
    )


# -- brief ----------------------------------------------------------------------------------
BriefBuilder = Callable[[PlanStep, PlanTree, str, AgentBudget], InvestigatorBrief]


def default_brief(
    step: PlanStep, tree: PlanTree, objective: str, budget: AgentBudget
) -> InvestigatorBrief:
    """The step as an investigator brief: the step is the question, its hypothesis the thing to
    test. Callers add schema slices and metric definitions with their own `BriefBuilder`."""
    hyp = tree.hypothesis(step.hypothesis_id)
    question = f"{step.description}\n(Overall objective: {objective})"[:600]
    extra: dict[str, Any] = {}
    if step.expected_evidence:
        extra["expected_output"] = (
            f"Evidence wanted: {step.expected_evidence}. Record each conclusion with "
            "record_finding (claim, evidence artifact ids, caveat, confidence), then reply "
            "with a short final answer."
        )[:400]
    return InvestigatorBrief(
        question=question,
        hypothesis=hyp.statement,
        hypothesis_id=hyp.id,
        plan_step_ids=[step.id],
        budget=budget,
        **extra,
    )


# -- investigator runner --------------------------------------------------------------------
class AgentContext:
    """What a runner gets besides the brief. `stop` is set on timeout and on run cancellation;
    a runner must poll it (or `check()`) so its thread can exit."""

    def __init__(
        self,
        *,
        run_id: str,
        agent_run_id: str,
        invocation: int,
        ledger: FindingsLedger,
        run_ledger: FindingsLedger,
        stop: threading.Event,
    ) -> None:
        self.run_id = run_id
        self.agent_run_id = agent_run_id
        self.invocation = invocation
        self.ledger = ledger  # private scratch ledger: record findings here
        self.run_ledger = run_ledger  # the run's ledger, for "findings so far" (read only)
        self.stop = stop

    def should_stop(self) -> bool:
        return self.stop.is_set()

    def check(self) -> None:
        if self.stop.is_set():
            raise RunCancelled(self.run_id)


class InvestigatorRunner(Protocol):
    def __call__(self, brief: InvestigatorBrief, ctx: AgentContext, /) -> InvestigatorResult: ...


InvestigatorFactory = Callable[
    [InvestigatorConfig, Callable[[str], bool], FindingsLedger], Investigator
]


def make_investigator_runner(
    factory: InvestigatorFactory, *, schema: SchemaSlice | None = None
) -> InvestigatorRunner:
    """The production runner: build an investigator capped to the brief's sub-budget (with the
    agent's stop signal as its cancel check and its private ledger behind `record_finding`),
    then `run_with_brief`."""

    def run(brief: InvestigatorBrief, ctx: AgentContext, /) -> InvestigatorResult:
        investigator = factory(
            brief.investigator_config(), lambda _run_id: ctx.should_stop(), ctx.ledger
        )
        return run_with_brief(
            investigator,
            brief,
            run_id=ctx.run_id,
            ledger=ctx.run_ledger,
            schema=schema,
            invocation=ctx.invocation,
            agent_run_id=ctx.agent_run_id,
        )

    return run


# -- internals ------------------------------------------------------------------------------
@dataclass
class _Ticket:
    step: PlanStep
    agent_id: str
    brief: InvestigatorBrief
    invocation: int
    ctx: AgentContext
    started_at: float | None = None
    timed_out: bool = False
    stop_requested_at: float | None = None
    step_running: bool = False


@dataclass
class _Done:
    started: bool
    result: InvestigatorResult | None = None
    error: str | None = None


@dataclass
class _Settled:
    ticket: _Ticket
    status: AgentStatus
    result: InvestigatorResult | None = None
    error: str | None = None
    fail_class: FailureClass = FailureClass.SEMANTIC


@dataclass
class _Acc:
    """What the waves of one Execute pass have produced so far."""

    findings: list[FindingRef] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    statuses: dict[str, str] = field(default_factory=dict)
    tokens: int = 0
    steps: int = 0


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class FanOut:
    """One per run (the node contract carries no run id). Build with the run's plan repository,
    agent-run repository and findings ledger; wire with `nodes(base)`."""

    def __init__(
        self,
        *,
        run_id: str,
        plans: PlanRepository,
        agents: AgentRunRepository,
        ledger: FindingsLedger,
        runner: InvestigatorRunner,
        budgets: BudgetConfig | None = None,
        config: FanOutConfig | None = None,
        sink: EventSink | None = None,
        cancel_check: Callable[[str], bool] | None = None,
        brief_builder: BriefBuilder = default_brief,
        replan_policy: ReplanPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_id = run_id
        self.plans = plans
        self.agents = agents
        self.ledger = ledger
        self.runner = runner
        self.budgets = budgets or BudgetConfig()
        self.config = config or FanOutConfig()
        self.sink = sink
        self.cancel_check = cancel_check
        self.brief_builder = brief_builder
        self.replan_policy = replan_policy or ReplanPolicy()
        self._clock = clock
        self._decision: ReplanDecision | None = None
        self._cancelled_flag = False
        self._fail_class: dict[str, FailureClass] = {}
        self.orchestrator_id = agent_run_id(run_id, None, ORCHESTRATOR_KEY)

    # -- wiring ---------------------------------------------------------------------------
    def nodes(self, base: OrchestratorNodes) -> OrchestratorNodes:
        """`base` with Execute replaced by the fan-out and Verify wrapped for replanning."""
        return dataclasses.replace(base, execute=self.execute, verify=self.wrap_verify(base.verify))

    def replan_decision(self, state: GraphState) -> ReplanDecision | None:
        """For `make_plan_node(replan_provider=...)`: the reason fan-out found for the replan."""
        decision, self._decision = self._decision, None
        return decision

    def finish_orchestrator(self, status: AgentStatus = AgentStatus.SUCCEEDED) -> None:
        """Close the orchestrator's own agent run (call once the run is over)."""
        row = self.agents.get(self.orchestrator_id)
        if row is not None and row.status not in TERMINAL:
            self.agents.finish(self.orchestrator_id, status)

    # -- events ---------------------------------------------------------------------------
    def _emit(
        self, kind: str, payload: dict[str, Any], key: str, agent_id: str | None = None
    ) -> None:
        if self.sink is None:
            return
        with contextlib.suppress(Exception):
            self.sink.emit(
                self.run_id,
                EventType.TOOL_RESULT,
                node=NODE,
                payload={"kind": kind, **payload},
                idempotency_key=key,
                agent_run_id=agent_id or self.orchestrator_id,
            )

    def _cancelled(self) -> bool:
        return self.cancel_check is not None and self.cancel_check(self.run_id)

    # -- execute --------------------------------------------------------------------------
    def execute(self, state: GraphState, /) -> NodeResult:
        tree = self.plans.get_current(self.run_id)
        if tree is None:
            return NodeResult(errors=["execute: there is no plan"])
        self._cancelled_flag = False
        if self._cancelled():
            self._cancel_run()
        tree = self._recover_interrupted(tree)
        self.agents.create(
            self.run_id, AgentRole.ORCHESTRATOR, id=self.orchestrator_id, brief={"role": "root"}
        )
        self.agents.start(self.orchestrator_id)

        base = state.budget.steps * 1000
        usage = state.budget
        t_node = self._clock()
        attempted: set[str] = set()
        acc = _Acc()
        self._adopt_stored_steps(tree, state, acc)
        for wave in range(self.config.max_waves):
            tree = self.plans.get_current(self.run_id) or tree
            ready = [s for s in next_ready_steps(tree) if s.id not in attempted]
            if not ready:
                break
            spent = usage.model_copy(
                update={
                    "tokens": usage.tokens + acc.tokens,
                    "elapsed_s": usage.elapsed_s + (self._clock() - t_node),
                }
            )
            sub = carve_sub_budgets(len(ready), self.config, self.budgets, spent)
            if sub.note:
                acc.errors.append(f"fan-out: {sub.note}")
            if sub.launch == 0:
                break
            chosen = ready[: sub.launch]
            attempted.update(s.id for s in chosen)
            tickets = self._tickets(chosen, tree, state, sub, base, wave)
            self._emit(
                EVENT_FAN_OUT_STARTED,
                {
                    "wave": wave,
                    "step_ids": [t.step.id for t in tickets],
                    "agent_run_ids": [t.agent_id for t in tickets],
                    "max_parallel": self.config.max_parallel,
                    "sub_budget": sub.per_agent.model_dump(),
                    "timeout_s": round(sub.timeout_s, 3),
                    "deferred": len(ready) - len(chosen),
                },
                key=f"fanout:{base}:{wave}:started",
            )
            settled = self._run_wave(tickets, sub.timeout_s)
            self._collect(settled, acc)
            if self._cancelled_flag:
                break
        return self._finish(state, acc)

    def _recover_interrupted(self, tree: PlanTree) -> PlanTree:
        """A step left `running` by a crashed process would never be offered again. One whose
        findings are already in the ledger is finished (never re-run); the rest go back to pending.
        """
        stuck = [s for s in tree.steps if s.status is StepStatus.RUNNING]
        for s in stuck:
            refs = self._stored_refs(s.id)
            if refs:
                self._mark_done(s.id, refs)
                continue
            self.plans.update_step(
                self.run_id, s.id, StepStatus.FAILED, caveat="interrupted before it finished"
            )
            self.plans.update_step(self.run_id, s.id, StepStatus.PENDING)
        return (self.plans.get_current(self.run_id) or tree) if stuck else tree

    def _stored_refs(self, step_id: str) -> list[FindingRef]:
        """Findings a durable ledger holds for this step (none for the in-memory ledger)."""
        if not isinstance(self.ledger, StepScopedLedger):
            return []
        return [f.ref() for f in self.ledger.step_findings(self.run_id, step_id)]

    def _adopt_stored_steps(self, tree: PlanTree, state: GraphState, acc: _Acc) -> None:
        """Done steps whose findings never reached graph state (the node died before returning)
        report them now, so Verify sees them and the step is not run again."""
        known = {f.id for f in state.findings}
        for s in tree.steps:
            if s.status is not StepStatus.DONE:
                continue
            refs = [r for r in self._stored_refs(s.id) if r.id not in known]
            if not refs:
                continue
            acc.findings.extend(refs)
            if s.id not in state.done_step_ids and s.id not in acc.done:
                acc.done.append(s.id)

    def _tickets(
        self,
        steps: Sequence[PlanStep],
        tree: PlanTree,
        state: GraphState,
        sub: SubBudgets,
        base: int,
        wave: int,
    ) -> list[_Ticket]:
        tickets: list[_Ticket] = []
        for i, step in enumerate(steps):
            brief = self.brief_builder(step, tree, state.objective, sub.per_agent)
            invocation = base + wave * MAX_WAVE_SLOTS + i
            row = None
            for attempt in range(_ATTEMPTS):
                row = self.agents.create(
                    self.run_id,
                    AgentRole.INVESTIGATOR,
                    id=agent_run_id(
                        self.run_id, self.orchestrator_id, f"{step.id}:{invocation}:{attempt}"
                    ),
                    parent_agent_run_id=self.orchestrator_id,
                    brief=brief.to_record(),
                    budget=brief.budget,
                )
                if row.status not in TERMINAL:  # a finished row is history: use the next slot
                    break
            assert row is not None and row.status not in TERMINAL
            stop = threading.Event()
            ctx = AgentContext(
                run_id=self.run_id,
                agent_run_id=row.id,
                invocation=invocation,
                ledger=InMemoryFindingsLedger(),
                run_ledger=self.ledger,
                stop=stop,
            )
            tickets.append(_Ticket(step, row.id, brief, invocation, ctx))
        return tickets

    # -- one wave -------------------------------------------------------------------------
    def _work(self, t: _Ticket) -> _Done:
        """Runs on a pool thread. Never raises: the node thread classifies the outcome."""
        if t.ctx.stop.is_set():  # cancelled while queued
            return _Done(started=False)
        t.started_at = self._clock()
        try:
            with agent_scope(t.agent_id):
                self.agents.start(t.agent_id)
                self.plans.update_step(
                    self.run_id, t.step.id, StepStatus.RUNNING, assigned_to=t.agent_id
                )
                t.step_running = True
                self._emit(
                    EVENT_INVESTIGATOR_STARTED,
                    {
                        "step_id": t.step.id,
                        "agent_run_id": t.agent_id,
                        "invocation": t.invocation,
                        "budget": t.brief.budget.model_dump(),
                    },
                    key=f"fanout:{t.agent_id}:started",
                    agent_id=t.agent_id,
                )
                return _Done(started=True, result=self.runner(t.brief, t.ctx))
        except Exception as exc:
            return _Done(started=True, error=f"{type(exc).__name__}: {exc}")

    def _run_wave(self, tickets: list[_Ticket], timeout_s: float) -> list[_Settled]:
        pool = ThreadPoolExecutor(
            max_workers=self.config.max_parallel, thread_name_prefix=f"fanout-{self.run_id[:12]}"
        )
        futures: dict[Future[_Done], _Ticket] = {pool.submit(self._work, t): t for t in tickets}
        pending: set[Future[_Done]] = set(futures)
        settled: list[_Settled] = []
        abandoned = False
        try:
            while pending:
                done, pending = wait(
                    pending, timeout=self.config.poll_interval_s, return_when=FIRST_COMPLETED
                )
                for f in done:
                    settled.append(self._settle(futures[f], f.result()))
                if not self._cancelled_flag and self._cancelled():
                    self._cancelled_flag = True
                    for f in list(pending):
                        t = futures[f]
                        t.stop_requested_at = self._clock()
                        t.ctx.stop.set()
                        if f.cancel():  # never started
                            pending.discard(f)
                            settled.append(self._settle(t, _Done(started=False)))
                now = self._clock()
                for f in list(pending):
                    t = futures[f]
                    if (
                        t.started_at is not None
                        and not t.timed_out
                        and not t.ctx.stop.is_set()
                        and now - t.started_at > timeout_s
                    ):
                        t.timed_out = True
                        t.stop_requested_at = now
                        t.ctx.stop.set()
                    if (
                        t.stop_requested_at is not None
                        and now - t.stop_requested_at > self.config.stop_grace_s
                    ):  # does not honour stop: give up on the thread (documented limitation)
                        pending.discard(f)
                        abandoned = True
                        settled.append(self._settle(t, _Done(started=True), abandoned=True))
        finally:
            for f in pending:  # only reachable on an unexpected error in the loop above
                f.cancel()
                futures[f].ctx.stop.set()
            pool.shutdown(wait=not abandoned, cancel_futures=True)
        return settled

    def _settle(self, t: _Ticket, done: _Done, *, abandoned: bool = False) -> _Settled:
        """Finish the agent run and the step, emit the event. Runs on the node thread."""
        if t.timed_out:
            s = _Settled(
                t,
                AgentStatus.FAILED,
                error=f"timed out after {self.config.timeout_s:g}s"
                + (" (did not stop)" if abandoned else ""),
                fail_class=FailureClass.TIMEOUT_OR_COST,
            )
        elif self._cancelled_flag or (not done.started and t.ctx.stop.is_set()):
            s = _Settled(t, AgentStatus.CANCELLED, error="cancelled")
        elif done.error is not None or done.result is None:
            s = _Settled(t, AgentStatus.FAILED, error=done.error or "investigator returned nothing")
        else:
            s = _Settled(t, AgentStatus.SUCCEEDED, result=done.result)

        if s.result is not None:
            row = finish_from_result(
                self.agents, t.agent_id, s.result, sql_calls=s.result.sql_calls
            )
            s.status = row.status
        else:
            self.agents.finish(
                t.agent_id, s.status, error=s.error, usage=AgentUsage(), findings_count=0
            )
        if t.step_running:
            self._settle_step_failure(s)
        self._emit(
            EVENT_INVESTIGATOR_FINISHED,
            {
                "step_id": t.step.id,
                "agent_run_id": t.agent_id,
                "status": s.status.value,
                "findings": len(s.result.findings) if s.result else 0,
                "tokens": s.result.tokens_used if s.result else 0,
                "error": s.error,
            },
            key=f"fanout:{t.agent_id}:finished",
            agent_id=t.agent_id,
        )
        return s

    def _settle_step_failure(self, s: _Settled) -> None:
        """Steps whose investigator produced nothing usable go back to the plan as failed (a
        cancelled one goes straight back to pending so a resume can run it)."""
        t = s.ticket
        if s.result is not None:
            return  # done / failed is decided in `_collect` from the result
        caveat = _clip(f"investigator {s.error}", 300)
        self.plans.update_step(self.run_id, t.step.id, StepStatus.FAILED, caveat=caveat)
        if s.status is AgentStatus.CANCELLED:
            self.plans.update_step(self.run_id, t.step.id, StepStatus.PENDING)
        else:
            self._fail_class[t.step.id] = s.fail_class

    # -- collect --------------------------------------------------------------------------
    def _collect(self, wave: list[_Settled], acc: _Acc) -> None:
        """Deterministic reduce of one wave: ordered by step id, never by finish time. Runs after
        every wave so the next one sees which steps are done."""
        for s in sorted(wave, key=lambda x: x.ticket.step.id):
            t = s.ticket
            sid = t.step.id
            acc.statuses[sid] = s.status.value
            if s.status is AgentStatus.CANCELLED:
                acc.errors.append(f"step {sid}: cancelled")
                continue
            if s.result is None:
                acc.errors.append(f"step {sid}: investigator {s.error}")
                acc.failed.append(sid)
                continue
            acc.tokens += s.result.tokens_used
            acc.steps += s.result.steps
            partial = to_node_result(GraphState(plan_step_ids=[sid]), s.result)
            refs = self._merge_into_ledger(t, partial.findings, acc.errors)
            acc.findings.extend(refs)
            acc.errors.extend(f"step {sid}: {e}" for e in partial.errors)
            if partial.done_step_ids and refs:
                acc.done.append(sid)
                self._mark_done(sid, refs)
            else:
                acc.failed.append(sid)
                reason = partial.errors[0] if partial.errors else "no usable findings"
                self.plans.update_step(
                    self.run_id, sid, StepStatus.FAILED, caveat=_clip(reason, 300)
                )
                self._fail_class[sid] = (
                    FailureClass.TIMEOUT_OR_COST
                    if "step_cap" in reason or "token_budget" in reason
                    else FailureClass.SEMANTIC
                )

    def _finish(self, state: GraphState, acc: _Acc) -> NodeResult:
        with contextlib.suppress(Exception):
            self.agents.add_usage(
                self.orchestrator_id, AgentUsage(tokens=acc.tokens, steps=acc.steps)
            )
        self._emit(
            EVENT_COLLECTED,
            {
                "steps": acc.statuses,
                "done": acc.done,
                "failed": acc.failed,
                "findings": [f.id for f in acc.findings],
                "tokens": acc.tokens,
            },
            key=f"fanout:{state.budget.steps}:collected",
        )
        if self._cancelled_flag:
            self._cancel_run()
        return NodeResult(
            findings=acc.findings,
            done_step_ids=acc.done,
            tokens_used=acc.tokens,
            errors=acc.errors[:_MAX_ERRORS],
        )

    def _merge_into_ledger(
        self, t: _Ticket, refs: Sequence[FindingRef], errors: list[str]
    ) -> list[FindingRef]:
        """Copy the agent's private findings into the run ledger. Refs the ledger does not know
        (a runner that returned a ref it never recorded) are dropped and reported."""
        private = t.ctx.ledger.list(self.run_id)
        if isinstance(self.ledger, StepScopedLedger):
            self.ledger.add_for_step(private, t.step.id)  # one transaction, tagged with the step
        else:
            for f in private:
                self.ledger.add(f)
        kept: list[FindingRef] = []
        for ref in refs:
            if self.ledger.get(self.run_id, ref.id) is None:
                errors.append(f"step {t.step.id}: finding {ref.id} is not in the ledger")
            else:
                kept.append(ref)
        return kept

    def _mark_done(self, step_id: str, refs: Sequence[FindingRef]) -> None:
        artifacts: list[str] = []
        for r in refs:
            f = self.ledger.get(self.run_id, r.id)
            if f is not None:
                artifacts.extend(a for a in f.evidence_artifact_ids if a not in artifacts)
        self.plans.update_step(
            self.run_id,
            step_id,
            StepStatus.DONE,
            result_summary_id=refs[0].id,
            artifact_ids=artifacts[:_MAX_ARTIFACTS],
        )

    def _cancel_run(self) -> None:
        self.finish_orchestrator(AgentStatus.CANCELLED)
        raise RunCancelled(self.run_id)

    # -- verify wrapper and replan --------------------------------------------------------
    def wrap_verify(self, inner: Node) -> Node:
        """Run the real verify, then feed investigator failures to `evaluate_replan`.

        Only a PASS verdict is changed (a verdict the verifier already chose stays its own):
        a failed step with attempts left goes back to pending and the verdict becomes
        RETRY_EXECUTE; a step out of attempts asks `evaluate_replan`, whose REPLAN verdict
        routes to Plan with the reason (`replan_decision`). When replanning is blocked
        (`max_replans`, low budget) the run proceeds to the report and the reason is recorded as
        an error and a `replan_blocked` event.
        """

        def verify(state: GraphState, /) -> NodeResult:
            result = inner(state)
            if (result.verdict or Verdict.PASS) is not Verdict.PASS:
                return result
            tree = self.plans.get_current(self.run_id)
            failed = [s for s in tree.steps if s.status is StepStatus.FAILED] if tree else []
            if tree is None or not failed:
                return result
            retry = [s for s in failed if s.attempts < self.replan_policy.max_step_attempts]
            spent = [s for s in failed if s.attempts >= self.replan_policy.max_step_attempts]
            if spent:
                return self._replan_or_report(state, result, tree, spent)
            for s in retry:
                self.plans.update_step(self.run_id, s.id, StepStatus.PENDING)
            return result.model_copy(update={"verdict": Verdict.RETRY_EXECUTE})

        return verify

    def _replan_or_report(
        self, state: GraphState, result: NodeResult, tree: PlanTree, spent: list[PlanStep]
    ) -> NodeResult:
        failures = [
            StepFailure(
                s.id,
                RepairOutcome(
                    status="escalate",
                    failure_class=self._fail_class.get(s.id, FailureClass.SEMANTIC),
                    reason=s.caveat or "investigator failed",
                ),
            )
            for s in spent
        ]
        rev = tree.rev
        verdict = evaluate_replan(
            tree,
            policy=self.replan_policy,
            budget_config=self.budgets,
            usage=state.budget,
            replans_done=count_replans(len(self.plans.list_revisions(self.run_id))),
            step_failures=failures,
        )
        emit_replan_verdict(self.sink, self.run_id, verdict, rev=rev)
        if verdict.choice is ReplanChoice.REPLAN:
            self._decision = verdict.decision
            return result.model_copy(update={"verdict": Verdict.REPLAN})
        if verdict.choice is ReplanChoice.PARTIAL and verdict.blocked_by is not None:
            note = f"replan blocked ({verdict.blocked_by.value}): not replanning failed steps"
            ids = ", ".join(s.id for s in spent)
            return result.model_copy(update={"errors": [*result.errors, f"{note}: {ids}"]})
        return result


__all__ = [
    "EVENT_COLLECTED",
    "EVENT_FAN_OUT_STARTED",
    "EVENT_INVESTIGATOR_FINISHED",
    "EVENT_INVESTIGATOR_STARTED",
    "AgentContext",
    "FanOut",
    "FanOutConfig",
    "InvestigatorRunner",
    "SubBudgets",
    "carve_sub_budgets",
    "default_brief",
    "make_investigator_runner",
]
