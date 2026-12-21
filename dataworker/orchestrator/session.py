"""`OrchestratorSession`: the backend of the orchestrator tools for one Execute pass.

The deterministic scheduler (`FanOut.execute`) runs waves to the end. With
`PIPELINE_ORCHESTRATOR_TOOLS` the orchestrator agent drives the same machinery one decision at a
time, through `spawn_investigation`, `collect_findings`, `cancel_investigation` and
`request_clarification` (`dataworker.tools.orchestrator_tools`). Nothing here is new machinery:

* `spawn` builds the ticket with `FanOut._ticket` (same brief builder, same `AgentBudget`, same
  `agent_run` row, parent = the orchestrator's run) and runs it on a bounded pool through
  `FanOut._work`, so the investigator, its cancel token and its events are the ones of a wave;
* a spawn is refused (a `ToolHandlerError` the agent reads) beyond `max_parallel` running
  investigators, beyond the per-pass spawn cap, or when the token pool (what is left of the run
  budget minus the verify / report reserve minus the grants of the running ones), the dollar
  pool (with `BudgetConfig.max_cost_usd`: same rules, a spawn needs `min_agent_cost_usd`; the
  grant is the investigator's `AgentBudget.max_cost_usd` and what it does not spend is back in
  the pool once it settles) or the time left cannot cover the grant. The agent cannot exceed
  the global budget, whatever it asks;
* `collect` settles finished investigators on the calling thread (`FanOut._settle` and
  `_collect`: findings go into the run ledger, steps become done / failed, tokens are charged)
  and returns structured findings (claim, status, evidence ids, caveat), never a transcript;
* `cancel` is `FanOut.cancel_investigation`: that investigator's token only;
* timeouts, the stop grace and the run's cancel signal are enforced by `reap()`, which every
  tool call (and the wait inside `collect`) runs, with the rules of the wave loop.

Everything is driven from one thread (the orchestrator loop); only the investigators run on
the pool. See docs/orchestrator-fanout.md.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from dataworker.agents import AgentBudget
from dataworker.clarify import record_execute_assumption
from dataworker.db.models import AgentStatus
from dataworker.execution.cancel import CancelReason
from dataworker.investigator.ledger import Finding, finding_id
from dataworker.orchestrator.budget import BudgetUsage
from dataworker.orchestrator.fanout import (
    _EPS_USD,
    _MAX_WAVES,
    EVENT_ORCH_CLARIFICATION,
    MAX_WAVE_SLOTS,
    FanOut,
    _Acc,
    _Done,
    _Settled,
    _Ticket,
    _usd_left,
    share_timeout,
)
from dataworker.orchestrator.state import GraphState
from dataworker.planning.models import PlanStep, PlanTree, StepStatus, next_ready_steps
from dataworker.tools.orchestrator_tools import (
    MAX_FINDINGS_SHOWN,
    CancelInvestigationArgs,
    CancelInvestigationResult,
    CollectFindingsArgs,
    CollectFindingsResult,
    FindingView,
    InvestigationReport,
    RequestClarificationArgs,
    RequestClarificationResult,
    SpawnInvestigationArgs,
    SpawnInvestigationResult,
)
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import ToolCallContext

# A question the orchestrator can get answered without pausing the graph (tests, a non-interactive
# default policy): `question -> answer`, or None when nobody can answer now.
ClarificationPort = Callable[[str], str | None]


@dataclass
class _Handle:
    name: str
    ticket: _Ticket
    future: Future[_Done]
    settled: _Settled | None = None


@dataclass
class _Counters:
    spawned: int = 0
    clarifications: int = 0
    refusals: int = 0
    own_tokens: int = 0  # the orchestrator's own LLM calls
    own_steps: int = 0


@dataclass
class OrchestratorSession:
    fan: FanOut
    state: GraphState
    acc: _Acc
    base: int
    usage: BudgetUsage
    t_node: float
    collect_wait_s: float = 30.0
    port: ClarificationPort | None = None
    counters: _Counters = field(default_factory=_Counters)

    def __post_init__(self) -> None:
        cfg = self.fan.config
        self.max_spawns = min(MAX_WAVE_SLOTS, cfg.max_investigators * cfg.max_waves)
        self._executor = self._new_pool()
        self._pools = [self._executor]
        self._handles: dict[str, _Handle] = {}
        self.spawned_steps: set[str] = set()
        self.cancelled_steps: set[str] = set()  # dropped by the orchestrator: never re-run
        # Set by an interactive `request_clarification`: no new spawns, the running ones settle,
        # then Execute hands the question to the graph (`OrchestratorOutcome.pause_question`).
        self.pause_question: str | None = None
        self._abandoned = False

    def _new_pool(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(
            max_workers=self.fan.config.max_parallel,
            thread_name_prefix=f"fanout-{self.fan.run_id[:12]}",
        )

    # -- budget ---------------------------------------------------------------------------
    def tokens_left(self) -> int:
        spent = self.usage.tokens + self.acc.tokens
        return max(0, self.fan.budgets.max_tokens - spent)

    def spendable(self) -> int:
        """Tokens the pool may hand out: what is left minus the verify / report reserve."""
        return int(self.tokens_left() * (1.0 - self.fan.config.reserve_fraction))

    def committed(self) -> int:
        return sum(h.ticket.grant for h in self.active())

    def available(self) -> int:
        """Unassigned part of the pool: spendable minus the grants of the running investigators."""
        return max(0, self.spendable() - self.committed())

    # Dollars follow the token rules (only with `BudgetConfig.max_cost_usd` and a known cost):
    # the reserve is held back, running investigators hold their grant, and what a settled one
    # did not spend is simply back in the pool (it is no longer committed).
    def _running_usd_spent(self) -> float:
        m = self.fan.cost_meter
        if m is None:
            return 0.0
        return sum(m.agent_spent(h.ticket.agent_id) for h in self.active())

    def usd_left(self) -> float | None:
        """Dollars left of the run budget, not counting what the running investigators have
        spent of their grants (that is still inside `committed_usd`). None: no dollar budget, or
        the cost is unknown."""
        fan = self.fan
        if fan.budgets.max_cost_usd is None:
            return None
        usage = self.usage.model_copy(update=fan._cost_update(self.usage))
        left = _usd_left(fan.budgets, usage)
        if left is None:
            return None
        return left + self._running_usd_spent()

    def committed_usd(self) -> float:
        return sum(h.ticket.grant_usd for h in self.active())

    def available_usd(self) -> float | None:
        """Unassigned dollars: left minus the reserve minus the grants of the running ones."""
        left = self.usd_left()
        if left is None:
            return None
        spendable = left * (1.0 - self.fan.config.reserve_fraction)
        return max(0.0, spendable - self.committed_usd())

    def seconds_left(self) -> float:
        used = self.usage.elapsed_s + (self.fan._clock() - self.t_node)
        left = max(0.0, self.fan.budgets.max_seconds - used)
        return left * (1.0 - self.fan.config.reserve_fraction)

    def charge_own(self, tokens: int) -> None:
        """The orchestrator's own model call: charged to the run like an investigator's."""
        self.counters.own_tokens += tokens
        self.counters.own_steps += 1
        self.acc.tokens += tokens
        self.acc.steps += 1

    # -- views for the loop ----------------------------------------------------------------
    def tree(self) -> PlanTree | None:
        return self.fan.plans.get_current(self.fan.run_id)

    def ready_steps(self) -> list[PlanStep]:
        tree = self.tree()
        if tree is None:
            return []
        return [s for s in next_ready_steps(tree) if s.id not in self.spawned_steps]

    def active(self) -> list[_Handle]:
        return [h for h in self._handles.values() if h.settled is None]

    def handles(self) -> list[_Handle]:
        return list(self._handles.values())

    @property
    def user_cancelled(self) -> bool:
        return self.fan._cancelled_flag

    @property
    def abandoned(self) -> bool:
        return self._abandoned

    def can_start_more(self) -> bool:
        """Is another spawn possible at all (not: is one ready)?"""
        usd = self.available_usd()
        return (
            self.counters.spawned < self.max_spawns
            and self.available() >= self.fan.config.min_agent_tokens
            and (usd is None or usd >= self._min_usd())
            and self.seconds_left() > 0
        )

    def _min_usd(self) -> float:
        return max(self.fan.config.min_agent_cost_usd, _EPS_USD)

    # -- settle / limits ------------------------------------------------------------------
    def reap(self) -> None:
        """Enforce the run cancel signal and the timeouts, settle what finished. Cheap."""
        fan = self.fan
        cfg = fan.config
        now = fan._clock()
        if not fan._cancelled_flag and fan._cancelled():
            fan._cancelled_flag = True
            for h in self.active():
                h.ticket.stop_requested_at = now
                h.ticket.ctx.token.cancel(CancelReason.USER)
        for h in self.active():
            t = h.ticket
            if (
                t.started_at is not None
                and not t.timed_out
                and not t.ctx.token.cancelled
                and now - t.started_at > t.timeout_s
            ):
                t.stop_requested_at = now
                t.timed_out = t.ctx.token.cancel(CancelReason.TIMEOUT, f"after {t.timeout_s:g}s")
            if t.ctx.token.cancelled and t.stop_requested_at is None:
                t.stop_requested_at = now  # cancelled from outside (cancel_investigation)
            if h.future.done():
                self._settle(h, h.future.result())
            elif t.stop_requested_at is not None and now - t.stop_requested_at > cfg.stop_grace_s:
                self._abandoned = True  # does not honour stop: give up on the thread
                # its worker is stuck for good: later spawns get a pool of their own, or they
                # would queue behind it and never start (nothing times out before it starts)
                self._executor = self._new_pool()
                self._pools.append(self._executor)
                self._settle(h, _Done(started=True), gone=True)

    def _settle(self, h: _Handle, done: _Done, *, gone: bool = False) -> None:
        t = h.ticket
        with self.fan._active_lock:
            self.fan._active.pop(t.agent_id, None)
        s = self.fan._settle(t, done, abandoned=gone)
        h.settled = s
        self.fan._collect([s], self.acc)

    def drain(self) -> None:
        """Wait for every running investigator to settle (their timeouts bound the wait)."""
        while self.active():
            self.reap()
            if self.active():
                time.sleep(self.fan.config.poll_interval_s)

    def cancel_all(self, reason: CancelReason, detail: str = "") -> None:
        now = self.fan._clock()
        for h in self.active():
            h.ticket.stop_requested_at = h.ticket.stop_requested_at or now
            h.ticket.ctx.token.cancel(reason, detail)

    def close(self) -> None:
        for pool in self._pools:
            pool.shutdown(wait=not self._abandoned, cancel_futures=True)

    # -- tools ----------------------------------------------------------------------------
    def _refuse(
        self, code: str, message: str, hint: str, *, repairable: bool = True
    ) -> ToolHandlerError:
        self.counters.refusals += 1
        return ToolHandlerError(code, message, repairable=repairable, hint=hint)

    def _resolve(self, args: SpawnInvestigationArgs, tree: PlanTree) -> PlanStep:
        ready = self.ready_steps()
        ready_ids = ", ".join(s.id for s in ready) or "none"
        if args.hypothesis_id is not None:
            if all(h.id != args.hypothesis_id for h in tree.hypotheses):
                raise self._refuse(
                    "not_found",
                    f"There is no hypothesis '{args.hypothesis_id}' in the plan.",
                    f"Ready steps: {ready_ids}.",
                )
            mine = [s for s in ready if s.hypothesis_id == args.hypothesis_id]
            if not mine:
                raise self._refuse(
                    "not_ready",
                    f"Hypothesis '{args.hypothesis_id}' has no ready step.",
                    f"Ready steps: {ready_ids}.",
                )
            return mine[0]
        assert args.step_id is not None
        step = next((s for s in tree.steps if s.id == args.step_id), None)
        if step is None:
            raise self._refuse(
                "not_found",
                f"There is no plan step '{args.step_id}'.",
                f"Ready steps: {ready_ids}.",
            )
        if step.id in self.spawned_steps:
            raise self._refuse(
                "not_ready",
                f"Step '{step.id}' was already investigated in this pass "
                f"(status {step.status.value}); one investigation per step.",
                f"Ready steps: {ready_ids}.",
            )
        if step not in ready:
            blockers = [d for d in step.depends_on if _status(tree, d) is not StepStatus.DONE]
            why = (
                f"it waits for {', '.join(blockers)}"
                if step.status is StepStatus.PENDING and blockers
                else f"its status is {step.status.value}"
            )
            raise self._refuse(
                "not_ready", f"Step '{step.id}' is not ready: {why}.", f"Ready steps: {ready_ids}."
            )
        return step

    def spawn(self, args: SpawnInvestigationArgs, ctx: ToolCallContext) -> SpawnInvestigationResult:
        fan = self.fan
        cfg = fan.config
        self.reap()
        if self.user_cancelled:
            raise self._refuse(
                "run_cancelled", "The run was cancelled.", "Stop now.", repairable=False
            )
        if self.pause_question is not None:
            raise self._refuse(
                "clarification_pending",
                "The run is waiting for the user's answer: no new investigation starts.",
                "Call collect_findings for what is running, then reply with plain text.",
                repairable=False,
            )
        tree = self.tree()
        if tree is None:
            raise self._refuse("not_found", "There is no plan.", "Stop.", repairable=False)
        step = self._resolve(args, tree)
        running = len(self.active())
        if self.counters.spawned >= self.max_spawns:
            raise self._refuse(
                "spawn_limit",
                f"The limit of {self.max_spawns} investigations per pass is reached.",
                "Collect what you have and stop.",
                repairable=False,
            )
        if running >= cfg.max_parallel:
            raise self._refuse(
                "parallelism_limit",
                f"{running} investigators are running; the limit is {cfg.max_parallel}.",
                "Call collect_findings (wait=any) or cancel_investigation to free a slot.",
            )
        available = self.available()
        ready = self.ready_steps()
        share = available // max(1, min(len(ready), cfg.max_parallel - running))
        grant = (
            args.sub_budget_tokens
            if args.sub_budget_tokens is not None
            else min(cfg.per_agent_max_tokens, share)
        )
        if args.sub_budget_tokens is not None and grant < cfg.floor_agent_tokens:
            # a request too small for 4-6 model calls: give it what a real investigation needs,
            # but no more than its equal share of the pool (siblings still have to be paid)
            grant = max(grant, min(cfg.floor_agent_tokens, cfg.per_agent_max_tokens, share))
        if grant < cfg.min_agent_tokens:
            raise self._refuse(
                "budget_exceeded",
                f"Not enough budget to start an investigator: {available} tokens are "
                f"unassigned in the pool, the minimum grant is {cfg.min_agent_tokens}.",
                "Collect and finish with what you have; the rest of the budget is reserved for "
                "verification and the report.",
                repairable=args.sub_budget_tokens is not None,
            )
        if args.sub_budget_tokens is not None and grant > cfg.per_agent_max_tokens:
            raise self._refuse(
                "budget_exceeded",
                f"sub_budget_tokens {grant} is over the per-investigator cap "
                f"{cfg.per_agent_max_tokens}.",
                f"Ask for at most {cfg.per_agent_max_tokens}.",
            )
        if grant > available:
            raise self._refuse(
                "budget_exceeded",
                f"sub_budget_tokens {grant} does not fit the pool: {available} tokens are "
                "unassigned (the grants of running investigators and the verify / report "
                "reserve are held back).",
                f"Ask for at most {available}, or free budget with cancel_investigation.",
            )
        pool_usd = self.available_usd()
        grant_usd: float | None = None
        if pool_usd is not None:
            grant_usd = pool_usd / max(1, min(len(ready), cfg.max_parallel - running))
            if grant_usd < self._min_usd():
                raise self._refuse(
                    "budget_exceeded",
                    f"Not enough dollars to start an investigator: ${pool_usd:.4f} are "
                    f"unassigned in the pool, the minimum grant is ${cfg.min_agent_cost_usd:.4f}.",
                    "Collect and finish with what you have; cancel_investigation frees the "
                    "dollars of a running one. The rest is reserved for verification and the "
                    "report.",
                    repairable=False,
                )
        seconds = self.seconds_left()
        if seconds <= 0:
            raise self._refuse(
                "budget_exceeded",
                "The time budget is used up.",
                "Collect and stop.",
                repairable=False,
            )
        steps_cap = min(args.sub_budget_steps or cfg.per_agent_max_steps, cfg.per_agent_max_steps)
        t = fan._ticket(
            step,
            tree,
            self.state,
            AgentBudget(max_tokens=grant, max_steps=steps_cap, max_cost_usd=grant_usd),
            self.base,
            _MAX_WAVES,  # slots base + 900 + n: never collide with the waves' wave * 30 + index
            self.counters.spawned,
        )
        t.grant = grant
        t.grant_usd = grant_usd or 0.0
        t.timeout_s = share_timeout(seconds, 1, cfg)
        with fan._active_lock:
            fan._active[t.agent_id] = t
        self.counters.spawned += 1
        self.spawned_steps.add(step.id)
        name = f"inv-{self.counters.spawned}"
        self._handles[name] = _Handle(name, t, self._executor.submit(fan._work, t))
        return SpawnInvestigationResult(
            handle=name,
            step_id=step.id,
            hypothesis_id=step.hypothesis_id,
            budget_tokens=grant,
            budget_steps=steps_cap,
            budget_usd=None if grant_usd is None else round(grant_usd, 6),
            timeout_s=round(t.timeout_s, 3),
            running=running + 1,
            max_parallel=cfg.max_parallel,
            spawns_left=self.max_spawns - self.counters.spawned,
            pool_tokens_left=self.available(),
            pool_usd_left=_round_usd(self.available_usd()),
        )

    def _handle(self, name: str) -> _Handle:
        h = self._handles.get(name)
        if h is None:
            known = ", ".join(self._handles) or "none yet"
            raise self._refuse(
                "not_found", f"There is no investigation '{name}'.", f"Your handles: {known}."
            )
        return h

    def _view(self, h: _Handle) -> InvestigationReport:
        tree = self.tree()
        step_status = _status(tree, h.ticket.step.id) if tree else None
        handle, step_id = h.name, h.ticket.step.id
        step_state = step_status.value if step_status else "unknown"
        s = h.settled
        if s is None:
            return InvestigationReport(
                handle=handle, step_id=step_id, status="running", step_status=step_state
            )
        findings = self._findings_of(h)
        if s.ticket.timed_out:
            status = "timed_out"
        else:
            status = s.status.value
            if s.status is AgentStatus.SUCCEEDED and not findings:
                status = "failed"
        shown = findings[:MAX_FINDINGS_SHOWN]
        return InvestigationReport(
            handle=handle,
            step_id=step_id,
            step_status=step_state,
            status=status,
            findings=[_finding_view(f) for f in shown],
            findings_omitted=len(findings) - len(shown),
            tokens_used=s.result.tokens_used if s.result else 0,
            note=(s.error or None) if s.status is not AgentStatus.SUCCEEDED else None,
        )

    def _findings_of(self, h: _Handle) -> list[Finding]:
        s = h.settled
        if s is None:
            return []
        fan = self.fan
        ids = [r.id for r in s.result.findings] if s.result is not None else []
        ids.append(finding_id(fan.run_id, f"inconclusive:{h.ticket.agent_id}"))
        out: list[Finding] = []
        for fid in dict.fromkeys(ids):
            f = fan.ledger.get(fan.run_id, fid)
            if f is not None:
                out.append(f)
        return out

    def collect(self, args: CollectFindingsArgs, ctx: ToolCallContext) -> CollectFindingsResult:
        self.reap()
        names = list(self._handles) if args.all else list(dict.fromkeys(args.handles or []))
        selected = [self._handle(n) for n in names]
        t0 = self.fan._clock()
        pending = [h for h in selected if h.settled is None]
        if args.wait != "none" and pending:
            limit = min(self.collect_wait_s, self.seconds_left() or self.collect_wait_s)
            while not self.user_cancelled and self.fan._clock() - t0 < limit:
                left = [h for h in pending if h.settled is None]
                if not left or (args.wait == "any" and len(left) < len(pending)):
                    break
                time.sleep(self.fan.config.poll_interval_s)
                self.reap()
        reports = [self._view(h) for h in selected]
        return CollectFindingsResult(
            investigations=reports,
            still_running=sum(r.status == "running" for r in reports),
            pool_tokens_left=self.available(),
            pool_usd_left=_round_usd(self.available_usd()),
            waited_s=round(self.fan._clock() - t0, 3),
        )

    def cancel(
        self, args: CancelInvestigationArgs, ctx: ToolCallContext
    ) -> CancelInvestigationResult:
        self.reap()
        h = self._handle(args.handle)
        step_id = h.ticket.step.id
        if h.settled is not None:
            raise self._refuse(
                "not_running",
                f"Investigation '{h.name}' already finished ({self._view(h).status}).",
                "Use collect_findings to read its result.",
                repairable=False,
            )
        hit = self.fan.cancel_investigation(step_id, CancelReason.REPLAN, args.reason)
        if not hit:
            raise self._refuse(
                "not_running",
                f"Investigation '{h.name}' is already being stopped.",
                "Use collect_findings to see when it has settled.",
                repairable=False,
            )
        self.cancelled_steps.add(step_id)
        return CancelInvestigationResult(
            handle=h.name,
            step_id=step_id,
            cancelled=True,
            note="Its token is set: the running query, sandbox call and queued LLM calls are "
            "cancelled and it stops at its next checkpoint. Its slot and budget come back once "
            "it settles (collect_findings shows it).",
        )

    def clarify(
        self, args: RequestClarificationArgs, ctx: ToolCallContext
    ) -> RequestClarificationResult:
        """Answered by the port when there is one. Otherwise, in an interactive run, the question
        is parked: nothing new starts, the running investigators settle (they are NOT cancelled)
        and Execute returns it to the graph, which pauses for the user and resumes Execute with
        the answer in the objective. In a non-interactive run nobody can answer: the question is
        recorded as an assumption and the agent continues on the one it stated."""
        fan = self.fan
        limit = fan.budgets.max_clarifications
        if self.pause_question is not None:
            raise self._refuse(
                "clarification_pending",
                "A question is already waiting for the user's answer; one per pass.",
                "Collect what is running and reply with plain text.",
                repairable=False,
            )
        asked = self.state.clarification_rounds + self.counters.clarifications
        if asked >= limit:
            raise self._refuse(
                "budget_exceeded",
                f"The limit of {limit} clarification(s) per run is used up.",
                "Proceed on the most reasonable assumption and state it.",
                repairable=False,
            )
        self.counters.clarifications += 1
        answer = self.port(args.question) if self.port is not None else None
        pause = answer is None and fan.can_pause()
        status = "asked" if answer is not None else "paused" if pause else "deferred"
        fan._emit(
            EVENT_ORCH_CLARIFICATION,
            {"question": args.question, "status": status, "phase": ctx.phase.value},
            key=f"orch:{self.base}:clarify:{self.counters.clarifications}",
        )
        if answer is not None:
            return RequestClarificationResult(
                status="asked", answer=answer[:300], note="The user's answer."
            )
        if pause:
            self.pause_question = args.question
            return RequestClarificationResult(
                status="pending",
                note="The question goes to the user. Running investigations finish first; no new "
                "one starts. Collect what is running, then reply with plain text: you continue "
                "with the answer once the run resumes.",
            )
        self.acc.errors.append(f"orchestrator question (unanswered): {args.question[:300]}")
        if fan.sink is not None:
            with contextlib.suppress(Exception):  # the assumption is a record, never a failure
                record_execute_assumption(
                    fan.sink,
                    fan.run_id,
                    self.base + self.counters.clarifications,
                    args.question,
                    self.state.objective,
                )
        return RequestClarificationResult(
            status="deferred",
            note="Nobody can answer now (the run is not interactive). The question is recorded "
            "as an assumption and shown with the report; continue on the assumption you stated.",
        )


def _round_usd(usd: float | None) -> float | None:
    return None if usd is None else round(usd, 6)


def _status(tree: PlanTree | None, step_id: str) -> StepStatus | None:
    if tree is None:
        return None
    step = next((s for s in tree.steps if s.id == step_id), None)
    return step.status if step else None


def _finding_view(f: Finding) -> FindingView:
    return FindingView(
        finding_id=f.id,
        claim=f.claim,
        status=f.status,
        confidence=f.confidence,
        evidence_artifact_ids=list(f.evidence_artifact_ids),
        caveat=f.caveat,
    )


__all__ = ["ClarificationPort", "OrchestratorSession"]
