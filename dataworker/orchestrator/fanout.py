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
import math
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
from dataworker.agents.lifecycle import status_for
from dataworker.agents.models import TERMINAL
from dataworker.clarify import (
    load_execute_clarified,
    pending_execute_question,
    record_execute_answer,
    record_execute_question,
)
from dataworker.db.models import AgentRole, AgentStatus, EventType
from dataworker.events import RunCancelled, agent_scope
from dataworker.events.sink import EventSink
from dataworker.execution.cancel import CancelReason, CancelToken, cancel_scope
from dataworker.investigator.execute_node import to_node_result
from dataworker.investigator.graph import Investigator
from dataworker.investigator.ledger import (
    MAX_CAVEAT,
    MAX_EVIDENCE,
    Finding,
    FindingsLedger,
    FindingUsage,
    InMemoryFindingsLedger,
    finding_id,
)
from dataworker.investigator.pg_ledger import StepScopedLedger
from dataworker.investigator.state import InvestigatorConfig, InvestigatorResult
from dataworker.llm.cost import CostMeter, cost_scope
from dataworker.orchestrator.budget import BudgetConfig, BudgetUsage
from dataworker.orchestrator.nodes import Node, OrchestratorNodes
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import (
    MAX_CLAIM,
    MAX_TEXT,
    FindingRef,
    GraphState,
    NodeResult,
    Verdict,
)
from dataworker.planning.models import (
    HypothesisStatus,
    PlanStep,
    PlanTree,
    StepStatus,
    next_ready_steps,
)
from dataworker.planning.replan import (
    ReplanChoice,
    ReplanDecision,
    ReplanPolicy,
    ReplanTrigger,
    SchemaNote,
    StepFailure,
    count_replans,
    dependents_of,
    emit_replan_verdict,
    evaluate_replan,
    has_schema_tag,
)
from dataworker.planning.repository import PlanRepository
from dataworker.repair.classify import FailureClass
from dataworker.repair.loop import RepairOutcome
from dataworker.text2sql.linking import SchemaSlice

NODE = "execute"
EVENT_FAN_OUT_STARTED = "fan_out_started"
EVENT_INVESTIGATOR_STARTED = "investigator_started"
EVENT_INVESTIGATOR_FINISHED = "investigator_finished"
EVENT_INVESTIGATOR_CANCELLED = "investigator_cancelled"
EVENT_COLLECTED = "fan_out_collected"
EVENT_STEP_STOPPED_EARLY = "step_stopped_early"
EVENT_HYPOTHESIS_REFUTED = "hypothesis_refuted"
EVENT_ORCH_STARTED = "orchestrator_started"
EVENT_ORCH_DECISION = "orchestrator_decision"
EVENT_ORCH_STOPPED = "orchestrator_stopped"
EVENT_ORCH_CLARIFICATION = "orchestrator_clarification"
SYNTHETIC_AGENT = "orchestrator"  # `Finding.agent` of a finding the orchestrator wrote itself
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
    timeout_s: float = 120.0  # cap per investigator (its share of the time left is usually lower)
    reserve_fraction: float = 0.25  # of the remaining run budget, kept for verify / report
    per_agent_max_tokens: int = 60_000  # hard cap per investigator, whatever the run has left
    per_agent_max_steps: int = 12  # hard cap on model calls per investigator
    # An orchestrator-chosen `sub_budget_tokens` below this is raised to it (up to the cap and the
    # pool): a real investigation is 4-6 model calls of 5-9k tokens each (schema + brief). The run
    # level `max_tokens` / `max_cost_usd` stay the real limit.
    floor_agent_tokens: int = 40_000
    min_agent_tokens: int = 2_000  # below this an investigator cannot do useful work: do not start
    min_agent_cost_usd: float = 0.005  # same, in dollars (only with `BudgetConfig.max_cost_usd`)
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
        if self.floor_agent_tokens < 0:
            raise ValueError("floor_agent_tokens must not be negative")
        if self.timeout_s <= 0 or self.min_agent_tokens < 1 or self.poll_interval_s <= 0:
            raise ValueError("timeout_s, min_agent_tokens and poll_interval_s must be positive")


@dataclass(frozen=True)
class SubBudgets:
    """How many investigators may start and what each gets. `launch == 0`: nothing may start.

    `per_agent` is the equal share (what each gets if all of them spend their whole grant).
    The wave itself hands out grants from `pool_tokens` when each investigator starts, so
    tokens an earlier one did not spend go to the ones still waiting; `pool_seconds` is the wall
    time the wave may use and `timeout_s` the per-investigator share of it, capped at
    `FanOutConfig.timeout_s`.
    """

    launch: int
    per_agent: AgentBudget = field(default_factory=AgentBudget)
    timeout_s: float = 0.0
    note: str | None = None
    pool_tokens: int = 0
    pool_seconds: float = 0.0
    pool_usd: float | None = None  # dollars the wave may spend; None: no dollar budget


def share_timeout(remaining_s: float, unstarted: int, config: FanOutConfig) -> float:
    """Per-investigator timeout: its share of the wall time left, capped at `config.timeout_s`.

    The `unstarted` investigators still to run go in rounds of `max_parallel`, so each round may
    use `remaining_s / rounds`.
    """
    rounds = max(1, math.ceil(max(1, unstarted) / config.max_parallel))
    return min(config.timeout_s, max(0.0, remaining_s) / rounds)


def carve_sub_budgets(
    ready: int,
    config: FanOutConfig,
    budgets: BudgetConfig,
    usage: BudgetUsage,
    *,
    release_reserve: bool = False,
) -> SubBudgets:
    """Split what is left of the run budget over the investigators about to start.

    `reserve_fraction` of the remaining tokens and seconds is never handed out (verify / report
    still need it), unless `release_reserve`: no later wave will run, so the reserve joins the
    pool the investigators draw their grants from (each is still capped by
    `per_agent_max_tokens`, and whether any start is still decided with the reserve held back,
    so a run that is nearly out of budget does not start agents it could not afford). The rest
    is shared equally, capped per agent; when it cannot give every ready step
    `min_agent_tokens`, fewer start and the others wait. The sum of grants never exceeds the
    spendable part, so parallel agents cannot overspend the run in aggregate. `usage` must
    include what earlier waves spent: tokens they did not use are back in the pool.

    With `budgets.max_cost_usd` the remaining dollars are split the same way (reserve, equal
    share, `min_agent_cost_usd` floor on how many start); dollars an investigator did not spend
    go back to the pool. Unknown cost (`usage.cost_unpriced`): tokens only.
    """
    left = max(0, budgets.max_tokens - usage.tokens)
    spendable = int(left * (1.0 - config.reserve_fraction))
    seconds = max(0.0, budgets.max_seconds - usage.elapsed_s) * (1.0 - config.reserve_fraction)
    usd_left = _usd_left(budgets, usage)
    spend_usd = None if usd_left is None else usd_left * (1.0 - config.reserve_fraction)
    if ready <= 0:
        return SubBudgets(0)
    if spend_usd is not None and spend_usd < max(config.min_agent_cost_usd, _EPS_USD):
        return SubBudgets(
            0, note=f"cost budget too low for investigators (${spend_usd:.4f} spendable)"
        )
    if spendable < config.min_agent_tokens:
        return SubBudgets(0, note=f"token budget too low for investigators ({spendable} spendable)")
    if seconds <= 0:
        return SubBudgets(0, note="time budget used up")
    launch = min(ready, config.max_investigators, spendable // config.min_agent_tokens)
    if spend_usd is not None and config.min_agent_cost_usd > 0:
        launch = max(1, min(launch, int(spend_usd // config.min_agent_cost_usd)))
    if release_reserve:  # whether to start was decided with the reserve held back, grants are not
        spendable = left
        seconds = max(0.0, budgets.max_seconds - usage.elapsed_s)
        spend_usd = usd_left
    per_tokens = min(config.per_agent_max_tokens, spendable // launch)
    return SubBudgets(
        launch=launch,
        per_agent=AgentBudget(
            max_tokens=per_tokens,
            max_steps=config.per_agent_max_steps,
            max_cost_usd=None if spend_usd is None else spend_usd / launch,
        ),
        timeout_s=share_timeout(seconds, launch, config),
        note=f"{ready - launch} ready step(s) deferred" if launch < ready else None,
        pool_tokens=spendable,
        pool_seconds=seconds,
        pool_usd=spend_usd,
    )


_EPS_USD = 1e-9


def _usd_left(budgets: BudgetConfig, usage: BudgetUsage) -> float | None:
    """Dollars left of the run budget; None when there is none or the cost is unknown."""
    if budgets.max_cost_usd is None or usage.cost_unpriced:
        return None
    return max(0.0, budgets.max_cost_usd - usage.cost_usd)


class _TokenPool:
    """Tokens one wave may spend. Grants are made as investigators start; what a finished
    investigator did not use becomes available again."""

    def __init__(self, tokens: int, usd: float | None = None) -> None:
        self.total = tokens
        self.committed = 0  # grants of the investigators running now
        self.spent = 0  # actually used by the finished ones
        self.total_usd = usd  # None: no dollar budget
        self.committed_usd = 0.0
        self.spent_usd = 0.0

    def grant_usd_for(self, waiting: int) -> float | None:
        """An equal share of the dollars available over the `waiting` investigators."""
        if self.total_usd is None:
            return None
        free = max(0.0, self.total_usd - self.spent_usd - self.committed_usd)
        return free / max(1, waiting)

    def available(self) -> int:
        return max(0, self.total - self.spent - self.committed)

    def grant_for(self, waiting: int, config: FanOutConfig) -> int:
        """An equal share of what is available over the `waiting` investigators, capped."""
        return min(config.per_agent_max_tokens, self.available() // max(1, waiting))

    def take(self, grant: int, usd: float = 0.0) -> None:
        self.committed += grant
        self.committed_usd += usd

    def give_back(self, grant: int, used: int, usd: float = 0.0, used_usd: float = 0.0) -> None:
        self.committed = max(0, self.committed - grant)
        self.spent += used
        self.committed_usd = max(0.0, self.committed_usd - usd)
        self.spent_usd += used_usd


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
    """What a runner gets besides the brief. `token` is this investigator's cancel token (see
    `dataworker.execution.cancel`): it is set on user cancel, on the investigator's timeout, when
    the wave's budget runs out and on `FanOut.cancel_investigation`. `stop` is its event; a runner
    must poll `should_stop()` / `check()` so its thread can exit. While the runner runs, the token
    is also the ambient `current_token()`, so the executor, the sandbox and the LLM queue cancel
    what this investigator has in flight."""

    def __init__(
        self,
        *,
        run_id: str,
        agent_run_id: str,
        invocation: int,
        ledger: FindingsLedger,
        run_ledger: FindingsLedger,
        stop: threading.Event | None = None,
        token: CancelToken | None = None,
    ) -> None:
        self.run_id = run_id
        self.agent_run_id = agent_run_id
        self.invocation = invocation
        self.ledger = ledger  # private scratch ledger: record findings here
        self.run_ledger = run_ledger  # the run's ledger, for "findings so far" (read only)
        self.token = token or CancelToken(stop)
        self.stop = self.token.event

    def should_stop(self) -> bool:
        return self.token.cancelled

    def check(self) -> None:
        if self.token.cancelled:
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


# -- orchestrator agent hook ----------------------------------------------------------------
@dataclass(frozen=True)
class OrchestratorOutcome:
    """What the orchestrator agent loop leaves for the rest of Execute.

    `fallback`: the loop failed or hit its cap, run the deterministic scheduler for the steps
    that are still pending. `skip`: steps the deterministic scheduler must not start (the
    orchestrator cancelled them on purpose). Without `fallback` Execute ends here.
    `pause_question`: the orchestrator asked the user something in an interactive run; the
    investigators it had running have settled, and Execute hands the question to the graph, which
    pauses and runs Execute again with the answer.
    """

    fallback: bool = False
    skip: frozenset[str] = frozenset()
    pause_question: str | None = None


class OrchestratorLoop(Protocol):
    """The agent-driven replacement for the wave scheduling (`orchestrator.agent`). It uses `fan`'s
    ticket / settle / collect machinery through an `OrchestratorSession` and adds what it spends
    and finds to `acc`. It must not raise, except `RunCancelled` after a user cancel."""

    def __call__(
        self,
        fan: FanOut,
        state: GraphState,
        acc: _Acc,
        *,
        base: int,
        usage: BudgetUsage,
        t_node: float,
    ) -> OrchestratorOutcome: ...


# -- internals ------------------------------------------------------------------------------
@dataclass
class _Ticket:
    step: PlanStep
    agent_id: str
    brief: InvestigatorBrief
    invocation: int
    ctx: AgentContext
    timeout_s: float = 0.0
    grant: int = 0  # tokens taken from the wave's pool
    grant_usd: float = 0.0  # dollars taken from the wave's pool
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
        orchestrator_loop: OrchestratorLoop | None = None,
        cost_meter: CostMeter | None = None,
        interactive: bool = False,
    ) -> None:
        self.run_id = run_id
        self.cost_meter = cost_meter  # dollars: None without `BudgetConfig.max_cost_usd`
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
        # None (the default): the deterministic wave scheduler below. Set (flag
        # PIPELINE_ORCHESTRATOR_TOOLS): the orchestrator agent decides what to spawn and the
        # scheduler only covers what a failed or capped loop leaves.
        self.orchestrator_loop = orchestrator_loop
        # True: the run can pause for the user, so a question of the orchestrator agent pauses
        # the graph after the running investigators settle. False: it is recorded as an
        # assumption and the agent carries on.
        self.interactive = interactive
        self._objective: str | None = None  # objective with the Execute answers (this pass)
        self._waiting: set[str] = set()  # steps of a wave that have no ticket yet
        self._cancel_waiting: dict[str, tuple[CancelReason, str]] = {}
        self._decision: ReplanDecision | None = None
        self._cancelled_flag = False
        self._fail_class: dict[str, FailureClass] = {}
        self._pass_findings: list[str] = []  # ids merged by the latest Execute pass
        self._active: dict[str, _Ticket] = {}  # agent run id -> investigator running or queued
        self._active_lock = threading.Lock()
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

    def cancel_investigation(
        self,
        step_id: str,
        reason: CancelReason = CancelReason.REPLAN,
        detail: str = "",
    ) -> list[str]:
        """Cancel the investigator(s) now running the plan step `step_id` (an orchestrator
        decision, e.g. the plan changed and the step is moot). Thread-safe, callable from any
        thread while `execute` runs. Sets only that investigator's token: its in-flight query is
        cancelled at the connector, its sandbox process killed, its queued LLM calls dropped;
        siblings are untouched.

        A step still waiting for a slot is reached too: it is never started and its plan step
        becomes `cancelled` (terminal). Returns the agent run ids cancelled; a waiting step has
        no agent run yet and is reported as `queued:<step id>`. Empty when nothing runs or waits
        for the step."""
        with self._active_lock:
            targets = [t for t in self._active.values() if t.step.id == step_id]
            waiting = step_id in self._waiting and step_id not in self._cancel_waiting
            if waiting:
                self._cancel_waiting[step_id] = (reason, detail)
        hit = [t.agent_id for t in targets if t.ctx.token.cancel(reason, detail)]
        return [*hit, f"queued:{step_id}"] if waiting else hit

    # -- execute --------------------------------------------------------------------------
    def execute(self, state: GraphState, /) -> NodeResult:
        tree = self.plans.get_current(self.run_id)
        if tree is None:
            return NodeResult(errors=["execute: there is no plan"])
        self._cancelled_flag = False
        self._pass_findings = []
        if self._cancelled():
            self._cancel_run()
        self._absorb_answer(state)
        tree = self._recover_interrupted(tree)
        self.agents.create(
            self.run_id, AgentRole.ORCHESTRATOR, id=self.orchestrator_id, brief={"role": "root"}
        )
        self.agents.start(self.orchestrator_id)

        base = state.budget.steps * 1000
        usage = state.budget
        if self.cost_meter is not None:
            self.cost_meter.rebase(
                usage.cost_usd, unpriced=usage.cost_unpriced
            )  # a resumed run continues from its stored spend
        t_node = self._clock()
        attempted: set[str] = set()
        acc = _Acc()
        self._adopt_stored_steps(tree, state, acc)
        if self.orchestrator_loop is not None:
            outcome = self.orchestrator_loop(
                self, state, acc, base=base, usage=usage, t_node=t_node
            )
            attempted.update(outcome.skip)
            if not outcome.fallback:
                return self._finish(state, acc, question=outcome.pause_question)
            tree = self.plans.get_current(self.run_id) or tree
        for wave in range(self.config.max_waves):
            tree = self.plans.get_current(self.run_id) or tree
            ready = [s for s in next_ready_steps(tree) if s.id not in attempted]
            if not ready:
                break
            spent = usage.model_copy(
                update={
                    "tokens": usage.tokens + acc.tokens,
                    "elapsed_s": usage.elapsed_s + (self._clock() - t_node),
                    **self._cost_update(usage),
                }
            )
            more = [
                st
                for st in tree.steps
                if st.status is StepStatus.PENDING
                and st.id not in attempted
                and st.id not in {r.id for r in ready[: self.config.max_investigators]}
            ]
            last_wave = wave + 1 >= self.config.max_waves or not more
            sub = carve_sub_budgets(
                len(ready), self.config, self.budgets, spent, release_reserve=last_wave
            )
            if sub.note:
                acc.errors.append(f"fan-out: {sub.note}")
            if sub.launch == 0:
                break
            chosen = ready[: sub.launch]
            attempted.update(s.id for s in chosen)
            settled, unlaunched = self._run_wave(chosen, tree, state, sub, base, wave, len(ready))
            attempted.difference_update(s.id for s in unlaunched)
            if unlaunched:
                acc.errors.append(
                    f"fan-out: token or cost budget ran low, {len(unlaunched)} step(s) not started"
                )
            self._collect(settled, acc)
            if self._cancelled_flag or (unlaunched and not settled):
                break
        return self._finish(state, acc)

    def _cost_update(self, usage: BudgetUsage) -> dict[str, Any]:
        """Dollars spent so far, including what earlier waves of this node cost (graph state
        only learns of it when the node returns)."""
        m = self.cost_meter
        if m is None:
            return {}
        return {
            "cost_usd": max(usage.cost_usd, m.spent()),
            "cost_unpriced": usage.cost_unpriced or m.unknown,
        }

    def _agent_cost(self, t: _Ticket) -> float:
        return self.cost_meter.agent_spent(t.agent_id) if self.cost_meter is not None else 0.0

    # -- clarification during Execute -----------------------------------------------------
    def can_pause(self) -> bool:
        """May a question of the orchestrator agent pause the graph? Needs an interactive run
        and the event log (the question and the answer are events, so a resume finds them)."""
        return self.interactive and self.sink is not None

    def objective_for(self, state: GraphState) -> str:
        """The objective investigators and the orchestrator see: `state.objective`, with the
        `Clarifications` section once the user has answered a question asked during Execute."""
        return self._objective or state.objective

    def _absorb_answer(self, state: GraphState) -> None:
        """First thing in Execute: when the graph resumed after this node asked a question, the
        answer (`state.clarification_answer`) goes into the clarified objective once, as a
        `Clarifications` line, and every ticket of this pass sees it."""
        self._objective = None
        if self.sink is None:
            return
        pending = pending_execute_question(self.sink, self.run_id)
        if (
            pending is not None
            and state.phase is Phase.EXECUTE  # the node before this one was Execute: it asked
            and state.clarification_answer is not None
        ):
            record_execute_answer(
                self.sink,
                self.run_id,
                pending[0],
                pending[1],
                state.clarification_answer,
                state.objective,
            )
        clarified = load_execute_clarified(self.sink, self.run_id, answered_only=True)
        if clarified is not None:
            self._objective = clarified.objective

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

    def _ticket(
        self,
        step: PlanStep,
        tree: PlanTree,
        state: GraphState,
        budget: AgentBudget,
        base: int,
        wave: int,
        index: int,
    ) -> _Ticket:
        brief = self.brief_builder(step, tree, self.objective_for(state), budget)
        invocation = base + wave * MAX_WAVE_SLOTS + index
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
        ctx = AgentContext(
            run_id=self.run_id,
            agent_run_id=row.id,
            invocation=invocation,
            ledger=InMemoryFindingsLedger(),
            run_ledger=self.ledger,
            token=CancelToken(),
        )
        return _Ticket(step, row.id, brief, invocation, ctx)

    # -- one wave -------------------------------------------------------------------------
    def _work(self, t: _Ticket) -> _Done:
        """Runs on a pool thread. Never raises: the node thread classifies the outcome."""
        if t.ctx.token.cancelled:  # cancelled while queued
            return _Done(started=False)
        t.started_at = self._clock()
        try:
            with agent_scope(t.agent_id), cancel_scope(t.ctx.token), cost_scope(self.cost_meter):
                if self.cost_meter is not None:  # the investigator's share of the dollars
                    self.cost_meter.set_agent_cap(t.agent_id, t.brief.budget.max_cost_usd)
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

    def _run_wave(
        self,
        steps: Sequence[PlanStep],
        tree: PlanTree,
        state: GraphState,
        sub: SubBudgets,
        base: int,
        wave: int,
        n_ready: int,
    ) -> tuple[list[_Settled], list[PlanStep]]:
        """Run the steps on the pool. Investigators are started as slots free up and are granted
        tokens and time then, from what the finished ones left over. Returns the settled runs and
        the steps never started (the pool ran too low)."""
        cfg = self.config

        def new_pool() -> ThreadPoolExecutor:
            return ThreadPoolExecutor(
                max_workers=cfg.max_parallel, thread_name_prefix=f"fanout-{self.run_id[:12]}"
            )

        executor = new_pool()
        pools = [executor]  # a pool whose worker was abandoned is replaced, never reused
        tokens = _TokenPool(sub.pool_tokens, sub.pool_usd)
        deadline = self._clock() + sub.pool_seconds
        queue: list[tuple[int, PlanStep]] = list(enumerate(steps))
        all_steps = list(queue)
        unlaunched: list[PlanStep] = []
        futures: dict[Future[_Done], _Ticket] = {}
        pending: set[Future[_Done]] = set()
        settled: list[_Settled] = []
        launches = 0
        abandoned = False
        with self._active_lock:  # `cancel_investigation` can reach these until they have a ticket
            self._waiting.update(st.id for _, st in queue)

        def settle(t: _Ticket, done: _Done, *, gone: bool = False) -> None:
            with self._active_lock:
                self._active.pop(t.agent_id, None)
            s = self._settle(t, done, abandoned=gone)
            tokens.give_back(
                t.grant,
                s.result.tokens_used if s.result else 0,
                t.grant_usd,
                self._agent_cost(t),
            )
            settled.append(s)

        def purge() -> None:
            """Steps the orchestrator cancelled while they waited: never started, `cancelled`."""
            with self._active_lock:
                hits = [
                    (i, st, self._cancel_waiting.pop(st.id))
                    for i, st in queue
                    if st.id in self._cancel_waiting
                ]
                self._waiting.difference_update(st.id for _, st, _ in hits)
            for i, st, (reason, detail) in hits:
                queue.remove((i, st))
                t = self._ticket(st, tree, state, AgentBudget(), base, wave, i)
                t.ctx.token.cancel(reason, detail)
                settle(t, _Done(started=False))

        def launch() -> None:
            nonlocal launches
            purge()
            batch: list[_Ticket] = []
            while queue and len(pending) + len(batch) < cfg.max_parallel:
                grant = tokens.grant_for(len(queue), cfg)
                usd = tokens.grant_usd_for(len(queue))
                if grant < cfg.min_agent_tokens or (
                    usd is not None and usd < max(cfg.min_agent_cost_usd, _EPS_USD)
                ):
                    if not pending and not batch:  # nothing will give tokens back
                        unlaunched.extend(st for _, st in queue)
                        queue.clear()
                    break
                i, step = queue.pop(0)
                t = self._ticket(
                    step,
                    tree,
                    state,
                    AgentBudget(
                        max_tokens=grant, max_steps=cfg.per_agent_max_steps, max_cost_usd=usd
                    ),
                    base,
                    wave,
                    i,
                )
                t.grant = grant
                t.grant_usd = usd or 0.0
                with self._active_lock:
                    self._active[t.agent_id] = t
                    self._waiting.discard(step.id)
                    late = self._cancel_waiting.pop(step.id, None)
                if late is not None:  # cancelled between purge and here: it never starts
                    t.ctx.token.cancel(*late)
                t.timeout_s = share_timeout(deadline - self._clock(), len(queue) + 1, cfg)
                tokens.take(grant, t.grant_usd)
                batch.append(t)
            if not batch:
                return
            self._emit(
                EVENT_FAN_OUT_STARTED,
                {
                    "wave": wave,
                    "step_ids": [t.step.id for t in batch],
                    "agent_run_ids": [t.agent_id for t in batch],
                    "max_parallel": cfg.max_parallel,
                    "sub_budget": batch[0].brief.budget.model_dump(),
                    "timeout_s": round(batch[0].timeout_s, 3),
                    "deferred": n_ready - len(steps),
                },
                key=f"fanout:{base}:{wave}:started" + (f":{launches}" if launches else ""),
            )
            launches += 1
            for t in batch:
                f = executor.submit(self._work, t)
                futures[f] = t
                pending.add(f)

        try:
            launch()
            while pending or queue:
                done, pending = wait(
                    pending, timeout=cfg.poll_interval_s, return_when=FIRST_COMPLETED
                )
                for f in done:
                    settle(futures[f], f.result())
                if not self._cancelled_flag and self._cancelled():
                    self._cancelled_flag = True
                    for f in list(pending):
                        t = futures[f]
                        t.stop_requested_at = self._clock()
                        t.ctx.token.cancel(CancelReason.USER)
                        if f.cancel():  # never started
                            pending.discard(f)
                            settle(t, _Done(started=False))
                if self._cancelled_flag:
                    # steps not started get a cancelled agent run, so the tree shows them
                    for i, step in queue:
                        t = self._ticket(step, tree, state, AgentBudget(), base, wave, i)
                        t.ctx.token.cancel(CancelReason.USER)
                        settle(t, _Done(started=False))
                    queue.clear()
                else:
                    launch()
                now = self._clock()
                for f in list(pending):
                    t = futures[f]
                    if (
                        t.started_at is not None
                        and not t.timed_out
                        and not t.ctx.token.cancelled
                        and now - t.started_at > t.timeout_s
                    ):
                        t.stop_requested_at = now
                        # first reason wins: an orchestrator cancel that got in between is not
                        # a timeout
                        t.timed_out = t.ctx.token.cancel(
                            CancelReason.TIMEOUT, f"after {t.timeout_s:g}s"
                        )
                    elif (
                        t.started_at is not None and not t.ctx.token.cancelled and now > deadline
                    ):  # the wave's time pool is spent: nothing it draws from is left
                        t.stop_requested_at = now
                        t.ctx.token.cancel(CancelReason.BUDGET, "wave time pool used up")
                    if t.ctx.token.cancelled and t.stop_requested_at is None:
                        t.stop_requested_at = now  # cancelled from outside (cancel_investigation)
                    if (
                        t.stop_requested_at is not None
                        and now - t.stop_requested_at > cfg.stop_grace_s
                    ):  # does not honour stop: give up on the thread (documented limitation)
                        pending.discard(f)
                        abandoned = True
                        # its worker is stuck for good: later submits get a pool of their own,
                        # or they would queue behind it with no timeout ever applying
                        executor = new_pool()
                        pools.append(executor)
                        settle(t, _Done(started=True), gone=True)
        finally:
            with self._active_lock:
                for _, st in all_steps:
                    self._waiting.discard(st.id)
                    self._cancel_waiting.pop(st.id, None)
            for f in pending:  # only reachable on an unexpected error in the loop above
                f.cancel()
                futures[f].ctx.token.cancel(CancelReason.USER)
            for pool in pools:
                pool.shutdown(wait=not abandoned, cancel_futures=True)
        return settled, unlaunched

    def _settle(self, t: _Ticket, done: _Done, *, abandoned: bool = False) -> _Settled:
        """Finish the agent run and the step, emit the event. Runs on the node thread."""
        if t.timed_out:
            s = _Settled(
                t,
                AgentStatus.FAILED,
                error=f"timed out after {t.timeout_s:g}s"
                + (" (did not stop)" if abandoned else ""),
                fail_class=FailureClass.TIMEOUT_OR_COST,
            )
        elif self._cancelled_flag or (not done.started and t.ctx.token.cancelled):
            s = _Settled(t, AgentStatus.CANCELLED, error="cancelled")
        elif t.ctx.token.cancelled and done.result is None:  # budget or replan cancel
            reason = t.ctx.token.reason or CancelReason.USER
            s = _Settled(t, AgentStatus.CANCELLED, error=f"cancelled ({reason.value})")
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
        if s.result is None and s.status is not AgentStatus.CANCELLED:
            self._record_inconclusive(t, s.error or "failed")
        if t.step_running:
            self._settle_step_failure(s)
        elif self._dropped_before_start(t, s, done):
            self.plans.update_step(
                self.run_id,
                t.step.id,
                StepStatus.CANCELLED,
                caveat=_clip(f"cancelled before it started: {t.ctx.token.detail or 'replan'}", 300),
            )
        if t.ctx.token.cancelled and (s.status is AgentStatus.CANCELLED or t.timed_out):
            self._emit_cancelled(t, s, done, abandoned)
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

    def _dropped_before_start(self, t: _Ticket, s: _Settled, done: _Done) -> bool:
        """The orchestrator dropped this step while it waited: it is `cancelled` for good. A
        run-level cancel or a budget stop leaves the step pending so a resume can run it."""
        return (
            s.status is AgentStatus.CANCELLED
            and not done.started
            and not self._cancelled_flag
            and t.ctx.token.reason is CancelReason.REPLAN
        )

    def _emit_cancelled(self, t: _Ticket, s: _Settled, done: _Done, abandoned: bool) -> None:
        """`investigator_cancelled`: why it was stopped and what was in flight when it was.
        `interrupted` lists the operations the token reached (a running query cancelled at the
        connector, a sandbox process killed); `abandoned` means the thread ignored the stop and
        was given up on after `stop_grace_s`."""
        token = t.ctx.token
        reason = token.reason or CancelReason.USER
        self._emit(
            EVENT_INVESTIGATOR_CANCELLED,
            {
                "step_id": t.step.id,
                "agent_run_id": t.agent_id,
                "reason": reason.value,
                "status": s.status.value,
                "started": done.started,
                "interrupted": [i.as_dict() for i in token.interrupted],
                "abandoned": abandoned,
            },
            key=f"fanout:{t.agent_id}:cancelled",
            agent_id=t.agent_id,
        )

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
            if s.result is None:  # crash or timeout: `_settle` already recorded it as inconclusive
                acc.errors.append(f"step {sid}: investigator {s.error}")
                acc.failed.append(sid)
                continue
            acc.tokens += s.result.tokens_used
            acc.steps += s.result.steps
            partial = to_node_result(GraphState(plan_step_ids=[sid]), s.result)
            refs = self._merge_into_ledger(
                t, partial.findings, acc.errors, s.result, finished=bool(partial.done_step_ids)
            )
            acc.findings.extend(refs)
            usable = bool(partial.done_step_ids and refs)
            if not usable:
                acc.errors.extend(f"step {sid}: {e}" for e in partial.errors)
            if usable:
                acc.done.append(sid)
                self._mark_done(sid, refs)
                if partial.errors:  # a budget / step / stuck stop after a finding: not a failure
                    self._note_stopped_early(t, s.result, partial.errors[0])
            else:
                acc.failed.append(sid)
                reason = partial.errors[0] if partial.errors else "no usable findings"
                self.plans.update_step(
                    self.run_id, sid, StepStatus.FAILED, caveat=_clip(reason, 300)
                )
                self._fail_class[sid] = (
                    FailureClass.TIMEOUT_OR_COST
                    if any(r in reason for r in ("step_cap", "token_budget", "cost_budget"))
                    else FailureClass.SEMANTIC
                )
                # out of budget or nothing recorded: the step is inconclusive, not lost
                self._record_inconclusive(t, reason, s.result)

    def _note_stopped_early(self, t: _Ticket, result: InvestigatorResult, caveat: str) -> None:
        """A step that recorded a finding and was then stopped (budget, steps, stuck) is DONE: the
        stop is a caveat on the step and an event, never a `step_failed` replan."""
        self.plans.update_step(self.run_id, t.step.id, StepStatus.DONE, caveat=_clip(caveat, 300))
        self._emit(
            EVENT_STEP_STOPPED_EARLY,
            {
                "step_id": t.step.id,
                "agent_run_id": t.agent_id,
                "stop_reason": result.stop_reason.value,
                "findings": len(result.findings),
                "tokens": result.tokens_used,
                "caveat": _clip(caveat, 300),
            },
            key=f"fanout:{t.agent_id}:stopped_early",
            agent_id=t.agent_id,
        )

    def _record_inconclusive(
        self, t: _Ticket, reason: str, result: InvestigatorResult | None = None
    ) -> None:
        """A synthetic `inconclusive` finding in the run ledger for a step whose investigator
        crashed, timed out or ran out of budget. It is not added to the graph state (nothing for
        the verifier to check); it keeps the step's outcome in the ledger, reflect and the
        hypothesis bookkeeping. Idempotent per agent run."""
        who = "" if reason.startswith("investigator ") else "investigator "
        # An investigator that ran out of budget after successful queries but recorded nothing:
        # the finding cites those results instead of citing nothing.
        evidence: list[str] = []
        if (
            result is not None
            and not result.findings
            and result.artifact_ids
            and status_for(result) is AgentStatus.BUDGET_EXHAUSTED
        ):
            evidence = result.artifact_ids[-MAX_EVIDENCE:]
            reason = f"{reason}; {len(evidence)} query result(s) were produced but no finding"
        text = _clip(f"step {t.step.id} inconclusive: {who}{reason}", MAX_CLAIM)
        usage = (
            FindingUsage(tokens=result.tokens_used, steps=result.steps, sql_calls=result.sql_calls)
            if result is not None
            else None
        )
        with contextlib.suppress(Exception):  # bookkeeping must not break the pass
            self.ledger.add(
                Finding(
                    id=finding_id(self.run_id, f"inconclusive:{t.agent_id}"),
                    run_id=self.run_id,
                    claim=text,
                    evidence_artifact_ids=evidence,
                    caveat=_clip(reason, MAX_CAVEAT),
                    confidence="low",
                    agent=SYNTHETIC_AGENT,
                    phase="execute",
                    status="inconclusive",
                    suggested_followups=["retry the step or test the hypothesis another way"],
                    usage=usage,
                    step_id=t.step.id,
                )
            )

    def _finish(self, state: GraphState, acc: _Acc, *, question: str | None = None) -> NodeResult:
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
        ask: dict[str, Any] = {}
        if question is not None and self.sink is not None:
            # The graph pauses on this; the answer comes back through `_absorb_answer`.
            record_execute_question(
                self.sink, self.run_id, state.clarification_rounds + 1, question
            )
            ask = {"needs_clarification": True, "clarification_question": _clip(question, MAX_TEXT)}
        return NodeResult(
            findings=acc.findings,
            done_step_ids=acc.done,
            tokens_used=acc.tokens,
            errors=acc.errors[:_MAX_ERRORS],
            **ask,
        )

    def _merge_into_ledger(
        self,
        t: _Ticket,
        refs: Sequence[FindingRef],
        errors: list[str],
        result: InvestigatorResult | None = None,
        *,
        finished: bool = True,
    ) -> list[FindingRef]:
        """Copy the agent's private findings into the run ledger, tagged with the step and (when
        the finding has none) the agent's usage, split evenly. Refs the ledger does not know
        (a runner that returned a ref it never recorded) are dropped and reported. With
        `finished=False` (the attempt failed) the findings are stored but not step-scoped: a
        resume treats step-scoped findings as proof the step finished."""
        own = t.ctx.ledger.list(self.run_id)
        stamped: list[Finding] = []
        for i, f in enumerate(own):
            upd: dict[str, Any] = {}
            if f.step_id is None:
                upd["step_id"] = t.step.id
            if f.usage is None and result is not None:
                n = len(own)
                upd["usage"] = FindingUsage(
                    tokens=result.tokens_used // n + (result.tokens_used % n if i == 0 else 0),
                    steps=result.steps // n + (result.steps % n if i == 0 else 0),
                    sql_calls=result.sql_calls // n + (result.sql_calls % n if i == 0 else 0),
                )
            stamped.append(f.model_copy(update=upd) if upd else f)
            self._pass_findings.append(f.id)
        if finished and isinstance(self.ledger, StepScopedLedger):
            self.ledger.add_for_step(stamped, t.step.id)  # one transaction, tagged with the step
        else:
            for f in stamped:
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
        """Run the real verify, update the hypotheses, then feed the outcome to `evaluate_replan`.

        After the inner verify, an open hypothesis whose steps have all settled and whose
        findings are all refuted (and verified: a step the verifier rejected is no result)
        becomes REFUTED (`update_hypothesis`): a result, not a failure. Then:

        - the verifier's own REPLAN (or RETRY_EXECUTE) verdict is kept. For REPLAN the trigger
          (`finding_rejected`) is evaluated and logged so the planner gets the reason;
        - on PASS, a failed step with attempts left goes back to pending and the verdict becomes
          RETRY_EXECUTE;
        - otherwise `evaluate_replan` sees the failed steps out of attempts, the refuted
          hypotheses and the findings tagged `schema_assumption_invalid`. Its REPLAN verdict
          routes to Plan with the reason (`replan_decision`); when replanning is blocked
          (`max_replans`, low budget) the run proceeds to the report and the reason is recorded
          as an error and a `replan_blocked` event.
        """

        def verify(state: GraphState, /) -> NodeResult:
            result = inner(state)
            tree = self.plans.get_current(self.run_id)
            if tree is None:
                return result
            tree = self._refute_hypotheses(tree)
            verdict = result.verdict or Verdict.PASS
            if verdict is Verdict.RETRY_EXECUTE:
                return result
            if verdict is Verdict.REPLAN:
                self._log_inner_replan(state, tree)
                return result
            failed = [s for s in tree.steps if s.status is StepStatus.FAILED]
            retry = [s for s in failed if s.attempts < self.replan_policy.max_step_attempts]
            spent = [s for s in failed if s.attempts >= self.replan_policy.max_step_attempts]
            if spent or not retry:
                return self._replan_or_report(state, result, tree, spent)
            for s in retry:
                self.plans.update_step(self.run_id, s.id, StepStatus.PENDING)
            return result.model_copy(update={"verdict": Verdict.RETRY_EXECUTE})

        return verify

    # -- hypotheses -----------------------------------------------------------------------
    def _belongs(self, f: Finding, step: PlanStep) -> bool:
        if f.step_id is not None:
            return f.step_id == step.id
        return bool(set(f.evidence_artifact_ids) & set(step.artifact_ids))

    def _refute_hypotheses(self, tree: PlanTree) -> PlanTree:
        """Mark REFUTED each open hypothesis that has work behind it, nothing left pending, and
        only verified refuting findings. A failed, rejected or inconclusive step keeps it open:
        no (verified) evidence is not evidence against."""
        findings = [f for f in self.ledger.list(self.run_id) if f.agent != SYNTHETIC_AGENT]
        changed = False
        for h in tree.hypotheses:
            if h.status is not HypothesisStatus.OPEN:
                continue
            steps = [
                s
                for s in tree.steps
                if s.hypothesis_id == h.id
                and s.status not in (StepStatus.SKIPPED, StepStatus.CANCELLED)
            ]
            if not steps or any(
                s.status in (StepStatus.PENDING, StepStatus.RUNNING) for s in steps
            ):
                continue
            against: list[bool] = []  # per finding / step: does it count against h?
            for s in steps:
                if s.status in (StepStatus.REJECTED, StepStatus.FAILED):
                    # no verified result: a rejected finding says the claim was wrong or its
                    # numbers did not reproduce, not that the hypothesis is false
                    against.append(False)
                else:
                    own = [f for f in findings if self._belongs(f, s)]
                    against.extend(f.status == "refuted" for f in own) if own else against.append(
                        False
                    )
            if not all(against):
                continue
            self.plans.update_hypothesis(self.run_id, h.id, HypothesisStatus.REFUTED)
            changed = True
            self._emit(
                EVENT_HYPOTHESIS_REFUTED,
                {"hypothesis_id": h.id, "steps": [s.id for s in steps]},
                key=f"fanout:hypothesis:{h.id}:refuted",
            )
        return (self.plans.get_current(self.run_id) or tree) if changed else tree

    def _schema_notes(self) -> list[SchemaNote]:
        """Findings of the latest Execute pass that report a wrong schema assumption."""
        notes: list[SchemaNote] = []
        for fid in dict.fromkeys(self._pass_findings):
            f = self.ledger.get(self.run_id, fid)
            if f is not None and has_schema_tag(f.caveat, *f.suggested_followups):
                notes.append(SchemaNote(f.id, f.step_id, _clip(f.caveat or f.claim, 200)))
        return notes

    def _log_inner_replan(self, state: GraphState, tree: PlanTree) -> None:
        """The verifier chose REPLAN: evaluate and log the trigger so the planner has its reason.

        A REPLAN with no rejected step is not a rejected finding: it is the verifier finding
        nothing to re-run (steps that failed or ended without a finding). The reason then names
        those steps and their caveats, and the trigger is `step_failed`."""
        rejected = [s for s in tree.steps if s.status is StepStatus.REJECTED]
        failed = [s for s in tree.steps if s.status is StepStatus.FAILED]
        stalled = not rejected and bool(failed)
        why = "; ".join(f"{s.id}: {s.caveat or 'rejected'}" for s in rejected[:3])
        verdict = evaluate_replan(
            tree,
            policy=self.replan_policy,
            budget_config=self.budgets,
            usage=state.budget,
            replans_done=count_replans(self.plans.list_revisions(self.run_id)),
            verdict=Verdict.REPLAN,
            rejected_step_ids=dependents_of(tree, [s.id for s in rejected]),
            verdict_reason=why or "the verifier asked for a replan",
            schema_notes=self._schema_notes(),
        )
        if (
            stalled
            and verdict.decision is not None
            and verdict.decision.trigger is ReplanTrigger.FINDING_REJECTED
        ):
            detail = "; ".join(f"{s.id}: {s.caveat or 'failed'}" for s in failed[:3])
            decision = ReplanDecision(
                trigger=ReplanTrigger.STEP_FAILED,
                reason=_clip(f"no usable finding from the executed steps ({detail})", 300),
                affected_step_ids=[s.id for s in failed][:30],
            )
            verdict = verdict.model_copy(update={"decision": decision})
        if verdict.choice is ReplanChoice.REPLAN:  # the verdict itself stays the verifier's
            emit_replan_verdict(self.sink, self.run_id, verdict, rev=tree.rev)
            self._decision = verdict.decision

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
            replans_done=count_replans(self.plans.list_revisions(self.run_id)),
            step_failures=failures,
            schema_notes=self._schema_notes(),
        )
        emit_replan_verdict(self.sink, self.run_id, verdict, rev=rev)
        if verdict.choice is ReplanChoice.REPLAN:
            self._decision = verdict.decision
            return result.model_copy(update={"verdict": Verdict.REPLAN})
        if verdict.choice is ReplanChoice.PARTIAL and verdict.blocked_by is not None:
            what = (
                f"not replanning failed steps: {', '.join(s.id for s in spent)}"
                if spent
                else f"not replanning ({verdict.decision.trigger.value})"
                if verdict.decision
                else "not replanning"
            )
            note = f"replan blocked ({verdict.blocked_by.value}): {what}"
            return result.model_copy(update={"errors": [*result.errors, note]})
        return result


__all__ = [
    "EVENT_COLLECTED",
    "EVENT_FAN_OUT_STARTED",
    "EVENT_INVESTIGATOR_FINISHED",
    "EVENT_INVESTIGATOR_STARTED",
    "EVENT_ORCH_CLARIFICATION",
    "EVENT_ORCH_DECISION",
    "EVENT_ORCH_STARTED",
    "EVENT_ORCH_STOPPED",
    "EVENT_STEP_STOPPED_EARLY",
    "AgentContext",
    "FanOut",
    "FanOutConfig",
    "InvestigatorRunner",
    "OrchestratorLoop",
    "OrchestratorOutcome",
    "SubBudgets",
    "carve_sub_budgets",
    "default_brief",
    "make_investigator_runner",
]
