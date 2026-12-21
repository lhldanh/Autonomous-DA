"""Fan-out wiring for `build_pipeline` (ADA-191, ADA-202): the investigators of the Execute phase
with the toolset registry, the scan budget, the call budgets, the shared SQL cache and the LLM
call queue. See docs/pipeline.md and docs/orchestrator-fanout.md.

One `InvestigatorRunner` (`PipelineInvestigatorRunner`) builds, per investigator:

* a registry: `build_registry` (27 tools) or, with `toolset=False`, the 5-tool minimal one; in both
  cases `record_finding` writes into the investigator's PRIVATE ledger (the fan-out merges it
  into the run ledger in step order);
* a gateway scoped to the agent (`AgentScopedGateway`): tool-call ids are prefixed with the agent
  run id, so two investigators whose model both says `call_0` neither overwrite each other's
  events (idempotency keys) nor collide on finding ids;
* hooks, in order: the investigator's `SqlCallLimit` (`max_sql_calls`), the run-wide
  `ScanBudgetHook`, and a `RunCallBudgetHook` charging the run-wide `TOOL_CALL_LIMITS`;
* its own `RunContext` (per-agent tool budget) and a cancel check wired to the agent's stop event.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Collection
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver

from dataworker.agents import (
    AgentBudget,
    AgentRunRepository,
    InvestigatorBrief,
    run_with_brief,
)
from dataworker.agents.brief import (
    MAX_BRIEF_MEMORIES,
    BriefContextBudget,
    BriefMemory,
    KnownFinding,
    MetricDefinition,
    emit_brief_built,
    schema_for_brief,
    score_brief,
)
from dataworker.context.tokens import DEFAULT_COUNTER
from dataworker.investigator import (
    RunCallBudgetHook,
    build_investigator,
    register_finding_tools,
)
from dataworker.investigator.state import InvestigatorConfig, InvestigatorResult
from dataworker.llm import CostMeter, LlmCallQueue, ManagedChatModel
from dataworker.llm.queue import QueueConfig
from dataworker.llm.retry import RetryPolicy
from dataworker.memory import MemoryActor, MemoryRole
from dataworker.observability import span
from dataworker.orchestrator.budget import BudgetConfig
from dataworker.orchestrator.fanout import (
    SYNTHETIC_AGENT,
    AgentContext,
    FanOut,
    FanOutConfig,
    default_brief,
)
from dataworker.pipeline.config import GIB, PipelineConfig
from dataworker.pipeline.nodes import PipelineParts
from dataworker.planning.models import HypothesisStatus, PlanStep, PlanTree, StepStatus
from dataworker.repair.python_repair import (
    PYTHON_REPAIR_CALLER,
    PythonRepairer,
    enable_python_repair,
)
from dataworker.sandbox.base import Sandbox
from dataworker.text2sql.linking import SchemaSlice
from dataworker.text2sql.text import tokenize
from dataworker.tools import (
    Agent,
    Phase,
    PolicyGateway,
    RunContext,
    ScanBudget,
    ScanBudgetHook,
    ToolBudget,
    ToolOutcome,
    ToolRegistry,
)
from dataworker.tools.sql_tools import register_sql_tools
from dataworker.tools.toolset import ToolsetDeps, build_registry, toolset_budget

log = logging.getLogger(__name__)

INVESTIGATOR_CALLER = "investigator"
RECALL_MEMORY = ("recall_memory",)
_MAX_METRICS = 10


class AgentScopedGateway(PolicyGateway):
    """A `PolicyGateway` whose tool-call ids are unique to one investigator."""

    scope: str = ""

    def call(  # type: ignore[override]
        self,
        agent: str,
        phase: Phase | str,
        tool_name: str,
        raw_args: Any,
        run_ctx: RunContext,
        *,
        call_id: str | None = None,
    ) -> ToolOutcome:
        scoped = f"{self.scope}.{call_id}" if call_id and self.scope else call_id
        return super().call(agent, phase, tool_name, raw_args, run_ctx, call_id=scoped)


# -- LLM queue ------------------------------------------------------------------------------
_queues: dict[tuple[Any, ...], LlmCallQueue] = {}
_queues_lock = threading.Lock()


def queue_for(config: PipelineConfig, retry: RetryPolicy | None = None) -> LlmCallQueue | None:
    """The process-wide `LlmCallQueue` for these limits (one per distinct setting), or None when
    `llm_max_concurrency` is 0. Shared across runs on purpose: the provider's limits are too."""
    if config.llm_max_concurrency <= 0:
        return None
    key = (
        config.llm_max_concurrency,
        config.llm_requests_per_minute,
        config.llm_tokens_per_minute,
        config.llm_queue_max_wait_s,
    )
    with _queues_lock:
        queue = _queues.get(key)
        if queue is None:
            queue = _queues[key] = LlmCallQueue(
                QueueConfig(
                    max_concurrent=config.llm_max_concurrency,
                    requests_per_minute=config.llm_requests_per_minute,
                    tokens_per_minute=config.llm_tokens_per_minute,
                    max_wait_s=config.llm_queue_max_wait_s,
                    retry=retry or RetryPolicy(),
                )
            )
        return queue


def reset_queues() -> None:
    with _queues_lock:
        _queues.clear()


def with_queue(model: BaseChatModel, queue: LlmCallQueue | None) -> BaseChatModel:
    """`model` routed through `queue` when it is a `ManagedChatModel` without one (fakes and
    bare models are returned as they are)."""
    if queue is None or not isinstance(model, ManagedChatModel) or model.queue is not None:
        return model
    return model.model_copy(update={"queue": queue})


# -- brief ----------------------------------------------------------------------------------
_MAX_KNOWN = 5
_MEMORY_CONTENT = 300
_RELEVANT_STATUSES = ("supported", "refuted", "inconclusive")


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def without_tools(registry: ToolRegistry, names: Collection[str]) -> ToolRegistry:
    """A copy of `registry` that does not have the tools in `names`."""
    out = ToolRegistry()
    for spec in registry.list():
        if spec.name not in names:
            out.register(spec)
    return out


class BriefAssembler:
    """`BriefBuilder` for the pipeline: `default_brief` plus everything an investigator needs from
    the orchestrator side (plan section 6): the schema slice the linker picks for the hypothesis
    (table ids, within the schema token budget), the metric definitions the step mentions, the
    approved memories relevant to it (only with `config.brief_memory`), the findings of this run
    that bear on it (read again at every call, so each wave sees the latest), the SQL-call cap,
    constraints and do-nots derived from the plan step and budgets, and a stop condition.

    `schema_for(brief)` returns the slice the runner passes to `run_with_brief`."""

    def __init__(self, parts: PipelineParts, config: PipelineConfig) -> None:
        self.parts = parts
        self.config = config
        self._slices: dict[str, SchemaSlice] = {}
        self._lock = threading.Lock()

    # -- schema --------------------------------------------------------------------------------
    @staticmethod
    def _schema_query(brief: InvestigatorBrief) -> str:
        return f"{brief.hypothesis or ''}\n{brief.question}".strip()

    def schema_for(self, brief: InvestigatorBrief) -> SchemaSlice | None:
        """The linker's slice for this brief's hypothesis and question, cut to the schema token
        budget (best tables first); None without a linker or without a match."""
        linker = self.parts.linker
        if linker is None:
            return None
        query = self._schema_query(brief)
        with self._lock:
            cached = self._slices.get(query)
        if cached is None:
            full = linker.link(query)
            kept, used = [], 0
            for t in full.tables:  # the linker returns them best first
                cost = DEFAULT_COUNTER.count(SchemaSlice(tables=[t]).render())
                if kept and used + cost > self.config.brief_schema_tokens:
                    continue
                kept.append(t)
                used += cost
            names = {t.name.lower() for t in kept}
            joins = [
                j
                for j in full.joins
                if j.left.split(".")[0].lower() in names and j.right.split(".")[0].lower() in names
            ]
            cached = full.model_copy(update={"tables": kept, "joins": joins})
            with self._lock:
                self._slices[query] = cached
        return cached if cached.tables else None

    # -- memories ------------------------------------------------------------------------------
    def _memories(self, query: str) -> list[BriefMemory]:
        p, c = self.parts, self.config
        if not c.brief_memory or p.memory is None or p.memory_workspace_id is None:
            return []
        out: list[BriefMemory] = []
        with contextlib.suppress(Exception):  # memory is an aid: a failure never blocks a brief
            got = p.memory.retrieve(
                p.memory_workspace_id,
                query,
                k=MAX_BRIEF_MEMORIES,
                budget_tokens=c.brief_memory_tokens,
                actor=MemoryActor(
                    role=MemoryRole.INVESTIGATOR,
                    workspace_id=p.memory_workspace_id,
                    run_id=p.run_id,
                ),
                run_id=p.run_id,
            )
            used = 0
            for r in got:
                m = r.memory
                item = BriefMemory(
                    id=m.id[:64],
                    kind=m.kind.value,
                    key=m.key[:120],
                    content=_clip(m.content, _MEMORY_CONTENT),
                    confidence=min(1.0, max(0.0, m.confidence)),
                )
                cost = DEFAULT_COUNTER.count(
                    f"[{item.id}] [{item.kind}] {item.key}: {item.content}"
                )
                if used + cost > c.brief_memory_tokens:
                    continue
                out.append(item)
                used += cost
        return out

    # -- known findings ------------------------------------------------------------------------
    def _known(self, step: PlanStep, text: str) -> list[KnownFinding]:
        """Findings of this run that share vocabulary with the step (or answered it before),
        most relevant first, refuted ones included: they are what not to redo."""
        want = set(tokenize(text))
        scored: list[tuple[int, int, KnownFinding]] = []
        for i, f in enumerate(self.parts.ledger.list(self.parts.run_id)):
            if f.agent == SYNTHETIC_AGENT or f.status not in _RELEVANT_STATUSES:
                continue
            overlap = len(want & set(tokenize(f.claim)))
            if overlap == 0 and f.step_id != step.id:
                continue
            scored.append(
                (
                    overlap + (3 if f.step_id == step.id else 0),
                    i,
                    KnownFinding(id=f.id[:64], claim=_clip(f.claim, 200), status=f.status),
                )
            )
        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [k for _s, _i, k in scored[:_MAX_KNOWN]]

    # -- the brief -----------------------------------------------------------------------------
    def __call__(
        self, step: PlanStep, tree: PlanTree, objective: str, budget: AgentBudget
    ) -> InvestigatorBrief:
        p, c = self.parts, self.config
        brief = default_brief(step, tree, objective, budget)
        cap = c.max_sql_calls or None
        if cap is not None:
            budget = budget.model_copy(update={"max_sql_calls": cap})
        update: dict[str, Any] = {"budget": budget}
        if p.semantic is not None:
            found = p.semantic.resolve_metrics(f"{step.description} {objective}")
            update["metric_definitions"] = [
                MetricDefinition(
                    name=m.name[:80],
                    definition=f"{m.description}; expression: {m.expression}"[:300],
                )
                for m in found[:_MAX_METRICS]
            ]
        query = f"{brief.hypothesis or ''} {step.description}"
        sliced = self.schema_for(brief.model_copy(update=update))
        if sliced is not None:
            update["schema_slice_ids"] = sliced.table_names[:30]
        update["memories"] = self._memories(query)
        update["known_findings"] = self._known(step, query)
        update["constraints"] = self._constraints(step, tree, budget, bool(update["memories"]))
        feedback = p.retry_feedback.lines_for(step.id, step.description)
        if feedback:  # a retried or replanned question: say why the last result was rejected
            update["constraints"] = [*feedback, *update["constraints"]][:10]
        update["do_not"] = self._do_not(step, tree, bool(update["memories"]))
        update["stop_condition"] = self._stop(brief, budget)
        return brief.model_copy(update=update)

    @staticmethod
    def _constraints(
        step: PlanStep, tree: PlanTree, budget: AgentBudget, has_memory: bool
    ) -> list[str]:
        out = [f"Answer plan step {step.id} only."]
        if step.tool_hint:
            out.append(f"The plan suggests starting with: {step.tool_hint}.")
        if step.depends_on:
            out.append(f"Builds on plan steps: {', '.join(step.depends_on)}.")
        if budget.max_sql_calls is not None:
            out.append(f"At most {budget.max_sql_calls} data queries.")
        if budget.max_steps is not None:
            out.append(f"At most {budget.max_steps} model steps.")
        out.append("Cite only artifact ids returned by your own queries in this run.")
        if has_memory:
            out.append("Memory in this brief is unverified: re-check it before relying on it.")
        return [_clip(x, 200) for x in out][:10]

    @staticmethod
    def _do_not(step: PlanStep, tree: PlanTree, has_memory: bool) -> list[str]:
        others = [
            s.id
            for s in tree.steps
            if s.id != step.id and s.status in (StepStatus.PENDING, StepStatus.RUNNING)
        ]
        out = []
        if others:
            out.append(f"Do not work on other plan steps ({', '.join(others[:6])}).")
        settled = [h for h in tree.hypotheses if h.status is HypothesisStatus.REFUTED]
        if settled:  # answered by verified findings: a result to build on, not to test again
            named = "; ".join(f"{h.id} ({_clip(h.statement, 60)})" for h in settled[:3])
            out.append(f"Do not test the refuted hypotheses again: {named}.")
        if has_memory:
            out.append("Do not look memory up or write it: it is in this brief; suggest only.")
        return [_clip(x, 200) for x in out]

    @staticmethod
    def _stop(brief: InvestigatorBrief, budget: AgentBudget) -> str:
        target = f"hypothesis {brief.hypothesis_id}" if brief.hypothesis_id else "the question"
        caps = ", ".join(
            f"{n} {v}"
            for n, v in (
                ("model steps", budget.max_steps),
                ("tokens", budget.max_tokens),
                ("data queries", budget.max_sql_calls),
            )
            if v is not None
        )
        tail = f" ({caps})" if caps else ""
        return _clip(
            f"{target} is supported or refuted by evidence you cite, or the budget{tail} is "
            "reached; then record what you have (status inconclusive if unsure) and answer.",
            400,
        )


def make_brief_builder(parts: PipelineParts, config: PipelineConfig) -> BriefAssembler:
    """The pipeline's `BriefBuilder` (see `BriefAssembler`)."""
    return BriefAssembler(parts, config)


# -- runner ---------------------------------------------------------------------------------
class PipelineInvestigatorRunner:
    """`InvestigatorRunner`: one investigator per call, built from the run's shared parts."""

    def __init__(
        self,
        parts: PipelineParts,
        config: PipelineConfig,
        model: BaseChatModel,
        *,
        scan_hook: ScanBudgetHook | None = None,
        run_budget: RunContext | None = None,
        sandbox: Sandbox | None = None,
        assembler: BriefAssembler | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        python_repairer: PythonRepairer | None = None,
    ) -> None:
        self.python_repairer = python_repairer  # PIPELINE_PYTHON_REPAIR: None keeps it off
        self.checkpointer = checkpointer  # PIPELINE_INVESTIGATOR_RESUME: None keeps it off
        self.parts = parts
        self.config = config
        self.model = model
        self.scan_hook = scan_hook
        self.run_budget = run_budget
        self.sandbox = sandbox
        self.assembler = assembler or BriefAssembler(parts, config)

    def registry_for(self, ledger: Any, brief: InvestigatorBrief | None = None) -> ToolRegistry:
        """The investigator's tools. A brief that carries memories makes memory read-only through
        the brief: `recall_memory` is taken away (the orchestrator and planner keep theirs), and
        `record_finding` may cite only the memory ids the brief showed."""
        p = self.parts
        shown = tuple(brief.memory_ids) if brief is not None else ()
        if self.config.toolset:
            registry = build_registry(
                ToolsetDeps(
                    executor=p.executor,
                    ledger=ledger,
                    searcher=p.linker.link if p.linker is not None else None,
                    semantic=p.semantic,
                    memory=p.memory,
                    workspace_for_run=(
                        (lambda _run: p.memory_workspace_id) if p.memory is not None else None
                    ),
                    sandbox=self.sandbox,
                    python_ast_gate=self.python_repairer is not None,
                    brief_memory_ids=shown,
                    scratchpad=self.config.scratchpad,
                )
            )
        else:
            registry = ToolRegistry()
            register_sql_tools(registry, p.executor)
            register_finding_tools(registry, ledger, p.store, brief_memory_ids=shown)
        return without_tools(registry, RECALL_MEMORY) if shown else registry

    def _investigator_config(self) -> InvestigatorConfig | None:
        """The base config of this run's investigators; None while every switch is off."""
        flags: dict[str, bool] = {}
        if self.config.stuck_detection:
            flags["stuck_detection"] = True
        if self.config.scratchpad and self.config.toolset:
            flags["scratchpad"] = True
        return InvestigatorConfig(**flags) if flags else None

    def gateway_for(self, registry: ToolRegistry, agent_run_id: str) -> AgentScopedGateway:
        hooks: list[Any] = []
        observers: list[Any] = []
        if self.scan_hook is not None:
            hooks.append(self.scan_hook)
            observers.append(self.scan_hook.observe)
        if self.run_budget is not None:
            hooks.append(RunCallBudgetHook(self.run_budget, Phase.EXECUTE))
        gateway = AgentScopedGateway(registry, self.parts.sink, hooks=hooks, observers=observers)
        gateway.scope = agent_run_id[:15]
        if self.python_repairer is not None:
            gateway = enable_python_repair(gateway, self.python_repairer)
        return gateway

    def __call__(self, brief: InvestigatorBrief, ctx: AgentContext, /) -> InvestigatorResult:
        p = self.parts
        registry = self.registry_for(ctx.ledger, brief)
        schema = self.assembler.schema_for(brief)
        restricted = schema_for_brief(brief, schema)
        tables = len(restricted.tables) if restricted is not None else 0
        emit_brief_built(
            p.sink,
            ctx.run_id,
            brief,
            score_brief(brief, schema_tables=tables),
            agent_run_id=ctx.agent_run_id,
            schema_tables=tables,
        )
        gateway = self.gateway_for(registry, ctx.agent_run_id)
        budget: ToolBudget = (
            toolset_budget(optional=int(self.config.scratchpad))
            if self.config.toolset
            else ToolBudget()
        )
        agent_ctx = RunContext(ctx.run_id, budget=budget)
        investigator = build_investigator(
            self.model,
            gateway,
            lambda _config: agent_ctx,
            sink=p.sink,
            agent=Agent.INVESTIGATOR,
            config=brief.investigator_config(self._investigator_config()),
            cancel_check=lambda _run_id: ctx.should_stop(),
            tool_retrieval_k=(self.config.tool_retrieval_k if self.config.tool_retrieval else None),
            checkpointer=self.checkpointer,
            scratch_ledger=ctx.ledger if self.checkpointer is not None else None,
            context_budgets=self.config.context_budgets(),
        )
        with span(
            "agent_run",
            run_id=ctx.run_id,
            agent_run_id=ctx.agent_run_id,
            agent=Agent.INVESTIGATOR,
            invocation=ctx.invocation,
        ) as sp:
            result = run_with_brief(
                investigator,
                brief,
                run_id=ctx.run_id,
                ledger=ctx.run_ledger,
                schema=schema,
                budget=BriefContextBudget(schema=self.config.brief_schema_tokens),
                invocation=ctx.invocation,
                agent_run_id=ctx.agent_run_id,
            )
            sp.set(
                stop_reason=result.stop_reason.value,
                steps=result.steps,
                tokens=result.tokens_used,
                tool_errors=result.tool_errors,
                findings=len(result.findings),
            )
            if self.config.scratchpad:  # only a count survives the agent run
                sp.set(scratchpad_notes=result.scratchpad_notes)
            sp.status(result.stop_reason.completed)
            return result


def python_repairer_for(
    parts: PipelineParts,
    config: PipelineConfig,
    chat_model_factory: Callable[[str], BaseChatModel],
) -> PythonRepairer | None:
    """The run's Python repairer, or None while `python_repair` is off. Its model comes from the
    pipeline's factory, so its calls pass the LLM queue and the cost meter's admission."""
    if not config.python_repair:
        return None
    return PythonRepairer(
        chat_model_factory(PYTHON_REPAIR_CALLER),
        parts.store,
        sink=parts.sink,
        max_attempts=config.python_repair_max_attempts,
    )


def build_fanout(
    parts: PipelineParts,
    config: PipelineConfig,
    *,
    chat_model_factory: Callable[[str], BaseChatModel],
    agents: AgentRunRepository,
    budgets: BudgetConfig | None,
    cancel_check: Callable[[str], bool] | None,
    queue: LlmCallQueue | None,
    sandbox: Sandbox | None = None,
    cost_meter: CostMeter | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> FanOut:
    model = with_queue(chat_model_factory(INVESTIGATOR_CALLER), queue)
    scan_hook: ScanBudgetHook | None = None
    if config.scan_budget_bytes > 0:
        scan_hook = ScanBudgetHook(
            parts.connector,
            ScanBudget(
                max_bytes_per_query=min(10 * GIB, config.scan_budget_bytes),
                max_bytes_per_run=config.scan_budget_bytes,
            ),
            tools=("execute_sql",),
        )
    run_budget = (
        RunContext(
            parts.run_id,
            budget=toolset_budget(
                optional=config.max_investigators_per_wave if config.scratchpad else 0
            ),
        )
        if config.toolset
        else None
    )
    assembler = make_brief_builder(parts, config)
    runner = PipelineInvestigatorRunner(
        parts,
        config,
        model,
        scan_hook=scan_hook,
        run_budget=run_budget,
        sandbox=sandbox,
        assembler=assembler,
        checkpointer=checkpointer if config.investigator_resume else None,
        python_repairer=python_repairer_for(parts, config, chat_model_factory),
    )
    return FanOut(
        run_id=parts.run_id,
        plans=parts.repo,
        agents=agents,
        ledger=parts.ledger,
        runner=runner,
        budgets=budgets,
        config=FanOutConfig(
            max_parallel=config.max_parallel_investigators,
            max_investigators=config.max_investigators_per_wave,
            timeout_s=config.investigator_timeout_s,
        ),
        sink=parts.sink,
        cancel_check=cancel_check,
        brief_builder=assembler,
        cost_meter=cost_meter,
    )


__all__ = [
    "INVESTIGATOR_CALLER",
    "AgentScopedGateway",
    "BriefAssembler",
    "PipelineInvestigatorRunner",
    "build_fanout",
    "make_brief_builder",
    "python_repairer_for",
    "queue_for",
    "reset_queues",
    "with_queue",
    "without_tools",
]
