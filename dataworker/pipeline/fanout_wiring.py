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

import logging
import threading
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from dataworker.agents import (
    AgentBudget,
    AgentRunRepository,
    InvestigatorBrief,
    run_with_brief,
)
from dataworker.agents.brief import MetricDefinition
from dataworker.investigator import (
    RunCallBudgetHook,
    build_investigator,
    register_finding_tools,
)
from dataworker.investigator.state import InvestigatorResult
from dataworker.llm import LlmCallQueue, ManagedChatModel
from dataworker.llm.queue import QueueConfig
from dataworker.llm.retry import RetryPolicy
from dataworker.observability import span
from dataworker.orchestrator.budget import BudgetConfig
from dataworker.orchestrator.fanout import (
    AgentContext,
    BriefBuilder,
    FanOut,
    FanOutConfig,
    default_brief,
)
from dataworker.pipeline.config import GIB, PipelineConfig
from dataworker.pipeline.nodes import PipelineParts
from dataworker.planning.models import PlanStep, PlanTree
from dataworker.sandbox.base import Sandbox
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
def make_brief_builder(parts: PipelineParts, config: PipelineConfig) -> BriefBuilder:
    """`default_brief` plus the SQL-call cap and the metric definitions the step mentions."""
    cap = config.max_sql_calls or None

    def build(
        step: PlanStep, tree: PlanTree, objective: str, budget: AgentBudget
    ) -> InvestigatorBrief:
        brief = default_brief(step, tree, objective, budget)
        update: dict[str, Any] = {}
        if cap is not None:
            update["budget"] = budget.model_copy(update={"max_sql_calls": cap})
        if parts.semantic is not None:
            found = parts.semantic.resolve_metrics(f"{step.description} {objective}")
            update["metric_definitions"] = [
                MetricDefinition(
                    name=m.name[:80],
                    definition=f"{m.description}; expression: {m.expression}"[:300],
                )
                for m in found[:_MAX_METRICS]
            ]
        return brief.model_copy(update=update) if update else brief

    return build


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
    ) -> None:
        self.parts = parts
        self.config = config
        self.model = model
        self.scan_hook = scan_hook
        self.run_budget = run_budget
        self.sandbox = sandbox

    def registry_for(self, ledger: Any) -> ToolRegistry:
        p = self.parts
        if self.config.toolset:
            return build_registry(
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
                )
            )
        registry = ToolRegistry()
        register_sql_tools(registry, p.executor)
        register_finding_tools(registry, ledger, p.store)
        return registry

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
        return gateway

    def __call__(self, brief: InvestigatorBrief, ctx: AgentContext, /) -> InvestigatorResult:
        p = self.parts
        registry = self.registry_for(ctx.ledger)
        gateway = self.gateway_for(registry, ctx.agent_run_id)
        budget: ToolBudget = toolset_budget() if self.config.toolset else ToolBudget()
        agent_ctx = RunContext(ctx.run_id, budget=budget)
        investigator = build_investigator(
            self.model,
            gateway,
            lambda _config: agent_ctx,
            sink=p.sink,
            agent=Agent.INVESTIGATOR,
            config=brief.investigator_config(),
            cancel_check=lambda _run_id: ctx.should_stop(),
            tool_retrieval_k=(self.config.tool_retrieval_k if self.config.tool_retrieval else None),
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
            sp.status(result.stop_reason.completed)
            return result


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
    run_budget = RunContext(parts.run_id, budget=toolset_budget()) if config.toolset else None
    runner = PipelineInvestigatorRunner(
        parts, config, model, scan_hook=scan_hook, run_budget=run_budget, sandbox=sandbox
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
        brief_builder=make_brief_builder(parts, config),
    )


__all__ = [
    "INVESTIGATOR_CALLER",
    "AgentScopedGateway",
    "PipelineInvestigatorRunner",
    "build_fanout",
    "make_brief_builder",
    "queue_for",
    "reset_queues",
    "with_queue",
]
