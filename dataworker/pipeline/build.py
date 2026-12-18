"""`build_pipeline`: assemble the real nodes into the orchestrator graph.

Every external dependency is an argument, so the whole run works offline with fakes:

  connector            `Connector` (Spark files/JDBC in production, anything else in tests)
  chat_model_factory   `caller label -> BaseChatModel` ("plan", "text2sql"); wrap with
                       `ManagedChatModel` for retries and usage accounting in production
  artifact_store       where capped result sets are stored
  plan_repo, sink, checkpointer, budgets   default to in-memory implementations

`config` (`PipelineConfig`, docs/pipeline.md) switches the optional modules: fan-out, the toolset
registry, scan and call budgets, the shared SQL cache, the LLM call queue, memory and reflect.

The graph is built per run because the plan repository and the event sink are keyed by run id
(the node contract `GraphState -> NodeResult` carries no run id).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from dataworker.agents import AgentRunRepository, InMemoryAgentRunRepository
from dataworker.clarify import AmbiguityDetector, ClarificationFlow
from dataworker.connectors import Connector
from dataworker.context.events import emit_context_built
from dataworker.db.models import AgentStatus, EventType
from dataworker.events import EventCallbackHandler, EventSink, InMemoryEventSink
from dataworker.execution import ArtifactStore, ExecutionLimits, SafeExecutor, SqlResultCache
from dataworker.investigator.ledger import FindingsLedger, InMemoryFindingsLedger
from dataworker.llm import LlmCallQueue, PriceTable, cost_scope
from dataworker.memory import InMemoryMemoryStore, MemoryManager, Reflector
from dataworker.orchestrator import (
    BudgetConfig,
    GraphState,
    Node,
    OrchestratorNodes,
    build_graph,
    get_graph_state,
    resume_input,
)
from dataworker.orchestrator.agent import (
    ORCHESTRATOR_CALLER,
    OrchestratorAgent,
    OrchestratorAgentConfig,
)
from dataworker.orchestrator.fanout import FanOut
from dataworker.pipeline.config import PipelineConfig
from dataworker.pipeline.cost_wiring import (
    effective_budgets,
    guard_nodes,
    make_meter,
    with_cost_meter,
)
from dataworker.pipeline.events import (
    EVENT_PIPELINE_CONFIGURED,
    EVENT_RUN_STARTED,
    PIPELINE_NODE,
    emit,
    unique_step,
)
from dataworker.pipeline.fanout_wiring import build_fanout, queue_for, with_queue
from dataworker.pipeline.memory import MemoryPlanner
from dataworker.pipeline.nodes import PipelineParts, make_nodes
from dataworker.pipeline.reflect import RunEvidenceChecker, reflect_factory
from dataworker.pipeline.verifier_wiring import CRITIC_CALLER, build_verifier
from dataworker.planning import InMemoryPlanRepository, Planner, PlanRepository
from dataworker.planning.critique import PLAN_CRITIC_CALLER, LlmPlanCritic, PlanCritiquer
from dataworker.retrieval import HybridRetrieval, make_hybrid
from dataworker.retrieval.schema import datasource_fingerprint
from dataworker.runs import RunManager, memory_checkpointer
from dataworker.sandbox.base import Sandbox
from dataworker.sql import SchemaCatalog
from dataworker.synthesis import SYNTHESIZER_CALLER, Synthesizer
from dataworker.text2sql import FewShotStore, SchemaLinker, SemanticLayer
from dataworker.verification import CheckConfig, LlmCritic

ChatModelFactory = Callable[[str], BaseChatModel]
PLAN_CALLER = "plan"
SQL_CALLER = "text2sql"
REFLECT_CALLER = "reflect"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    run_id: str
    status: str  # succeeded | partial | paused
    report: str | None
    report_kind: str | None  # "full" | "partial"
    question: str | None = None  # set when status == "paused" (a clarification is pending)
    errors: tuple[str, ...] = ()


class Pipeline:
    """A compiled graph plus the handles a caller needs (events, plan, artifacts)."""

    def __init__(
        self,
        *,
        run_id: str,
        graph: Any,
        sink: EventSink,
        plan_repo: PlanRepository,
        artifact_store: ArtifactStore,
        config: PipelineConfig | None = None,
        fanout: FanOut | None = None,
        agents: AgentRunRepository | None = None,
        cache: SqlResultCache | None = None,
        queue: LlmCallQueue | None = None,
        ledger: FindingsLedger | None = None,
    ) -> None:
        self.run_id = run_id
        self.graph = graph
        self.sink = sink
        self.plan_repo = plan_repo
        self.artifact_store = artifact_store
        self.pipeline_config = config  # None: built without an explicit config (defaults)
        self.fanout = fanout
        self.agents = agents
        self.cache = cache
        self.queue = queue
        self.ledger = ledger

    @property
    def config(self) -> RunnableConfig:
        return {"configurable": {"thread_id": self.run_id}}

    def state(self) -> GraphState:
        return get_graph_state(self.graph, self.run_id)

    def _paused_question(self) -> str | None:
        snapshot = self.graph.get_state(self.config)
        for task in getattr(snapshot, "tasks", ()):
            for it in getattr(task, "interrupts", ()):
                value = getattr(it, "value", None)
                if isinstance(value, dict):
                    return str(value.get("question") or "")
        return None

    def _result(self) -> PipelineResult:
        question = self._paused_question()
        state = self.state()
        if question is not None:
            return PipelineResult(self.run_id, "paused", None, None, question=question)
        status = "partial" if state.report_kind == "partial" else "succeeded"
        return PipelineResult(
            self.run_id, status, state.report, state.report_kind, errors=tuple(state.errors)
        )

    def _finish(self, result: PipelineResult | None) -> None:
        """Close what the run opened (the orchestrator's agent run, the queue's run state)."""
        if result is not None and result.status == "paused":
            return  # the run continues with `answer`
        if self.fanout is not None:
            status = AgentStatus.SUCCEEDED if result is not None else AgentStatus.FAILED
            with contextlib.suppress(Exception):
                self.fanout.finish_orchestrator(status)
        if self.queue is not None:
            self.queue.clear_run(self.run_id)

    def run(
        self,
        objective: str,
        *,
        manager: RunManager | None = None,
        params: dict[str, Any] | None = None,
        run_config: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """Objective in, report out. With a `RunManager` the run is recorded in `analysis_run`
        (status, resume, cancel); without one the graph is simply invoked."""
        if manager is not None:
            # First: the run row must exist before any event can reference it.
            manager.start_run(objective, params=params, run_id=self.run_id, config=run_config)
        emit(
            self.sink,
            self.run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {"kind": EVENT_RUN_STARTED, "objective": objective},
            key=f"{PIPELINE_NODE}:{EVENT_RUN_STARTED}",
        )
        if self.pipeline_config is not None:
            emit(
                self.sink,
                self.run_id,
                EventType.TOOL_RESULT,
                PIPELINE_NODE,
                {"kind": EVENT_PIPELINE_CONFIGURED, **self.pipeline_config.describe()},
                key=f"{PIPELINE_NODE}:{EVENT_PIPELINE_CONFIGURED}",
            )
        graph_input = {"objective": objective}
        result: PipelineResult | None = None
        try:
            if manager is not None:
                manager.run_graph(self.run_id, self.graph, graph_input)
            else:
                self.graph.invoke(graph_input, self.config)
            result = self._result()
            return result
        finally:
            self._finish(result)

    def answer(self, answer: str, *, manager: RunManager | None = None) -> PipelineResult:
        """Deliver the user's reply to a paused clarification and continue the run."""
        result: PipelineResult | None = None
        try:
            if manager is not None:
                manager.answer(self.run_id, self.graph, answer)
            else:
                self.graph.invoke(resume_input(answer), self.config)
            result = self._result()
            return result
        finally:
            self._finish(result)


def _with_events(
    factory: ChatModelFactory, caller: str, sink: EventSink, run_id: str
) -> BaseChatModel:
    """The factory's model with a callback that records every call as an `llm_call` event."""
    model = factory(caller)
    handler = EventCallbackHandler(sink, run_id, caller, step=unique_step())
    return model.model_copy(update={"callbacks": [handler]})


def build_pipeline(
    *,
    run_id: str,
    connector: Connector,
    chat_model_factory: ChatModelFactory,
    artifact_store: ArtifactStore,
    plan_repo: PlanRepository | None = None,
    sink: EventSink | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    budgets: BudgetConfig | None = None,
    limits: ExecutionLimits | None = None,
    linker: SchemaLinker | None = None,
    semantic: SemanticLayer | None = None,
    fewshot: FewShotStore | None = None,
    understand: Node | None = None,
    clarify: Node | None = None,
    cancel_check: Callable[[str], bool] | None = None,
    max_plan_steps: int = 8,
    repair_attempts: int = 3,
    clarification: bool = False,
    interactive: bool = True,
    clarify_defaults: Mapping[str, str] | None = None,
    clarify_model: BaseChatModel | None = None,
    critic: LlmCritic | None = None,
    check_config: CheckConfig | None = None,
    ledger: FindingsLedger | None = None,
    memory: MemoryManager | None = None,
    memory_workspace_id: str = "default",
    memory_budget_tokens: int = 500,
    reflect: Callable[[PipelineParts], Node] | None = None,
    config: PipelineConfig | None = None,
    agent_repo: AgentRunRepository | None = None,
    sandbox: Sandbox | None = None,
    llm_queue: LlmCallQueue | None = None,
    retrieval: HybridRetrieval | None = None,
    prices: PriceTable | None = None,
) -> Pipeline:
    """Wire understand -> (clarify) -> explore -> plan -> execute -> verify -> report.

    Clarification (off by default; ambiguous terms are then only report caveats):
      `clarification=True` wires `ClarificationFlow`. With `interactive=True` the graph pauses
      for the user's answer (`Pipeline.answer`); with `interactive=False` it never pauses and
      applies each term's default, recorded as an assumption. The default of a term is
      `clarify_defaults[term]`, else the `default` of the term in the semantic layer
      (`metrics.json`), else its first candidate. `clarify_model` adds the optional LLM check.
      The resolved objective text and metric definitions go to the planner and the SQL prompts.
      `understand` / `clarify` remain the lower-level injection points (they win over the flow).

    Verification: always L1 deterministic checks over each finding; `critic` adds the L2 LLM
    critic (off by default). `ledger` holds the findings (in memory by default).

    Workspace memory (both off by default, `docs/reflect.md`): `memory` puts the approved
    memories of `memory_workspace_id` (at most `memory_budget_tokens`) in the planner and
    Text-to-SQL prompts as quoted, untrusted data. `reflect` is a factory
    `PipelineParts -> Node` (`pipeline.reflect.reflect_factory`) that fills the Reflect phase,
    which proposes candidate memories through the manager.

    Pipeline switches (`config`, `docs/pipeline.md`; `None` is `PipelineConfig()`, whose defaults
    keep the single-agent path): objects passed explicitly (`memory`, `reflect`, ...) always win
    over the flags, which only decide whether to build a default one.

      fanout        Execute runs one investigator per ready plan step in a bounded thread pool
                    (`dataworker.orchestrator.fanout`). The investigators use
                    `chat_model_factory("investigator")`, which must support tool calls. Their
                    agent runs go to `agent_repo` (in memory by default), `sandbox` backs
                    `execute_python` (without one the tool answers "unavailable").
      orchestrator_tools  with fanout, an orchestrator agent (caller `orchestrator`, so model
                    tiering applies) spawns, collects and cancels investigators through four
                    dispatch tools instead of the fixed waves; a failed or capped loop falls back
                    to the waves (`dataworker.orchestrator.agent`)
      investigator_resume  with fanout, each investigator is compiled with the run's checkpointer
                    on a thread of its own, so a resumed Execute continues an interrupted one
                    from its last node (default off: it restarts, as before)
      toolset       investigators get the 27-tool registry (`build_registry`), per-tool call
                    budgets and, with `scan_budget_bytes`, the `ScanBudgetHook`
      shared_cache  identical SQL of the run's investigators runs and is stored once
      llm_max_concurrency  every `ManagedChatModel` shares one `LlmCallQueue` (`llm_queue`
                    overrides the process-wide one)
      synthesis     a grounded `## Answer` section on top of the final and partial reports
                    (caller `synthesizer`; docs/synthesis.md)
      memory/reflect  build a default in-memory `MemoryManager` / `Reflector` when none is given
    """
    cfg = config if config is not None else PipelineConfig()
    saver = checkpointer if checkpointer is not None else memory_checkpointer()
    sink = sink if sink is not None else InMemoryEventSink()
    repo = plan_repo if plan_repo is not None else InMemoryPlanRepository()
    queue = llm_queue if llm_queue is not None else queue_for(cfg)
    budgets = effective_budgets(budgets, cfg)
    meter = make_meter(budgets, prices, sink, run_id)  # None without a dollar budget

    def model_factory(caller: str) -> BaseChatModel:
        model = with_queue(chat_model_factory(caller), queue)  # a no-op without a queue
        return with_cost_meter(model, meter)  # likewise without a dollar budget

    ledger = ledger if ledger is not None else InMemoryFindingsLedger()
    agents = agent_repo if agent_repo is not None else InMemoryAgentRunRepository()
    if retrieval is None and cfg.retrieval_mode == "hybrid":
        retrieval = make_hybrid()  # EMBEDDING_* / VECTOR_STORE settings
    if memory is None and (cfg.memory or (cfg.reflect and reflect is None)):
        memory = MemoryManager(
            InMemoryMemoryStore(),
            evidence=RunEvidenceChecker(ledger, sink),
            sink=sink,
            hybrid=retrieval.memory if retrieval is not None else None,
        )
    if retrieval is not None and linker is not None and linker.hybrid is None:
        # one vector scope per datasource: runs on different datasources never share rows
        linker.hybrid = retrieval.schema.for_datasource(datasource_fingerprint(connector))
        # (an explicit linker.hybrid wins)
    if reflect is None and cfg.reflect and memory is not None:
        reflector = Reflector(
            memory, model=_with_events(model_factory, REFLECT_CALLER, sink, run_id), sink=sink
        )
        reflect = reflect_factory(reflector, memory_workspace_id)
    if critic is None and cfg.critic and cfg.verify_finding:
        critic = LlmCritic(
            _with_events(model_factory, CRITIC_CALLER, sink, run_id),
            budgets=cfg.context_budgets(),
            on_context=lambda built: emit_context_built(
                sink, run_id, built, node="verify", agent="critic"
            ),
        )
    plan_model = _with_events(model_factory, PLAN_CALLER, sink, run_id)
    sql_model = _with_events(model_factory, SQL_CALLER, sink, run_id)
    cache: SqlResultCache | None = None
    if cfg.fanout and cfg.shared_cache:
        cache = SqlResultCache(
            run_id=run_id, workspace_id=memory_workspace_id, max_entries=cfg.cache_max_entries
        )
    executor = SafeExecutor(
        connector,
        SchemaCatalog.from_connector(connector),
        artifact_store,
        limits,
        result_cache=cache,
        event_sink=sink,
    )
    ctx_budgets = (config or PipelineConfig()).context_budgets()
    planner = (
        Planner(plan_model, max_steps=max_plan_steps, budgets=ctx_budgets)
        if memory is None
        else MemoryPlanner(
            plan_model,
            max_steps=max_plan_steps,
            manager=memory,
            workspace_id=memory_workspace_id,
            budget_tokens=memory_budget_tokens,
            run_id=run_id,
            budgets=ctx_budgets,
        )
    )
    parts = PipelineParts(
        run_id=run_id,
        connector=connector,
        executor=executor,
        repo=repo,
        sink=sink,
        planner=planner,
        plan_model=plan_model,
        sql_model=sql_model,
        linker=linker,
        semantic=semantic,
        fewshot=fewshot,
        repair_attempts=repair_attempts,
        ledger=ledger,
        critic=critic,
        check_config=check_config,
        clarification=clarification,
        memory=memory,
        memory_workspace_id=memory_workspace_id if memory is not None else None,
        memory_budget_tokens=memory_budget_tokens,
        verify_step=cfg.verify_step,
        verify_finding=cfg.verify_finding,
        verify_report=cfg.verify_report,
        agents=agents,
        context_budgets=ctx_budgets,
    )
    if cfg.plan_critique:
        parts.plan_critiquer = PlanCritiquer(
            planner,
            repo,
            run_id,
            rounds=cfg.plan_critique_rounds,
            critic=LlmPlanCritic(_with_events(model_factory, PLAN_CRITIC_CALLER, sink, run_id)),
            max_fan_in=min(max_plan_steps, cfg.max_investigators_per_wave),
            sink=sink,
            on_context=lambda built: emit_context_built(
                sink, run_id, built, node="plan", agent="planner"
            ),
        )
    if cfg.synthesis:
        parts.synthesizer = Synthesizer(
            _with_events(model_factory, SYNTHESIZER_CALLER, sink, run_id),
            budgets=ctx_budgets,
            on_context=lambda built: emit_context_built(
                sink, run_id, built, node="report", agent="synthesizer"
            ),
        )
        parts.cancel_check = cancel_check
    if cfg.verifier_agent and cfg.verify_finding:
        parts.verifier, parts.verifier_ctx = build_verifier(
            parts, cfg, chat_model_factory=model_factory, sandbox=sandbox
        )
    nodes: OrchestratorNodes = make_nodes(
        parts,
        understand=understand,
        clarify=clarify,
        reflect=reflect(parts) if reflect is not None else None,
    )

    def cancelled(rid: str) -> bool:
        hit = cancel_check is not None and cancel_check(rid)
        if hit and queue is not None:
            queue.cancel_run(rid)  # wake this run's calls waiting for a provider slot
        return hit

    if cfg.orchestrator_tools and not cfg.fanout:
        log.warning("orchestrator_tools needs fanout=True; the flag is ignored")
    fan: FanOut | None = None
    if cfg.fanout:
        fan = build_fanout(
            parts,
            cfg,
            chat_model_factory=model_factory,
            agents=agents,
            budgets=budgets,
            cancel_check=cancelled if cancel_check is not None else None,
            queue=queue,
            sandbox=sandbox,
            cost_meter=meter,
            checkpointer=saver,
        )
        parts.replan_source = fan.replan_decision  # the fan-out's replan trigger and reason
        # A question of the orchestrator agent pauses the graph only where the run can ask.
        fan.interactive = interactive and clarification
        if cfg.orchestrator_tools:
            fan.orchestrator_loop = OrchestratorAgent(
                _with_events(model_factory, ORCHESTRATOR_CALLER, sink, run_id),
                config=OrchestratorAgentConfig(max_turns=cfg.orchestrator_max_turns),
                budgets=ctx_budgets,
            )
        nodes = fan.nodes(nodes)
    flow: ClarificationFlow | None = None
    if clarification and understand is None and clarify is None:
        flow = ClarificationFlow(
            sink,
            AmbiguityDetector(semantic, clarify_model, defaults=clarify_defaults),
            interactive=interactive,
            layer=semantic,
        )
        nodes = flow.nodes(nodes)
    if meter is not None:
        nodes = guard_nodes(nodes, meter, sink, run_id)
    with cost_scope(meter):  # the graph's budget tracker charges the meter's dollars
        graph = build_graph(
            nodes,
            budgets,
            saver,
            sink=sink,
            cancel_check=cancelled if cancel_check is not None else None,
            clarification_payload=flow.pause_payload if flow is not None else None,
        )
    return Pipeline(
        run_id=run_id,
        graph=graph,
        sink=sink,
        plan_repo=repo,
        artifact_store=artifact_store,
        config=config,
        fanout=fan,
        agents=agents if fan is not None or parts.verifier is not None else None,
        cache=cache,
        queue=queue,
        ledger=ledger,
    )
