"""`build_pipeline`: assemble the real nodes into the orchestrator graph.

Every external dependency is an argument, so the whole run works offline with fakes:

  connector            `Connector` (Spark files/JDBC in production, anything else in tests)
  chat_model_factory   `caller label -> BaseChatModel` ("plan", "text2sql"); wrap with
                       `ManagedChatModel` for retries and usage accounting in production
  artifact_store       where capped result sets are stored
  plan_repo, sink, checkpointer, budgets   default to in-memory implementations

The graph is built per run because the plan repository and the event sink are keyed by run id
(the node contract `GraphState -> NodeResult` carries no run id).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from dataworker.clarify import AmbiguityDetector, ClarificationFlow
from dataworker.connectors import Connector
from dataworker.db.models import EventType
from dataworker.events import EventCallbackHandler, EventSink, InMemoryEventSink
from dataworker.execution import ArtifactStore, ExecutionLimits, SafeExecutor
from dataworker.investigator.ledger import FindingsLedger, InMemoryFindingsLedger
from dataworker.memory import MemoryManager
from dataworker.orchestrator import (
    BudgetConfig,
    GraphState,
    Node,
    OrchestratorNodes,
    build_graph,
    get_graph_state,
    resume_input,
)
from dataworker.pipeline.events import (
    EVENT_RUN_STARTED,
    PIPELINE_NODE,
    emit,
    unique_step,
)
from dataworker.pipeline.memory import MemoryPlanner
from dataworker.pipeline.nodes import PipelineParts, make_nodes
from dataworker.planning import InMemoryPlanRepository, Planner, PlanRepository
from dataworker.runs import RunManager, memory_checkpointer
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import FewShotStore, SchemaLinker, SemanticLayer
from dataworker.verification import CheckConfig, LlmCritic

ChatModelFactory = Callable[[str], BaseChatModel]
PLAN_CALLER = "plan"
SQL_CALLER = "text2sql"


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
    ) -> None:
        self.run_id = run_id
        self.graph = graph
        self.sink = sink
        self.plan_repo = plan_repo
        self.artifact_store = artifact_store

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
        graph_input = {"objective": objective}
        if manager is not None:
            manager.run_graph(self.run_id, self.graph, graph_input)
        else:
            self.graph.invoke(graph_input, self.config)
        return self._result()

    def answer(self, answer: str, *, manager: RunManager | None = None) -> PipelineResult:
        """Deliver the user's reply to a paused clarification and continue the run."""
        if manager is not None:
            manager.answer(self.run_id, self.graph, answer)
        else:
            self.graph.invoke(resume_input(answer), self.config)
        return self._result()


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
    """
    sink = sink if sink is not None else InMemoryEventSink()
    repo = plan_repo if plan_repo is not None else InMemoryPlanRepository()
    plan_model = _with_events(chat_model_factory, PLAN_CALLER, sink, run_id)
    sql_model = _with_events(chat_model_factory, SQL_CALLER, sink, run_id)
    executor = SafeExecutor(
        connector, SchemaCatalog.from_connector(connector), artifact_store, limits
    )
    planner = (
        Planner(plan_model, max_steps=max_plan_steps)
        if memory is None
        else MemoryPlanner(
            plan_model,
            max_steps=max_plan_steps,
            manager=memory,
            workspace_id=memory_workspace_id,
            budget_tokens=memory_budget_tokens,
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
        ledger=ledger if ledger is not None else InMemoryFindingsLedger(),
        critic=critic,
        check_config=check_config,
        clarification=clarification,
        memory=memory,
        memory_workspace_id=memory_workspace_id if memory is not None else None,
        memory_budget_tokens=memory_budget_tokens,
    )
    nodes: OrchestratorNodes = make_nodes(
        parts,
        understand=understand,
        clarify=clarify,
        reflect=reflect(parts) if reflect is not None else None,
    )
    flow: ClarificationFlow | None = None
    if clarification and understand is None and clarify is None:
        flow = ClarificationFlow(
            sink,
            AmbiguityDetector(semantic, clarify_model, defaults=clarify_defaults),
            interactive=interactive,
            layer=semantic,
        )
        nodes = flow.nodes(nodes)
    graph = build_graph(
        nodes,
        budgets,
        checkpointer if checkpointer is not None else memory_checkpointer(),
        sink=sink,
        cancel_check=cancel_check,
        clarification_payload=flow.pause_payload if flow is not None else None,
    )
    return Pipeline(
        run_id=run_id, graph=graph, sink=sink, plan_repo=repo, artifact_store=artifact_store
    )
