"""Orchestrator toolbox: dispatch tools for the orchestrator agent (`PIPELINE_ORCHESTRATOR_TOOLS`).

Four tools, none of which touches data: ``spawn_investigation``, ``collect_findings``,
``cancel_investigation`` and ``request_clarification``. The handlers only validate and forward to
an ``OrchestratorBackend`` (in production ``dataworker.orchestrator.session.OrchestratorSession``,
backed by ``FanOut``), which owns the bounded parallelism, the budget pool and the cancel tokens.
The gateway still checks role, phase, argument schema and call budget and logs every call like
any other tool. ``collect_findings`` returns structured findings, never an investigator's
transcript. See docs/orchestrator-fanout.md and docs/tools.md.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

from dataworker.orchestrator.phases import Phase
from dataworker.tools.common import StrictArgs, fit_list, fit_text, free_text
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec

TOOLBOX = "orchestration"
MAX_HANDLES = 30
MAX_QUESTION = 300
MAX_REASON = 200
MAX_FINDINGS_SHOWN = 5


class SpawnInvestigationArgs(StrictArgs):
    step_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Id of a ready plan step to investigate (see the plan outline).",
    )
    hypothesis_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Instead of step_id: start the first ready step of this hypothesis.",
    )
    sub_budget_tokens: int | None = Field(
        default=None,
        ge=1,
        le=1_000_000,
        description="Token budget for this investigator; omit for an equal share of the pool. "
        "Must fit the remaining pool and the per-investigator cap. One investigation is 4-6 model "
        "calls of 5-9k tokens: a request below the floor (40000) is raised to it.",
    )
    sub_budget_steps: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Cap on its model calls; omit for the default cap (it can only be lowered).",
    )

    @model_validator(mode="after")
    def _one_target(self) -> SpawnInvestigationArgs:
        if (self.step_id is None) == (self.hypothesis_id is None):
            raise ValueError("give exactly one of step_id or hypothesis_id")
        return self


class SpawnInvestigationResult(BaseModel):
    handle: str
    step_id: str
    hypothesis_id: str
    budget_tokens: int
    budget_steps: int
    budget_usd: float | None = None  # dollar share (only with a dollar budget)
    timeout_s: float
    running: int  # investigators running now, including this one
    max_parallel: int
    spawns_left: int
    pool_tokens_left: int  # spendable tokens still unassigned after this grant
    pool_usd_left: float | None = None  # same, in dollars (None: no dollar budget)


class CollectFindingsArgs(StrictArgs):
    handles: list[str] | None = Field(
        default=None,
        max_length=100,
        description="Handles returned by spawn_investigation (at most "
        f"{MAX_HANDLES}). Omit and set all=true for every one.",
        json_schema_extra={"maxItems": MAX_HANDLES},
    )
    all: bool = Field(default=False, description="Collect every investigation of this run.")
    wait: Literal["none", "any", "all"] = Field(
        default="any",
        description="none: report now. any: wait until one of the running ones finishes. "
        "all: wait for every selected one. The wait is bounded.",
    )

    @model_validator(mode="after")
    def _selection(self) -> CollectFindingsArgs:
        if self.all == bool(self.handles):
            raise ValueError("give either handles or all=true")
        return self


class FindingView(BaseModel):
    finding_id: str
    claim: str
    status: str
    confidence: str
    evidence_artifact_ids: list[str] = Field(default_factory=list)
    caveat: str | None = None


class InvestigationReport(BaseModel):
    handle: str
    step_id: str
    status: str  # running | succeeded | failed | cancelled | timed_out | budget_exhausted
    step_status: str  # the plan step's status
    findings: list[FindingView] = Field(default_factory=list)
    findings_omitted: int = 0
    tokens_used: int = 0
    note: str | None = None


class CollectFindingsResult(BaseModel):
    investigations: list[InvestigationReport]
    still_running: int
    pool_tokens_left: int
    pool_usd_left: float | None = None  # dollars still unassigned (None: no dollar budget)
    waited_s: float
    note: str | None = None


class CancelInvestigationArgs(StrictArgs):
    handle: str = Field(
        min_length=1, max_length=64, description="Handle returned by spawn_investigation."
    )
    reason: str = free_text(MAX_REASON, "Why it is stuck or not worth finishing", min_length=3)


class CancelInvestigationResult(BaseModel):
    handle: str
    step_id: str
    cancelled: bool
    note: str


class RequestClarificationArgs(StrictArgs):
    question: str = free_text(
        MAX_QUESTION,
        "One question for the user, with the assumption you would make otherwise",
        min_length=10,
    )


class RequestClarificationResult(BaseModel):
    status: Literal["asked", "pending", "deferred"]
    answer: str | None = None
    note: str


class OrchestratorBackend(Protocol):
    """What the handlers forward to. Raise ``ToolHandlerError`` for a refusal the agent sees."""

    def spawn(
        self, args: SpawnInvestigationArgs, ctx: ToolCallContext
    ) -> SpawnInvestigationResult: ...

    def collect(self, args: CollectFindingsArgs, ctx: ToolCallContext) -> CollectFindingsResult: ...

    def cancel(
        self, args: CancelInvestigationArgs, ctx: ToolCallContext
    ) -> CancelInvestigationResult: ...

    def clarify(
        self, args: RequestClarificationArgs, ctx: ToolCallContext
    ) -> RequestClarificationResult: ...


def register_orchestrator_tools(registry: ToolRegistry, backend: OrchestratorBackend) -> None:
    def spawn(args: SpawnInvestigationArgs, ctx: ToolCallContext) -> SpawnInvestigationResult:
        return backend.spawn(args, ctx)

    def collect(args: CollectFindingsArgs, ctx: ToolCallContext) -> CollectFindingsResult:
        notes: list[str] = []
        if args.handles:
            handles = fit_list(args.handles, MAX_HANDLES, "handles", notes)
            args = args.model_copy(update={"handles": handles})
        out = backend.collect(args, ctx)
        return out.model_copy(update={"note": "; ".join(notes) or None}) if notes else out

    def cancel(args: CancelInvestigationArgs, ctx: ToolCallContext) -> CancelInvestigationResult:
        notes: list[str] = []
        reason = fit_text(args.reason, MAX_REASON, "reason", notes)
        out = backend.cancel(args.model_copy(update={"reason": reason}), ctx)
        return out.model_copy(update={"note": "; ".join([out.note, *notes])}) if notes else out

    def clarify(args: RequestClarificationArgs, ctx: ToolCallContext) -> RequestClarificationResult:
        notes: list[str] = []
        question = fit_text(args.question, MAX_QUESTION, "question", notes)
        out = backend.clarify(args.model_copy(update={"question": question}), ctx)
        return out.model_copy(update={"note": "; ".join([out.note, *notes])}) if notes else out

    execute = frozenset({Phase.EXECUTE})
    orchestrator = frozenset({Agent.ORCHESTRATOR})
    registry.register(
        ToolSpec(
            name="spawn_investigation",
            description="Start one investigator on a ready plan step and get a handle back. "
            "Use when: a step is ready and a parallel slot and token budget are free. "
            "Not for: running queries yourself (you have no data tools) or steps that are not "
            'ready. Example: {"step_id": "s2", "sub_budget_tokens": 40000}.',
            args_model=SpawnInvestigationArgs,
            result_model=SpawnInvestigationResult,
            handler=spawn,
            side_effect=SideEffect.STATE_WRITE,  # creates an agent run and runs the step
            phases=execute,
            agents=orchestrator,
            cost=CostClass.EXPENSIVE,
            timeout_s=30.0,
            idempotent=False,
            toolbox=TOOLBOX,
            examples=(
                "start an investigator on the next ready step",
                "run the revenue by region step in parallel with the others",
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="collect_findings",
            description="Get the status and structured findings of investigations you started. "
            "Use when: you need results to decide the next spawn, a cancel or when to stop. "
            "Not for: transcripts or raw data; it returns claims, status, evidence ids and "
            'caveats only. Example: {"handles": ["inv-1", "inv-2"], "wait": "any"}.',
            args_model=CollectFindingsArgs,
            result_model=CollectFindingsResult,
            handler=collect,
            side_effect=SideEffect.READ_ONLY,
            phases=execute,
            agents=orchestrator,
            cost=CostClass.CHEAP,
            timeout_s=120.0,
            toolbox=TOOLBOX,
            examples=(
                "see what the running investigators found so far",
                "wait for the first investigator to finish",
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="cancel_investigation",
            description="Stop one running investigator and free its slot and budget. "
            "Use when: it is stuck, repeating itself or its step is no longer worth the cost. "
            "Not for: finished investigations or stopping the whole run. "
            'Example: {"handle": "inv-2", "reason": "step is moot after s1 refuted h1"}.',
            args_model=CancelInvestigationArgs,
            result_model=CancelInvestigationResult,
            handler=cancel,
            side_effect=SideEffect.STATE_WRITE,
            phases=execute,
            agents=orchestrator,
            cost=CostClass.CHEAP,
            toolbox=TOOLBOX,
            examples=("cancel the stuck investigator", "drop the investigation that is not needed"),
        )
    )
    registry.register(
        ToolSpec(
            name="request_clarification",
            description="Ask the user one question when the objective is ambiguous. "
            "Use when: the plan cannot be carried out without a choice only the user can make. "
            "Not for: anything the data or the plan already answers. "
            'Example: {"question": "Does revenue mean gross or net of refunds? I assume net."}.',
            args_model=RequestClarificationArgs,
            result_model=RequestClarificationResult,
            handler=clarify,
            side_effect=SideEffect.STATE_WRITE,
            phases=frozenset({Phase.UNDERSTAND, Phase.EXECUTE}),
            agents=orchestrator,
            cost=CostClass.CHEAP,
            idempotent=False,
            toolbox=TOOLBOX,
            examples=("ask the user which definition of revenue to use",),
        )
    )


__all__ = [
    "TOOLBOX",
    "CancelInvestigationArgs",
    "CancelInvestigationResult",
    "CollectFindingsArgs",
    "CollectFindingsResult",
    "FindingView",
    "InvestigationReport",
    "OrchestratorBackend",
    "RequestClarificationArgs",
    "RequestClarificationResult",
    "SpawnInvestigationArgs",
    "SpawnInvestigationResult",
    "register_orchestrator_tools",
]
