"""`PipelineConfig`: the switches of the default pipeline (ADA-191, ADA-202). See docs/pipeline.md.

Every field can be set in code (`PipelineConfig(fanout=True)`), by environment variable
(`PIPELINE_FANOUT=1`, `PIPELINE_MAX_PARALLEL_INVESTIGATORS=4`, ...; explicit arguments win over
the environment) or from the process settings (`PipelineConfig.from_settings`, which takes the LLM
queue limits from `LLM_MAX_CONCURRENCY` & co). `.env` files are not read here.

Defaults are SAFE: protective limits are on, anything that spends more LLM calls or needs a model
that calls tools is off.

  fanout                      off     parallel investigators for the Execute phase
  max_parallel_investigators  3       thread pool size of the fan-out
  orchestrator_tools          off     an orchestrator agent (model + 4 dispatch tools) schedules
                              the fan-out instead of fixed waves (needs `fanout`)
  orchestrator_max_turns      12      model calls of that agent per Execute pass, then the
                              deterministic scheduler takes over
  investigator_resume         off     investigators checkpoint after every node (the run's
                              checkpointer, a thread per agent run): a resumed Execute continues
                              an interrupted investigator from its last node, with its step and
                              token counters, instead of starting it over (needs `fanout`)
  stuck_detection             off     investigators that repeat themselves get a corrective hint,
                              then a narrowed toolset, then stop `stuck` (inconclusive)
  scratchpad                  off     investigators get a `note` tool: working notes in a bounded
                              scratchpad, pinned into their context, untouched by history
                              compaction; never memory, dropped with the agent run
  max_sql_calls               12      data queries per investigator (0: no cap)
  shared_cache                on      run-scoped cache of identical SQL (fan-out only)
  scan_budget_bytes           50 GiB  estimated scan per run for investigator SQL (0: off)
  llm_max_concurrency         4       in-flight provider requests, shared queue (0: no queue)
  toolset                     on      investigators use the 27-tool registry (else 5 tools)
  tool_retrieval              off     investigators see allowlist ∩ top-K tools for the task
  tool_retrieval_k            8       K of the above (core tools such as execute_sql are extra)
  memory                      off     approved workspace memory in the prompts
  brief_memory                off     approved memories in each investigator brief
  reflect                     off     Reflect phase proposing candidate memories (1 LLM call)
  retrieval_mode              keyword `hybrid`: keyword + vector (RRF) for schema and memory
  verify_step                 on      L1 deterministic checks on each finding (off: ablation)
  verify_finding              on      finding level: L2 critic / verifier agent when enabled
  verify_report               on      L3 audit of the report's figures against the evidence
  critic                      off     build the L2 LLM critic (caller `critic`, verifier tier)
  verifier_agent              off     isolated verifier agent re-derives each finding (caller
                              `verifier`, read-only tools through the policy gateway)
  plan_critique               off     self-critique of the plan between Plan and Execute: checks
                              without a model, then an LLM critic (caller `plan_critic`, planner
                              tier); a `revise` verdict sends the issues back to the planner
  synthesis                   off     a direct `## Answer` ahead of the findings: one LLM call
                              (caller `synthesizer`, orchestrator tier) over the verified findings,
                              every number checked against them, a template summary on failure
  plan_critique_rounds        1       at most this many critique rounds (revisions) per run
  context_*_tokens            see below  per-section token budgets of the prompts (planner, report)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dataworker.config import Settings, get_settings
from dataworker.context.budgets import ContextBudgets

GIB = 1024**3


class PipelineConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PIPELINE_", env_file=None, extra="ignore", frozen=True
    )

    # -- fan-out ---------------------------------------------------------------------------
    fanout: bool = Field(default=False, description="Run the Execute phase with investigators.")
    max_parallel_investigators: int = Field(
        default=3,
        ge=1,
        le=30,
        description="Thread pool size of the fan-out: investigators running at the same time.",
    )
    orchestrator_tools: bool = Field(
        default=False,
        description="Let an orchestrator agent decide what to spawn, cancel and when to stop "
        "(needs fanout); off keeps the deterministic wave scheduler.",
    )
    orchestrator_max_turns: int = Field(
        default=12,
        ge=1,
        le=50,
        description="Orchestrator model calls per Execute pass; then the wave scheduler runs.",
    )
    investigator_resume: bool = Field(
        default=False,
        description="Checkpoint each investigator with the run's checkpointer so a resumed "
        "Execute continues it from its last node (needs fanout); off: it restarts from scratch.",
    )
    stuck_detection: bool = Field(
        default=False,
        description="Detect a stuck investigator (repeated calls, repeated errors, no progress, "
        "oscillation): corrective hint, then a narrowed toolset, then stop as inconclusive.",
    )
    scratchpad: bool = Field(
        default=False,
        description="Give investigators a `note` tool and a pinned, bounded scratchpad of working "
        "notes that history compaction never digests (needs the toolset).",
    )
    max_investigators_per_wave: int = Field(
        default=6,
        ge=1,
        le=30,
        description="Investigators launched per wave; further ready steps wait for the next wave.",
    )
    investigator_timeout_s: float = Field(
        default=120.0,
        gt=0,
        description="Cap in seconds per investigator (its share of the time left is often lower).",
    )
    python_repair: bool = Field(
        default=False,
        description="Repair failed execute_python and statistics calls (PIPELINE_PYTHON_REPAIR): "
        "classify the failure, let a model fix the code or arguments under the AST gate, the "
        "gateway and the budgets; the investigator sees only the final outcome.",
    )
    python_repair_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Repair attempts per failed execute_python or statistics call.",
    )
    max_sql_calls: int = Field(
        default=12, ge=0, description="Data queries per investigator; 0 means no cap."
    )
    shared_cache: bool = Field(
        default=True, description="Share identical SQL results between investigators of a run."
    )
    cache_max_entries: int = Field(
        default=256, ge=1, description="Entries of the run-scoped SQL result cache."
    )
    toolset: bool = Field(
        default=True, description="Investigators get build_registry's 27 tools, not just 5."
    )
    tool_retrieval: bool = Field(
        default=False,
        description="Show investigators only the top-K tools for their task (plus a core set).",
    )
    tool_retrieval_k: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Optional tools retrieved per investigator; core tools are extra.",
    )
    # -- budgets and limits ----------------------------------------------------------------
    scan_budget_bytes: int = Field(
        default=50 * GIB, ge=0, description="Estimated scan per run (investigator SQL); 0 is off."
    )
    max_cost_usd: float | None = Field(
        default=None,
        gt=0,
        description="Dollar budget for the run (PIPELINE_MAX_COST_USD); an explicit "
        "`BudgetConfig.max_cost_usd` wins. None: no dollar budget.",
    )
    llm_max_concurrency: int = Field(
        default=4, ge=0, description="In-flight LLM requests through the shared queue; 0 is off."
    )
    llm_requests_per_minute: float | None = Field(
        default=None,
        gt=0,
        description="Provider request rate limit of the shared LLM queue; unset means no limit.",
    )
    llm_tokens_per_minute: float | None = Field(
        default=None,
        gt=0,
        description="Provider token rate limit of the shared LLM queue; unset means no limit.",
    )
    llm_queue_max_wait_s: float = Field(
        default=120.0,
        gt=0,
        description="Seconds a call may wait in the shared LLM queue before it fails.",
    )
    # -- learning and verification ---------------------------------------------------------
    memory: bool = Field(default=False, description="Put approved workspace memory in the prompts.")
    brief_memory: bool = Field(
        default=False,
        description="Put relevant approved memories in each investigator brief (needs `memory`); "
        "an investigator whose brief carries memories reads memory only through it.",
    )
    brief_memory_tokens: int = Field(
        default=600,
        gt=0,
        description="Token budget of the memory section of an investigator brief.",
    )
    reflect: bool = Field(
        default=False,
        description="Run the Reflect phase that proposes candidate memories (one LLM call).",
    )
    retrieval_mode: Literal["keyword", "hybrid"] = Field(
        default="keyword",
        description="hybrid adds embedding retrieval (EMBEDDING_* settings) to schema and memory.",
    )
    verify_step: bool = Field(default=True, description="Level 1: deterministic step checks.")
    verify_finding: bool = Field(
        default=True, description="Level 2: finding checks (critic, verifier agent), if built."
    )
    verify_report: bool = Field(default=True, description="Level 3: audit of the final report.")
    critic: bool = Field(
        default=False, description="Build the L2 LLM critic when `critic=` is not passed."
    )
    verifier_agent: bool = Field(
        default=False, description="Build the isolated verifier agent (needs `verify_finding`)."
    )
    # -- answer synthesis --------------------------------------------------------------------
    synthesis: bool = Field(
        default=False,
        description="Write a grounded `## Answer` section (answer, key points, limits) at the top "
        "of the final and partial reports; one LLM call, deterministic fallback.",
    )
    # -- plan self-critique ------------------------------------------------------------------
    plan_critique: bool = Field(
        default=False,
        description="Critique the plan before Execute (checks + LLM critic `plan_critic`); a "
        "`revise` verdict replans, at most `plan_critique_rounds` times, outside the replan "
        "budget.",
    )
    plan_critique_rounds: int = Field(
        default=1, ge=1, le=3, description="Most critique rounds (plan revisions) per run."
    )
    # -- context budgets (tokens; defaults never shrink a prompt the legacy clips let through) --
    context_total_tokens: int = Field(
        default=40_000, gt=0, description="Token budget of a whole built prompt."
    )
    context_system_tokens: int = Field(
        default=4_000, gt=0, description="Token budget of the system section."
    )
    context_objective_tokens: int = Field(
        default=2_000, gt=0, description="Token budget of the objective section."
    )
    context_metrics_tokens: int = Field(
        default=3_000, gt=0, description="Token budget of the metric definitions section."
    )
    context_schema_tokens: int = Field(
        default=10_000, gt=0, description="Token budget of the schema section."
    )
    context_plan_tokens: int = Field(
        default=3_000, gt=0, description="Token budget of the plan outline section."
    )
    context_plan_node_tokens: int = Field(
        default=1_000, gt=0, description="Token budget of the step currently worked on."
    )
    context_findings_tokens: int = Field(
        default=8_000, gt=0, description="Token budget of the findings section."
    )
    context_tool_results_tokens: int = Field(
        default=6_000, gt=0, description="Token budget of the recent tool results section."
    )
    brief_schema_tokens: int = Field(
        default=2_000, gt=0, description="Schema slice of an investigator brief (tokens)."
    )
    context_memory_tokens: int = Field(
        default=8_000, gt=0, description="Token budget of the memory section."
    )
    context_reason_tokens: int = Field(
        default=600, gt=0, description="Token budget of the reason section (replan reason)."
    )
    context_scratchpad_tokens: int = Field(
        default=800, gt=0, description="Token budget of the investigator's pinned scratchpad."
    )
    context_last_k_tool_results: int = Field(
        default=5, gt=0, description="How many recent tool results a prompt may carry."
    )

    @classmethod
    def from_settings(cls, settings: Settings | None = None, **overrides: Any) -> PipelineConfig:
        """Queue limits from the process settings (`LLM_*`), everything else from `PIPELINE_*`;
        `overrides` win over both."""
        s = settings or get_settings()
        base: dict[str, Any] = {
            "llm_max_concurrency": s.llm_max_concurrency,
            "llm_requests_per_minute": s.llm_requests_per_minute,
            "llm_tokens_per_minute": s.llm_tokens_per_minute,
            "llm_queue_max_wait_s": s.llm_queue_max_wait_s,
        }
        # an explicit PIPELINE_LLM_* variable beats the generic LLM_* setting
        env_set = cls().model_fields_set
        base = {k: v for k, v in base.items() if k not in env_set}
        return cls(**{**base, **overrides})

    def context_budgets(self) -> ContextBudgets:
        """The `context_*` fields as the Context Builder's per-section budgets."""
        return ContextBudgets(
            total=self.context_total_tokens,
            system=self.context_system_tokens,
            objective=self.context_objective_tokens,
            metrics=self.context_metrics_tokens,
            schema=self.context_schema_tokens,
            plan=self.context_plan_tokens,
            plan_node=self.context_plan_node_tokens,
            findings=self.context_findings_tokens,
            tool_results=self.context_tool_results_tokens,
            memory=self.context_memory_tokens,
            reason=self.context_reason_tokens,
            scratchpad=self.context_scratchpad_tokens,
            last_k_tool_results=self.context_last_k_tool_results,
        )

    def describe(self) -> dict[str, Any]:
        """The effective switches, as recorded in the run's `pipeline_configured` event."""
        return self.model_dump(mode="json")


__all__ = ["PipelineConfig"]
