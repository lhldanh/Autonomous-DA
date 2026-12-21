"""Request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ApiStatus = Literal[
    "pending", "running", "paused", "cancelling", "cancelled", "succeeded", "failed", "partial"
]


class RunOptions(BaseModel):
    """Optional per-run budget overrides. Absent = the server default."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int | None = Field(default=None, ge=1, le=200)
    max_tokens: int | None = Field(default=None, ge=1_000, le=2_000_000)
    max_seconds: float | None = Field(default=None, gt=0, le=3600)
    # dollars for the whole run; a model with no price falls back to the token budget alone
    max_cost_usd: float | None = Field(default=None, gt=0, le=10_000)
    # an uploaded data source (`POST /datasources`); absent = the server's built-in dataset
    datasource_id: str | None = Field(default=None, pattern=r"^ds_[0-9a-f]{12}$")

    def budget_kwargs(self, operator_max_cost_usd: float | None = None) -> dict[str, Any]:
        """The budget fields of this request for `BudgetConfig`. A client may lower the dollar
        budget, never raise it above the operator's `PIPELINE_MAX_COST_USD`."""
        out = self.model_dump(exclude_none=True, exclude={"datasource_id"})
        if operator_max_cost_usd is not None:
            out["max_cost_usd"] = min(
                out.get("max_cost_usd", operator_max_cost_usd), operator_max_cost_usd
            )
        return out


class CreateRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(max_length=10_000)
    options: RunOptions = Field(default_factory=RunOptions)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("objective")
    @classmethod
    def _normalise(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("objective must not be empty")
        return v


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(max_length=2_000)

    @field_validator("answer")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("answer must not be empty")
        return v


class RunAccepted(BaseModel):
    run_id: str
    status: ApiStatus
    created: bool
    links: dict[str, str]


class BudgetsUsed(BaseModel):
    steps: int
    tokens: int
    elapsed_s: float
    retries_total: int


class RunView(BaseModel):
    run_id: str
    objective: str
    status: ApiStatus
    phase: str | None = None
    budgets_used: BudgetsUsed | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    last_seq: int = 0
    question: str | None = None  # set while status == "paused"
    report: str | None = None
    report_kind: str | None = None
    error: str | None = None
    artifact_count: int = 0
    trace_url: str | None = None  # Langfuse trace of the run; null unless configured


class CancelResponse(BaseModel):
    run_id: str
    status: ApiStatus


class EventView(BaseModel):
    seq: int
    ts: datetime
    event_type: str
    node: str | None = None
    payload: dict[str, Any]
    payload_truncated: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int | None = None
    agent_run_id: str | None = None  # None: the run itself (docs/agent-runs.md)


class EventsPage(BaseModel):
    run_id: str
    status: ApiStatus
    events: list[EventView]
    next_after: int  # pass as `after` to get the next page
    done: bool  # the run is finished (or paused): no more events until it is resumed


class ArtifactSummary(BaseModel):
    artifact_id: str
    row_count: int | None = None
    truncated: bool | None = None
    tables: list[str] = Field(default_factory=list)


class ArtifactList(BaseModel):
    run_id: str
    artifacts: list[ArtifactSummary]


class ArtifactPreview(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    preview_rows: int
    preview_truncated: bool  # the artifact has more rows than were returned


class ArtifactDetail(BaseModel):
    artifact_id: str
    run_id: str
    row_count: int
    truncated: bool  # the stored result was itself capped by the executor
    sql: str
    tables: list[str]
    elapsed_ms: int
    preview: ArtifactPreview


class AgentBudgetView(BaseModel):
    max_tokens: int | None = None
    max_steps: int | None = None
    max_sql_calls: int | None = None


class AgentUsageView(BaseModel):
    tokens: int = 0
    steps: int = 0
    sql_calls: int = 0


class AgentView(BaseModel):
    """One agent run for the trace viewer. Text fields are clipped and redacted."""

    id: str
    parent_id: str | None = None
    role: str
    status: str
    brief_summary: str | None = None  # what it was asked (question or hypothesis), capped
    result_summary: str | None = None
    budget: AgentBudgetView = Field(default_factory=AgentBudgetView)
    usage: AgentUsageView = Field(default_factory=AgentUsageView)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    findings_count: int = 0
    error: str | None = None


class AgentList(BaseModel):
    run_id: str
    agents: list[AgentView]  # parents before children, creation order


class TierUsageView(BaseModel):
    tier: str  # orchestrator | verifier | investigator | planner | default
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None: a model used here has no price (see LLM_PRICES)
    models: list[str]


class UsageSummary(BaseModel):
    run_id: str
    tiers: list[TierUsageView]
    total_tokens: int
    total_cost_usd: float | None
