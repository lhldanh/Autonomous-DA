"""Investigator configuration, stop logic and result. Pure Python: no LangGraph here.

The LangGraph state schema itself lives in ``graph.py`` (it needs LangGraph reducers); this module
holds everything that can be tested as plain functions.
"""

from __future__ import annotations

import enum

from pydantic import BaseModel, ConfigDict, Field

from dataworker.events.tagging import current_agent_run_id
from dataworker.llm.cost import current_cost_meter
from dataworker.orchestrator.state import FindingRef


class StopReason(enum.StrEnum):
    FINAL_ANSWER = "final_answer"  # the model replied without a tool call
    STEP_CAP = "step_cap"
    TOKEN_BUDGET = "token_budget"
    COST_BUDGET = "cost_budget"  # the run's dollars, or this investigator's share, are used up
    TOOL_ERRORS = "tool_errors"  # N consecutive failed tool calls

    @property
    def completed(self) -> bool:
        return self is StopReason.FINAL_ANSWER


class InvestigatorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=12, gt=0, description="Model calls per investigation.")
    max_tokens: int = Field(
        default=60_000, gt=0, description="Tokens (in + out) per investigation."
    )
    max_consecutive_tool_errors: int = Field(default=3, gt=0)
    # Compaction: once the message list is over the budget, older tool results become digests.
    compaction_budget_tokens: int = Field(default=6_000, gt=0)
    keep_last_messages: int = Field(default=6, ge=1)
    keep_last_turns: int | None = Field(
        default=None, ge=1, description="Verbatim tail in assistant turns; None uses messages."
    )
    max_task_chars: int = Field(default=4_000, gt=0)
    # Data-reading tool calls (execute_sql, sample_table, count_rows_where, distinct_values) per
    # investigation; the gateway refuses the next one (`sql_call_limit`). None: no cap.
    max_sql_calls: int | None = Field(default=None, gt=0)


class InvestigatorResult(BaseModel):
    """What one investigation hands back to its caller (small: ids and short text only)."""

    model_config = ConfigDict(extra="forbid")

    findings: list[FindingRef] = Field(default_factory=list)
    stop_reason: StopReason
    steps: int
    tokens_used: int
    tool_errors: int = 0
    sql_calls: int = 0  # data-reading tool calls the gateway let through
    final_answer: str | None = None
    prompt_version: str


def decide_stop(
    *,
    steps: int,
    tokens_used: int,
    consecutive_errors: int,
    config: InvestigatorConfig,
) -> StopReason | None:
    """Stop condition checked after every tool round (the no-tool-call case is handled by the
    model node). Order matters only for the reported reason: errors first, they explain most."""
    if consecutive_errors >= config.max_consecutive_tool_errors:
        return StopReason.TOOL_ERRORS
    if tokens_used >= config.max_tokens:
        return StopReason.TOKEN_BUDGET
    # Dollars: the ambient cost meter (set by the fan-out around each investigator) knows what the
    # run and this agent have spent; with no meter in scope this never fires.
    meter = current_cost_meter()
    if meter is not None and meter.agent_over(current_agent_run_id()):
        return StopReason.COST_BUDGET
    if steps >= config.max_steps:
        return StopReason.STEP_CAP
    return None
