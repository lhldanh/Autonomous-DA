"""Glue between an investigation result and its `agent_run` row."""

from __future__ import annotations

from dataworker.agents.models import AgentRun, AgentUsage
from dataworker.agents.repository import AgentRunRepository
from dataworker.db.models import AgentStatus
from dataworker.investigator.state import InvestigatorResult, StopReason


def status_for(result: InvestigatorResult) -> AgentStatus:
    """A clean finish succeeds; running out of steps or tokens is `budget_exhausted` (the run
    carries on with whatever was found); so is a loop that kept repeating itself (`stuck`, an
    inconclusive outcome with a caveat); repeated tool errors fail the agent."""
    if result.stop_reason.completed:
        return AgentStatus.SUCCEEDED
    if result.stop_reason in (
        StopReason.STEP_CAP,
        StopReason.TOKEN_BUDGET,
        StopReason.COST_BUDGET,
        StopReason.STUCK,
    ):
        return AgentStatus.BUDGET_EXHAUSTED
    return AgentStatus.FAILED


def finish_from_result(
    repo: AgentRunRepository,
    agent_run_id: str,
    result: InvestigatorResult,
    *,
    sql_calls: int | None = None,
) -> AgentRun:
    """Close the agent run: status from the stop reason, findings count, final usage."""
    status = status_for(result)
    if sql_calls is None:  # not tracked by the investigator result: keep what was accumulated
        current = repo.get(agent_run_id)
        sql_calls = current.usage.sql_calls if current else 0
    return repo.finish(
        agent_run_id,
        status,
        result_summary=result.final_answer,
        findings_count=len(result.findings),
        usage=AgentUsage(tokens=result.tokens_used, steps=result.steps, sql_calls=sql_calls),
        error=None if status is AgentStatus.SUCCEEDED else f"stopped: {result.stop_reason.value}",
    )
