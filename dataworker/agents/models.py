"""Agent run value objects and the pure rules shared by every repository."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dataworker.db.models import AgentRole, AgentStatus

MAX_BRIEF_BYTES = 16_384
MAX_SUMMARY_CHARS = 2_000
MAX_ERROR_CHARS = 2_000

TERMINAL = frozenset(
    {
        AgentStatus.SUCCEEDED,
        AgentStatus.FAILED,
        AgentStatus.CANCELLED,
        AgentStatus.BUDGET_EXHAUSTED,
    }
)
TRANSITIONS: dict[AgentStatus, frozenset[AgentStatus]] = {
    AgentStatus.PENDING: frozenset({AgentStatus.RUNNING, AgentStatus.CANCELLED}),
    AgentStatus.RUNNING: TERMINAL,
    **{s: frozenset[AgentStatus]() for s in TERMINAL},
}


class AgentRunError(Exception):
    pass


class UnknownAgentRun(AgentRunError, LookupError):
    pass


class IllegalAgentTransition(AgentRunError):
    pass


class AgentBudget(BaseModel):
    """Caps for one agent; None means no cap of that kind."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tokens: int | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    max_sql_calls: int | None = Field(default=None, gt=0)
    # This agent's share of the run's dollar budget (see `llm.cost.CostMeter`); None: no share.
    max_cost_usd: float | None = Field(default=None, gt=0)


class AgentUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tokens: int = Field(default=0, ge=0)
    steps: int = Field(default=0, ge=0)
    sql_calls: int = Field(default=0, ge=0)

    def plus(self, other: AgentUsage) -> AgentUsage:
        return AgentUsage(
            tokens=self.tokens + other.tokens,
            steps=self.steps + other.steps,
            sql_calls=self.sql_calls + other.sql_calls,
        )


class AgentRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    run_id: str
    parent_agent_run_id: str | None = None
    role: AgentRole
    status: AgentStatus = AgentStatus.PENDING
    brief: dict[str, Any] = Field(default_factory=dict)
    budget: AgentBudget = Field(default_factory=AgentBudget)
    usage: AgentUsage = Field(default_factory=AgentUsage)
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result_summary: str | None = None
    findings_count: int = 0
    error: str | None = None

    @property
    def over_budget(self) -> bool:
        b, u = self.budget, self.usage
        return any(
            cap is not None and used >= cap
            for cap, used in (
                (b.max_tokens, u.tokens),
                (b.max_steps, u.steps),
                (b.max_sql_calls, u.sql_calls),
            )
        )


@dataclass(frozen=True)
class AgentNode:
    """An agent run with its children, for the trace viewer."""

    run: AgentRun
    children: tuple[AgentNode, ...] = field(default_factory=tuple)

    def walk(self) -> list[AgentRun]:
        out = [self.run]
        for c in self.children:
            out.extend(c.walk())
        return out


def agent_run_id(run_id: str, parent_agent_run_id: str | None, key: str) -> str:
    """Deterministic id: starting the same child again after a resume yields the same row."""
    raw = f"{run_id}:{parent_agent_run_id or ''}:{key}"
    return "ar_" + hashlib.sha256(raw.encode()).hexdigest()[:20]


def check_transition(current: AgentStatus, new: AgentStatus) -> None:
    if new not in TRANSITIONS[current]:
        raise IllegalAgentTransition(f"agent run cannot go from {current.value} to {new.value}")


def bound_brief(brief: dict[str, Any] | None) -> dict[str, Any]:
    """JSON-safe copy of the brief, refused when over `MAX_BRIEF_BYTES` (a brief is meant to be
    small; truncating one silently would hide a brief-quality failure)."""
    data = json.loads(json.dumps(brief or {}, default=str))
    size = len(json.dumps(data, sort_keys=True).encode())
    if size > MAX_BRIEF_BYTES:
        raise ValueError(f"brief is {size} bytes, limit {MAX_BRIEF_BYTES}")
    return data


def clip(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    return text if len(text) <= limit else text[: limit - 1] + "…"


def build_tree(runs: list[AgentRun]) -> list[AgentNode]:
    """Roots (no parent, or a parent outside `runs`) with their descendants, in creation order."""
    ids = {r.id for r in runs}
    kids: dict[str | None, list[AgentRun]] = {}
    for r in runs:
        parent = r.parent_agent_run_id if r.parent_agent_run_id in ids else None
        kids.setdefault(parent, []).append(r)

    def node(r: AgentRun) -> AgentNode:
        return AgentNode(r, tuple(node(c) for c in kids.get(r.id, [])))

    return [node(r) for r in kids.get(None, [])]
