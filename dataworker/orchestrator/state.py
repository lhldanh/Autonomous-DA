"""Graph state: small, typed and checkpoint-friendly.

WHY so strict: the checkpointer stores this on every step, and raw tool results belong in the
event tables / artifacts, not here. State carries ids and short claims only; `extra="forbid"`
plus length caps make it impossible to smuggle a dataframe or a result set through a node.
"""

from __future__ import annotations

import enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dataworker.orchestrator.budget import BudgetReason, BudgetUsage
from dataworker.orchestrator.phases import Phase

MAX_OBJECTIVE = 2_000
MAX_TEXT = 500  # question / answer
MAX_CLAIM = 300
MAX_ID = 64
MAX_FINDINGS = 200
MAX_STEP_IDS = 200
MAX_ERRORS = 50
MAX_ERROR_LEN = 500
MAX_REPORT = 20_000
TRUNCATED = "…[truncated]"

Id = Annotated[str, Field(min_length=1, max_length=MAX_ID)]


class StateSizeError(ValueError):
    """A node tried to grow the state past its caps."""


class Verdict(enum.StrEnum):
    PASS = "pass"
    REPLAN = "replan"
    RETRY_EXECUTE = "retry_execute"


class FindingRef(BaseModel):
    """Pointer into the findings ledger (stored elsewhere) plus a one-line claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Id
    claim: str = Field(max_length=MAX_CLAIM)


def _truncate(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[: limit - len(TRUNCATED)] + TRUNCATED
    return value


def merge_findings(old: list[FindingRef] | None, new: list[FindingRef] | None) -> list[FindingRef]:
    """Append, de-duplicating by id (a node re-run after resume must not double-count)."""
    merged = list(old or [])
    seen = {f.id for f in merged}
    for f in new or []:
        if f.id not in seen:
            seen.add(f.id)
            merged.append(f)
    if len(merged) > MAX_FINDINGS:
        raise StateSizeError(f"more than {MAX_FINDINGS} findings in state")
    return merged


def append_errors(old: list[str] | None, new: list[str] | None) -> list[str]:
    """Errors are diagnostics only, so overflow drops the oldest instead of failing the run."""
    merged = [*(old or []), *(_truncate(e, MAX_ERROR_LEN) for e in (new or []))]
    return merged[-MAX_ERRORS:]


def append_phases(old: list[Phase] | None, new: list[Phase] | None) -> list[Phase]:
    return [*(old or []), *(new or [])][-100:]


class NodeResult(BaseModel):
    """What an injected node may return. A closed schema: anything else is rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokens_used: int = Field(default=0, ge=0)
    needs_clarification: bool = False
    clarification_question: str | None = Field(default=None, max_length=MAX_TEXT)
    plan_step_ids: list[Id] | None = Field(
        default=None, max_length=MAX_STEP_IDS
    )  # None = unchanged
    done_step_ids: list[Id] = Field(default_factory=list, max_length=MAX_STEP_IDS)
    findings: list[FindingRef] = Field(default_factory=list, max_length=MAX_FINDINGS)
    verdict: Verdict | None = None
    report: str | None = None
    errors: list[str] = Field(default_factory=list, max_length=MAX_ERRORS)

    @field_validator("report", mode="after")
    @classmethod
    def _cap_report(cls, v: str | None) -> str | None:
        return _truncate(v, MAX_REPORT)


class GraphState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    objective: str = Field(default="", max_length=MAX_OBJECTIVE)
    phase: Phase = Phase.UNDERSTAND  # last phase that ran
    next_phase: Phase | None = None  # chosen by routing, validated against the table
    completed_phases: Annotated[list[Phase], append_phases] = Field(default_factory=list)

    # Opaque references: the plan tree and findings ledger live in their own stores.
    plan_step_ids: list[Id] = Field(default_factory=list, max_length=MAX_STEP_IDS)
    done_step_ids: list[Id] = Field(default_factory=list, max_length=MAX_STEP_IDS)
    findings: Annotated[list[FindingRef], merge_findings] = Field(default_factory=list)

    budget: BudgetUsage = Field(default_factory=BudgetUsage)
    budget_exhausted: BudgetReason | None = None

    needs_clarification: bool = False
    clarification_question: str | None = Field(default=None, max_length=MAX_TEXT)
    clarification_answer: str | None = Field(default=None, max_length=MAX_TEXT)
    clarification_rounds: int = 0

    verdict: Verdict | None = None
    errors: Annotated[list[str], append_errors] = Field(default_factory=list)
    report: str | None = None
    report_kind: str | None = None  # "full" | "partial"

    @field_validator("report", mode="after")
    @classmethod
    def _cap_report(cls, v: str | None) -> str | None:
        return _truncate(v, MAX_REPORT)
