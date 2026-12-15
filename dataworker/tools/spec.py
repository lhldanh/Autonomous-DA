"""Typed tool specifications. A spec is data plus a handler; policy lives in the gateway."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")


class SideEffect(StrEnum):
    READ_ONLY = "read_only"  # reads data or state, changes nothing observable
    STATE_WRITE = "state_write"  # writes run state (notes, artifacts of record, memory)


class CostClass(StrEnum):
    FREE = "free"  # metadata only
    CHEAP = "cheap"  # small bounded read
    MODERATE = "moderate"  # may scan data
    EXPENSIVE = "expensive"  # long-running or large


class Phase(StrEnum):
    PLAN = "plan"
    EXPLORE = "explore"
    EXECUTE = "execute"
    VERIFY = "verify"
    REPORT = "report"


class Agent:
    """Well-known agent role names (plain strings, so new roles need no code change here)."""

    PLANNER = "planner"
    INVESTIGATOR = "investigator"
    VERIFIER = "verifier"
    REPORTER = "reporter"


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """What a handler gets besides its validated arguments."""

    run_id: str
    call_id: str
    agent: str
    phase: Phase
    timeout_s: float  # handlers must honour it; the gateway cannot interrupt sync code


Handler = Callable[[Any, ToolCallContext], BaseModel]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    result_model: type[BaseModel]
    handler: Handler
    side_effect: SideEffect
    phases: frozenset[Phase]
    agents: frozenset[str]
    cost: CostClass = CostClass.FREE
    timeout_s: float = 30.0
    idempotent: bool = True
    version: str = "1"
    toolbox: str = "core"
    # Rows a result hands back, charged against the run's row budget.
    rows_of: Callable[[Any], int] | None = field(default=None, compare=False)

    def allows(self, agent: str, phase: Phase) -> bool:
        return agent in self.agents and phase in self.phases
