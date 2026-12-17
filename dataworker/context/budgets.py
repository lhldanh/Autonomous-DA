"""Per-section token budgets for the prompts the pipeline builds (plan section 8).

Defaults are chosen so that no prompt shrinks for an input that already passes the legacy
character clips (an estimated token is never more than a character, so a budget equal to the
clip in characters cannot truncate anything the clip let through). Lower them through
``PipelineConfig.context_*`` to make the builder trim earlier.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextBudgets:
    """Token limits per section (``None`` of a field is not allowed: every section has a cap)."""

    total: int = 40_000
    system: int = 4_000
    objective: int = 2_000
    metrics: int = 3_000
    schema: int = 10_000
    plan: int = 3_000  # the plan tree outline / previous plan
    plan_node: int = 1_000  # the step currently worked on
    findings: int = 8_000  # the findings ledger
    tool_results: int = 6_000  # the last K tool results
    memory: int = 8_000
    reason: int = 600
    scratchpad: int = 800  # the investigator's pinned working notes (PIPELINE_SCRATCHPAD)
    last_k_tool_results: int = 5  # how many recent tool results are offered to a prompt

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value <= 0:
                raise ValueError(f"context budget {name!r} must be positive, got {value}")


DEFAULT_BUDGETS = ContextBudgets()

__all__ = ["DEFAULT_BUDGETS", "ContextBudgets"]
