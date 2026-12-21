"""Per-agent isolation: which sections each agent type may ever see.

The whitelist is the single source of truth and is default-deny: a section whose name is not
listed for the agent is removed before the builder runs, so its text cannot reach the prompt
however a caller assembled the section list. ``build_isolated`` reports what it removed.

Why each list is what it is:

* orchestrator: objective, plan tree and findings ledger only. It coordinates; it never sees raw
  tool results, schema DDL or an investigator's brief.
* planner: what it needs to write a plan (objective, metrics, schema slice, ledger, the previous
  plan, why it is replanning, memory).
* investigator: its brief, the schema slice the brief names, the ledger the orchestrator passes
  for the run (the brief's "do not repeat a finding" rule needs it), its OWN tool results and its
  OWN scratchpad (working notes, pinned; no other agent may see them). No objective, no plan
  tree: other hypotheses belong to other investigators.
* verifier: the claim and its evidence, nothing else, so a verdict cannot lean on context the
  claim did not cite.
* reporter: everything that appears in the final report.
* synthesizer: the objective, the verified findings and the hypotheses with their status; never
  raw rows, schema, tool results or memory.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

from dataworker.context.builder import BuiltContext, ContextBuilder
from dataworker.context.layout import (
    BRIEF,
    CLAIM,
    EVIDENCE,
    FINDINGS,
    HYPOTHESES,
    INSTRUCTION,
    MEMORY,
    METRICS,
    OBJECTIVE,
    PLAN_NODE,
    PLAN_OUTLINE,
    REPLAN_REASON,
    SCHEMA,
    SCRATCHPAD,
    SYSTEM_RULES,
    TOOL_RESULTS,
)
from dataworker.context.sections import Section


class AgentType(enum.StrEnum):
    ORCHESTRATOR = "orchestrator"
    PLANNER = "planner"
    INVESTIGATOR = "investigator"
    VERIFIER = "verifier"
    REPORTER = "reporter"
    SYNTHESIZER = "synthesizer"


ALLOWED_SECTIONS: dict[AgentType, frozenset[str]] = {
    AgentType.ORCHESTRATOR: frozenset(
        {SYSTEM_RULES, OBJECTIVE, METRICS, PLAN_OUTLINE, FINDINGS, INSTRUCTION}
    ),
    AgentType.PLANNER: frozenset(
        {
            SYSTEM_RULES,
            OBJECTIVE,
            METRICS,
            MEMORY,
            SCHEMA,
            FINDINGS,
            PLAN_OUTLINE,
            REPLAN_REASON,
            INSTRUCTION,
        }
    ),
    AgentType.INVESTIGATOR: frozenset(
        {SYSTEM_RULES, BRIEF, SCHEMA, FINDINGS, TOOL_RESULTS, SCRATCHPAD}
    ),
    AgentType.VERIFIER: frozenset({SYSTEM_RULES, CLAIM, SCHEMA, EVIDENCE}),
    AgentType.REPORTER: frozenset(
        {
            SYSTEM_RULES,
            OBJECTIVE,
            METRICS,
            PLAN_OUTLINE,
            PLAN_NODE,
            FINDINGS,
            TOOL_RESULTS,
            INSTRUCTION,
        }
    ),
    AgentType.SYNTHESIZER: frozenset({SYSTEM_RULES, OBJECTIVE, HYPOTHESES, FINDINGS, INSTRUCTION}),
}


def allowed_sections(agent: AgentType | str) -> frozenset[str]:
    return ALLOWED_SECTIONS[AgentType(agent)]


def filter_sections(
    agent: AgentType | str, sections: Sequence[Section]
) -> tuple[list[Section], tuple[str, ...]]:
    """``(kept, excluded names)``: sections whose name is not whitelisted for ``agent`` go."""
    allowed = allowed_sections(agent)
    kept = [s for s in sections if s.name in allowed]
    excluded = tuple(s.name for s in sections if s.name not in allowed)
    return kept, excluded


def build_isolated(
    builder: ContextBuilder, agent: AgentType | str, sections: Sequence[Section]
) -> BuiltContext:
    """``builder.build`` over the sections ``agent`` may see; the result records the agent and
    the names of the sections that were removed."""
    agent = AgentType(agent)
    kept, excluded = filter_sections(agent, sections)
    built = builder.build(kept)
    return BuiltContext(built.messages, built.report, agent=agent.value, excluded=excluded)


__all__ = [
    "ALLOWED_SECTIONS",
    "AgentType",
    "allowed_sections",
    "build_isolated",
    "filter_sections",
]
