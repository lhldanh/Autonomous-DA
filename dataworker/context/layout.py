"""The standard prompt layout: section names, order, priorities and budgets.

Order is the order in the prompt and never changes. Priority decides who gives up tokens first
(lowest first); it is independent of the order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from dataworker.context.compaction import LedgerEntry, Observation
from dataworker.context.sections import Item, Section, Strategy

SYSTEM_RULES = "system_rules"
OBJECTIVE = "objective"
PLAN_OUTLINE = "plan_outline"
FINDINGS = "findings"
SCHEMA = "schema"
FEW_SHOT = "few_shot"
TOOL_RESULTS = "tool_results"
ERROR_CONTEXT = "error_context"
# Sections outside the text2sql layout; used by the planner, report, orchestrator and verifier.
METRICS = "metrics"
MEMORY = "memory"
PLAN_NODE = "plan_node"
REPLAN_REASON = "replan_reason"
INSTRUCTION = "instruction"
BRIEF = "brief"
CLAIM = "claim"
EVIDENCE = "evidence"
HYPOTHESES = "hypotheses"  # plan hypotheses with their status (the synthesizer)
SCRATCHPAD = "scratchpad"  # the investigator's own working notes, pinned (never compacted)

SECTION_ORDER = (
    SYSTEM_RULES,
    OBJECTIVE,
    PLAN_OUTLINE,
    FINDINGS,
    SCHEMA,
    FEW_SHOT,
    TOOL_RESULTS,
    ERROR_CONTEXT,
)


@dataclass(frozen=True)
class SectionPolicy:
    role: str
    title: str | None
    priority: int
    min_tokens: int
    max_tokens: int
    mandatory: bool
    strategy: Strategy
    min_items: int = 0
    omitted_noun: str = "items"


DEFAULT_POLICIES: dict[str, SectionPolicy] = {
    SYSTEM_RULES: SectionPolicy("system", None, 100, 0, 3000, True, Strategy.NONE),
    OBJECTIVE: SectionPolicy("user", "Objective", 90, 100, 800, True, Strategy.ELIDE_MIDDLE),
    PLAN_OUTLINE: SectionPolicy("user", "Plan", 40, 0, 800, False, Strategy.ELIDE_MIDDLE),
    FINDINGS: SectionPolicy(
        "user",
        "Findings so far",
        70,
        0,
        1500,
        False,
        Strategy.SHRINK_OLDEST_FIRST,
        omitted_noun="older findings",
    ),
    SCHEMA: SectionPolicy(
        "user",
        "Schema (use only these tables and columns)",
        85,
        200,
        3500,
        True,
        Strategy.SHRINK_LOWEST_SCORE_FIRST,
        min_items=1,
        omitted_noun="lower-ranked tables",
    ),
    FEW_SHOT: SectionPolicy(
        "user",
        "Examples of correct Spark SQL for similar questions",
        30,
        0,
        1500,
        False,
        Strategy.SHRINK_LOWEST_SCORE_FIRST,
        omitted_noun="examples",
    ),
    TOOL_RESULTS: SectionPolicy(
        "user",
        "Recent tool results",
        60,
        0,
        2500,
        False,
        Strategy.SHRINK_OLDEST_FIRST,
        omitted_noun="older results",
    ),
    ERROR_CONTEXT: SectionPolicy(
        "user", "Previous attempt failed", 95, 0, 800, False, Strategy.ELIDE_MIDDLE
    ),
}


@dataclass
class ContextInputs:
    """Raw material for the standard layout; every field except the first two is optional."""

    system_rules: str
    objective: str
    metrics: Sequence[str] = ()  # clarified metric definitions, one per entry
    plan_outline: str = ""
    findings: Sequence[LedgerEntry] = ()  # oldest first
    schema: Sequence[Item] | str = ()
    few_shot: Sequence[Item] = ()  # best first; the item score decides what is dropped first
    tool_results: Sequence[Observation] = ()  # oldest first
    error_context: str = ""
    policies: Mapping[str, SectionPolicy] = field(default_factory=dict)


def _make(name: str, pol: SectionPolicy, *, text: str = "", items: Sequence[Item] = ()) -> Section:
    return Section(
        name=name,
        text=text,
        items=tuple(items),
        role=pol.role,
        title=pol.title,
        priority=pol.priority,
        min_tokens=pol.min_tokens,
        max_tokens=pol.max_tokens,
        mandatory=pol.mandatory,
        strategy=pol.strategy,
        min_items=pol.min_items,
        omitted_noun=pol.omitted_noun,
    )


def standard_sections(inputs: ContextInputs) -> list[Section]:
    pol = {**DEFAULT_POLICIES, **inputs.policies}
    objective = inputs.objective.strip()
    if inputs.metrics:
        objective += "\n\nClarified metrics (follow exactly):\n" + "\n".join(inputs.metrics)
    schema = inputs.schema
    schema_policy = pol[SCHEMA]
    if isinstance(schema, str):  # pre-rendered schema text cannot shrink item-wise
        text_policy = replace(schema_policy, strategy=Strategy.ELIDE_MIDDLE, min_items=0)
        schema_section = _make(SCHEMA, text_policy, text=schema)
    else:
        schema_section = _make(SCHEMA, schema_policy, items=schema)
    findings = [e.as_item(score=float(i)) for i, e in enumerate(inputs.findings)]
    tools = [o.as_item(score=float(i)) for i, o in enumerate(inputs.tool_results)]
    return [
        _make(SYSTEM_RULES, pol[SYSTEM_RULES], text=inputs.system_rules),
        _make(OBJECTIVE, pol[OBJECTIVE], text=objective),
        _make(PLAN_OUTLINE, pol[PLAN_OUTLINE], text=inputs.plan_outline),
        _make(FINDINGS, pol[FINDINGS], items=findings),
        schema_section,
        _make(FEW_SHOT, pol[FEW_SHOT], items=inputs.few_shot),
        _make(TOOL_RESULTS, pol[TOOL_RESULTS], items=tools),
        _make(ERROR_CONTEXT, pol[ERROR_CONTEXT], text=inputs.error_context),
    ]
