"""The planner prompt as Context Builder sections, each under its own token budget.

With the default budgets the messages are byte-identical to ``prompts.build_messages``: the same
legacy character clips run first and the token budgets sit on top of them, so they only bite when
lowered (``PipelineConfig.context_*``) or when the total does not fit.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, SystemMessage

from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import BuiltContext, ContextBuilder
from dataworker.context.isolation import AgentType, build_isolated
from dataworker.context.layout import (
    FINDINGS,
    INSTRUCTION,
    MEMORY,
    METRICS,
    OBJECTIVE,
    PLAN_OUTLINE,
    REPLAN_REASON,
    SCHEMA,
    SYSTEM_RULES,
)
from dataworker.context.sections import Item, Section, Strategy
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.orchestrator.state import FindingRef
from dataworker.planning.models import PlanTree, render_for_prompt
from dataworker.planning.prompts import (
    MAX_FINDINGS_SHOWN,
    MAX_METRICS_CHARS,
    MAX_OBJECTIVE_CHARS,
    MAX_PREVIOUS_PLAN_CHARS,
    MAX_REASON_CHARS,
    MAX_SCHEMA_CHARS,
    system_prompt,
)

_CLAIM_SHORT = 80


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _findings_items(findings: Sequence[FindingRef]) -> tuple[Item, ...]:
    shown = findings[-MAX_FINDINGS_SHOWN:]
    items = []
    for i, f in enumerate(shown):
        full = f"- {f.id}: {f.claim}"
        short = f"- {f.id}: {_clip(f.claim, _CLAIM_SHORT)}"
        variants = (full,) if short == full else (full, short)
        items.append(Item(variants, score=float(i), key=f.id))
    return tuple(items)


def planner_sections(
    *,
    objective: str,
    metrics_text: str,
    schema_slice: str,
    findings: Sequence[FindingRef],
    previous: PlanTree | None,
    replan_reason: str | None,
    max_steps: int,
    max_hypotheses: int,
    memory_text: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
) -> list[Section]:
    instruction = (
        "Write a REVISED plan. Keep what already worked, drop what is refuted or failed, and "
        "do not reuse step ids from the previous plan."
        if previous is not None
        else "Write the plan."
    )

    def text_section(
        name: str, tag: str, text: str, priority: int, cap: int, *, mandatory: bool = False
    ) -> Section:
        return Section(
            name,
            text=text,
            tag=tag,
            priority=priority,
            max_tokens=cap,
            mandatory=mandatory,
            strategy=Strategy.ELIDE_MIDDLE,
        )

    findings_section = (
        Section(
            FINDINGS,
            items=_findings_items(findings),
            tag="findings_so_far",
            preamble=(
                f"({len(findings) - MAX_FINDINGS_SHOWN} earlier findings omitted)"
                if len(findings) > MAX_FINDINGS_SHOWN
                else ""
            ),
            priority=70,
            max_tokens=budgets.findings,
            strategy=Strategy.SHRINK_OLDEST_FIRST,
            omitted_noun="older findings",
        )
        if findings
        else Section(
            FINDINGS, text="(none yet)", tag="findings_so_far", priority=70, strategy=Strategy.NONE
        )
    )
    previous_text = render_for_prompt(previous, MAX_PREVIOUS_PLAN_CHARS) if previous else "(none)"
    sections = [
        Section(
            SYSTEM_RULES,
            text=system_prompt(max_steps, max_hypotheses),
            role="system",
            priority=100,
            max_tokens=budgets.system,
            mandatory=True,
        ),
        text_section(
            OBJECTIVE,
            "objective",
            _clip(objective, MAX_OBJECTIVE_CHARS) or "(empty)",
            90,
            budgets.objective,
            mandatory=True,
        ),
        text_section(
            METRICS,
            "metric_definitions",
            _clip(metrics_text, MAX_METRICS_CHARS) or "(none)",
            80,
            budgets.metrics,
        ),
    ]
    if memory_text.strip():
        sections.append(
            Section(
                MEMORY,
                text=memory_text,
                priority=30,
                max_tokens=budgets.memory,
                strategy=Strategy.ELIDE_MIDDLE,
            )
        )
    sections += [
        text_section(
            SCHEMA,
            "schema_slice",
            _clip(schema_slice, MAX_SCHEMA_CHARS) or "(none)",
            85,
            budgets.schema,
        ),
        findings_section,
        text_section(PLAN_OUTLINE, "previous_plan", previous_text, 60, budgets.plan),
        text_section(
            REPLAN_REASON,
            "replan_reason",
            _clip(replan_reason or "", MAX_REASON_CHARS) or "(none)",
            95,
            budgets.reason,
        ),
        Section(INSTRUCTION, text=instruction, priority=100, mandatory=True),
    ]
    return sections


def build_planner_context(
    *,
    objective: str,
    metrics_text: str,
    schema_slice: str,
    findings: Sequence[FindingRef],
    previous: PlanTree | None,
    replan_reason: str | None,
    max_steps: int,
    max_hypotheses: int,
    memory_text: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    sections = planner_sections(
        objective=objective,
        metrics_text=metrics_text,
        schema_slice=schema_slice,
        findings=findings,
        previous=previous,
        replan_reason=replan_reason,
        max_steps=max_steps,
        max_hypotheses=max_hypotheses,
        memory_text=memory_text,
        budgets=budgets,
    )
    builder = ContextBuilder(budgets.total, counter=counter)
    return build_isolated(builder, AgentType.PLANNER, sections)


def planner_messages(built: BuiltContext) -> list[BaseMessage]:
    """LangChain messages of a built planner context. The builder strips section text, the legacy
    system prompt ends with a newline: it is put back so the prompt is byte-identical."""
    msgs = built.as_langchain_messages()
    first = msgs[0]
    if isinstance(first, SystemMessage) and isinstance(first.content, str):
        msgs[0] = SystemMessage(content=first.content + "\n")
    return msgs


__all__ = ["build_planner_context", "planner_messages", "planner_sections"]
