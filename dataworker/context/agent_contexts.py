"""Section builders for the orchestrator, the verifier and the final report prompt.

Each takes plain text or ledger entries (no pipeline objects) and returns a `BuiltContext` made
through `build_isolated`, so an agent never gets a section outside its whitelist and every
section is under the budget from `ContextBudgets`.
"""

from __future__ import annotations

from collections.abc import Sequence

from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import BuiltContext, ContextBuilder
from dataworker.context.compaction import LedgerEntry, Observation
from dataworker.context.isolation import AgentType, build_isolated
from dataworker.context.layout import (
    CLAIM,
    EVIDENCE,
    FINDINGS,
    HYPOTHESES,
    INSTRUCTION,
    METRICS,
    OBJECTIVE,
    PLAN_NODE,
    PLAN_OUTLINE,
    SCHEMA,
    SCRATCHPAD,
    SYSTEM_RULES,
    TOOL_RESULTS,
)
from dataworker.context.sections import Item, Section, Strategy
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter


def _system(text: str, cap: int) -> Section:
    return Section(
        SYSTEM_RULES, text=text, role="system", priority=100, max_tokens=cap, mandatory=True
    )


def _text(
    name: str,
    title: str | None,
    text: str,
    priority: int,
    cap: int,
    *,
    mandatory: bool = False,
) -> Section:
    return Section(
        name,
        text=text,
        title=title,
        priority=priority,
        max_tokens=cap,
        mandatory=mandatory,
        strategy=Strategy.ELIDE_MIDDLE,
    )


def _ledger(findings: Sequence[LedgerEntry], cap: int) -> Section:
    return Section(
        FINDINGS,
        items=tuple(e.as_item(score=float(i)) for i, e in enumerate(findings)),
        title="Findings so far",
        priority=70,
        max_tokens=cap,
        strategy=Strategy.SHRINK_OLDEST_FIRST,
        omitted_noun="older findings",
    )


def _tail(observations: Sequence[Observation], k: int, cap: int) -> Section:
    last = list(observations)[-k:] if k > 0 else []
    return Section(
        TOOL_RESULTS,
        items=tuple(o.as_item(score=float(i)) for i, o in enumerate(last)),
        title="Recent tool results",
        priority=60,
        max_tokens=cap,
        strategy=Strategy.SHRINK_OLDEST_FIRST,
        omitted_noun="older results",
    )


def build_orchestrator_context(
    *,
    system_rules: str,
    objective: str,
    plan_outline: str = "",
    findings: Sequence[LedgerEntry] = (),
    metrics: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    """Objective, plan tree and findings ledger. Raw tool results and schema are not offered."""
    sections = [
        _system(system_rules, budgets.system),
        _text(OBJECTIVE, "Objective", objective, 90, budgets.objective, mandatory=True),
        _text(METRICS, "Metric definitions", metrics, 80, budgets.metrics),
        _text(PLAN_OUTLINE, "Plan", plan_outline, 40, budgets.plan),
        _ledger(findings, budgets.findings),
    ]
    return build_isolated(
        ContextBuilder(budgets.total, counter=counter), AgentType.ORCHESTRATOR, sections
    )


def build_report_context(
    *,
    system_rules: str,
    objective: str,
    instruction: str,
    plan_outline: str = "",
    plan_node: str = "",
    findings: Sequence[LedgerEntry] = (),
    tool_results: Sequence[Observation] = (),
    metrics: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    """The final report prompt: objective, plan, the step being written up, the ledger and the
    last K tool results (K = ``budgets.last_k_tool_results``), each under its own budget."""
    sections = [
        _system(system_rules, budgets.system),
        _text(OBJECTIVE, "Objective", objective, 90, budgets.objective, mandatory=True),
        _text(METRICS, "Metric definitions", metrics, 80, budgets.metrics),
        _text(PLAN_OUTLINE, "Plan", plan_outline, 40, budgets.plan),
        _text(PLAN_NODE, "Current plan step", plan_node, 65, budgets.plan_node),
        _ledger(findings, budgets.findings),
        _tail(tool_results, budgets.last_k_tool_results, budgets.tool_results),
        Section(INSTRUCTION, text=instruction, priority=100, mandatory=True),
    ]
    return build_isolated(
        ContextBuilder(budgets.total, counter=counter), AgentType.REPORTER, sections
    )


def build_synthesizer_context(
    *,
    system_rules: str,
    objective: str,
    instruction: str,
    findings: Sequence[Item] = (),
    hypotheses: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    """The answer-synthesis prompt: objective, hypotheses with status and the verified findings
    (pre-rendered items, shrunk oldest first). No schema, rows, tool results or memory."""
    sections = [
        _system(system_rules, budgets.system),
        _text(OBJECTIVE, "Objective", objective, 95, budgets.objective, mandatory=True),
        _text(HYPOTHESES, "Hypotheses and gaps", hypotheses, 60, budgets.plan),
        Section(
            FINDINGS,
            items=tuple(findings),
            title="Verified findings",
            priority=90,
            max_tokens=budgets.findings,
            strategy=Strategy.SHRINK_OLDEST_FIRST,
            omitted_noun="findings",
        ),
        Section(INSTRUCTION, text=instruction, priority=100, mandatory=True),
    ]
    return build_isolated(
        ContextBuilder(budgets.total, counter=counter), AgentType.SYNTHESIZER, sections
    )


def build_scratchpad_context(
    items: Sequence[Item],
    *,
    title: str,
    hint: str = "",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    """The investigator's pinned working notes as one user-role (data) message under their own
    budget (``budgets.scratchpad``). The notes are model text written after reading query results,
    so they are never given system authority. Items shrink lowest score first, so if the notes are
    over budget the least valuable one is dropped and the rest stays verbatim. Not offered to any
    other agent."""
    section = Section(
        SCRATCHPAD,
        items=tuple(items),
        role="user",
        title=title,
        preamble=hint,
        priority=95,
        max_tokens=budgets.scratchpad,
        strategy=Strategy.SHRINK_LOWEST_SCORE_FIRST,
        omitted_noun="older notes",
    )
    return build_isolated(
        ContextBuilder(budgets.total, counter=counter), AgentType.INVESTIGATOR, [section]
    )


def build_verifier_context(
    *,
    system_rules: str,
    claim: str,
    schema_text: str = "",
    evidence: Sequence[Observation] = (),
    evidence_text: str = "",
    claim_title: str | None = "Claim to verify",
    evidence_title: str | None = "Evidence",
    evidence_separator: str | None = None,
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
) -> BuiltContext:
    """The claim, the table list and its evidence only: no objective, plan, ledger or other agents'
    output (the schema is the data's shape, not the investigator's work).

    Evidence is either compacted ``evidence`` observations or pre-rendered ``evidence_text`` (a
    prompt that already lays the evidence out, such as the critic's SQL and result preview);
    ``None`` titles leave the section bodies bare so such a prompt keeps its exact wording."""
    if evidence and evidence_text.strip():
        raise ValueError("give evidence observations or evidence_text, not both")
    if evidence_text.strip():
        evidence_section = Section(
            EVIDENCE,
            text=evidence_text,
            title=evidence_title,
            separator=evidence_separator,
            priority=80,
            max_tokens=budgets.tool_results,
            strategy=Strategy.ELIDE_MIDDLE,
        )
    else:
        evidence_section = Section(
            EVIDENCE,
            items=tuple(o.as_item(score=float(i)) for i, o in enumerate(evidence)),
            title=evidence_title,
            separator=evidence_separator,
            priority=80,
            max_tokens=budgets.tool_results,
            strategy=Strategy.SHRINK_OLDEST_FIRST,
            omitted_noun="older evidence items",
        )
    sections = [
        _system(system_rules, budgets.system),
        _text(CLAIM, claim_title, claim, 90, budgets.findings, mandatory=True),
        evidence_section,
    ]
    if schema_text.strip():
        sections.insert(
            2,
            _text(
                SCHEMA,
                "Tables you may query (only these, SELECT only)",
                schema_text,
                85,
                budgets.schema,
            ),
        )
    return build_isolated(
        ContextBuilder(budgets.total, counter=counter), AgentType.VERIFIER, sections
    )


__all__ = [
    "build_orchestrator_context",
    "build_report_context",
    "build_scratchpad_context",
    "build_verifier_context",
]
