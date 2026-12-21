"""Context Builder and compaction: budgeted prompt assembly (ADA-138) and tool result / history
compaction into the findings ledger (ADA-142). See docs/context.md."""

from dataworker.context.agent_contexts import (
    build_orchestrator_context,
    build_report_context,
    build_scratchpad_context,
    build_synthesizer_context,
    build_verifier_context,
)
from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import (
    Action,
    BuiltContext,
    ContextBuilder,
    ContextOverflow,
    ContextReport,
    Message,
    SectionReport,
)
from dataworker.context.compaction import (
    ColumnStat,
    GuardResult,
    HistoryTurn,
    LedgerEntry,
    Observation,
    Summarizer,
    compact_table,
    compact_text,
    compact_tool_result,
    elide_middle,
    find_artifact_ids,
    history_to_ledger,
    number_guard,
    summarize_observation,
    turn_to_entry,
)
from dataworker.context.events import emit_context_built
from dataworker.context.isolation import (
    ALLOWED_SECTIONS,
    AgentType,
    allowed_sections,
    build_isolated,
    filter_sections,
)
from dataworker.context.layout import (
    DEFAULT_POLICIES,
    SECTION_ORDER,
    ContextInputs,
    SectionPolicy,
    standard_sections,
)
from dataworker.context.sections import Item, Section, Strategy, items_of
from dataworker.context.tokens import DEFAULT_COUNTER, CharTokenCounter, TokenCounter

__all__ = [
    "ALLOWED_SECTIONS",
    "DEFAULT_BUDGETS",
    "DEFAULT_COUNTER",
    "DEFAULT_POLICIES",
    "SECTION_ORDER",
    "Action",
    "AgentType",
    "BuiltContext",
    "CharTokenCounter",
    "ColumnStat",
    "ContextBudgets",
    "ContextBuilder",
    "ContextInputs",
    "ContextOverflow",
    "ContextReport",
    "GuardResult",
    "HistoryTurn",
    "Item",
    "LedgerEntry",
    "Message",
    "Observation",
    "Section",
    "SectionPolicy",
    "SectionReport",
    "Strategy",
    "Summarizer",
    "TokenCounter",
    "allowed_sections",
    "build_isolated",
    "build_orchestrator_context",
    "build_report_context",
    "build_scratchpad_context",
    "build_synthesizer_context",
    "build_verifier_context",
    "compact_table",
    "compact_text",
    "compact_tool_result",
    "elide_middle",
    "emit_context_built",
    "filter_sections",
    "find_artifact_ids",
    "history_to_ledger",
    "items_of",
    "number_guard",
    "standard_sections",
    "summarize_observation",
    "turn_to_entry",
]
