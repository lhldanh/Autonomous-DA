"""Repair prompt (ADA-65) and the tiny builder protocol it plugs into.

WHY a local protocol: the schema-linking / prompt-template work (``dataworker/text2sql``) lands
separately. :class:`RepairPromptBuilder` is the only seam between the two, so a template-based
builder can replace :class:`DefaultRepairPromptBuilder` later without touching the loop.

Safety: a repair prompt may contain only the question, the SQL, the schema slice and *error
text*. Executor errors can echo data (a failed cast shows the offending value, a driver may
dump a row), so every free-text field is secret-redacted, whitespace-collapsed and hard-capped.
Result rows and tool outputs never enter the prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from dataworker.events.payload import default_redact
from dataworker.repair.classify import Classification

MAX_ERROR_CHARS = 600
MAX_SQL_CHARS = 4_000
MAX_SCHEMA_CHARS = 10_000  # the whole small schema with descriptions is ~8k chars
MAX_QUESTION_CHARS = 1_000
MAX_HISTORY_LINES = 5
MAX_HISTORY_LINE_CHARS = 160
TRUNCATED = "…[truncated]"

SYSTEM_PROMPT = (
    "You repair Spark SQL for a read-only data analysis agent. Return exactly one SELECT "
    "statement in a ```sql fenced block and nothing else. Use only tables and columns from the "
    "schema. Never write data, never call file/JVM/network functions."
)


def sanitize(text: str, limit: int) -> str:
    """Redact secrets, collapse whitespace, and cap length (so data payloads cannot leak in)."""
    redacted = str(default_redact(text))
    flat = " ".join(redacted.split())
    return flat if len(flat) <= limit else flat[: limit - len(TRUNCATED)] + TRUNCATED


def sanitize_block(text: str, limit: int) -> str:
    """Like :func:`sanitize` but keeps line breaks (SQL and schema stay readable)."""
    redacted = str(default_redact(text)).strip()
    return redacted if len(redacted) <= limit else redacted[: limit - len(TRUNCATED)] + TRUNCATED


@dataclass(frozen=True)
class RepairPromptInput:
    question: str
    previous_sql: str
    classification: Classification
    schema_slice: str
    attempt: int  # the attempt that just failed, 1-based
    max_attempts: int
    history: Sequence[str] = field(default_factory=tuple)  # one line per earlier failure
    error_message: str = ""  # raw executor message, sanitized by the builder


class RepairPromptBuilder(Protocol):
    def build(self, data: RepairPromptInput) -> list[BaseMessage]: ...


def history_line(attempt: int, sql_hash: str, failure_class: str, error_code: str | None) -> str:
    return f"attempt {attempt}: sql#{sql_hash} failed as {failure_class}" + (
        f" ({error_code})" if error_code else ""
    )


class DefaultRepairPromptBuilder:
    def build(self, data: RepairPromptInput) -> list[BaseMessage]:
        c = data.classification
        error = sanitize(data.error_message or c.evidence, MAX_ERROR_CHARS)
        lines = [
            f"Question: {sanitize(data.question, MAX_QUESTION_CHARS)}",
            "",
            "Previous SQL (it failed):",
            sanitize_block(data.previous_sql, MAX_SQL_CHARS),
            "",
            f"Failure class: {c.failure_class.value}"
            + (f" | error code: {c.error_code}" if c.error_code else ""),
            f"Error: {error}",
        ]
        if c.suggestions:
            hints = ", ".join(sanitize(s, 120) for s in c.suggestions)
            lines.append(f"Suggestions: {hints}")
        lines.append(f"Hint: {_ADVICE.get(c.failure_class.value, '')}".rstrip())
        if data.history:
            lines += ["", "Earlier failed attempts (do not repeat them):"]
            lines += [
                f"- {sanitize(h, MAX_HISTORY_LINE_CHARS)}"
                for h in list(data.history)[-MAX_HISTORY_LINES:]
            ]
        lines += [
            "",
            "Relevant schema:",
            sanitize_block(data.schema_slice, MAX_SCHEMA_CHARS),
            "",
            f"This is repair attempt {data.attempt + 1} of {data.max_attempts}. "
            "You MUST change the query in a way that addresses the error; resubmitting the "
            "same SQL will be rejected.",
        ]
        return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content="\n".join(lines))]


_ADVICE = {
    "syntax": "Fix the syntax; write one valid Spark SQL SELECT.",
    "unknown_reference": "Use only names that exist in the schema below; prefer the suggestions.",
    "semantic": "Fix types, ambiguous names, GROUP BY coverage, casts or division by zero.",
    "timeout_or_cost": "Make it cheaper: filter early, aggregate before joining, select fewer "
    "columns. Do not resubmit the same query.",
    "empty_result": "The SQL is valid but returned no rows: relax or correct the filters.",
    "suspicious_result": "The SQL ran but the result looks wrong: check join keys, filters and "
    "which side of a join is aggregated.",
}
