"""Adapters from the existing text2sql / planning objects to context sections.

They only read those objects; nothing in the pipeline has to change to use them.
"""

from __future__ import annotations

from collections.abc import Sequence

from dataworker.context.layout import ContextInputs
from dataworker.context.sections import Item
from dataworker.text2sql.fewshot import FewShotExample
from dataworker.text2sql.linking import SchemaSlice, SliceTable
from dataworker.text2sql.prompts import ErrorContext, build_system_prompt
from dataworker.text2sql.semantic import MetricDef


def _table_variants(t: SliceTable) -> tuple[str, ...]:
    full = SchemaSlice(tables=[t]).render()
    typed = (
        f"CREATE TABLE {t.name} ("
        + ", ".join(f"{c.name} {c.type}".strip() for c in t.columns)
        + ");"
    )
    names = f"{t.name}(" + ", ".join(c.name for c in t.columns) + ")"
    out: list[str] = []
    for v in (full, typed, names):
        if not out or v != out[-1]:
            out.append(v)
    return tuple(out)


def schema_items(schema: SchemaSlice) -> list[Item]:
    """One item per table (full DDL with comments, then typed columns, then names only), scored by
    the linker's table score; the join hints are one item that outranks every table."""
    items = [Item(_table_variants(t), score=t.score, key=t.name) for t in schema.tables]
    if schema.joins:
        joins = SchemaSlice(joins=schema.joins).render()
        top = max((t.score for t in schema.tables), default=0.0) + 1.0
        items.append(Item.of(joins, score=top, key="joins"))
    return items


def few_shot_items(examples: Sequence[FewShotExample]) -> list[Item]:
    """Best-first examples (as ``FewShotStore.select`` returns them); the last is dropped first."""
    n = len(examples)
    return [Item.of(e.render(), score=float(n - i), key=e.id) for i, e in enumerate(examples)]


def error_text(error: ErrorContext) -> str:
    lines = [f"Previous SQL:\n```sql\n{error.previous_sql.strip()}\n```"]
    lines.append(f"Error [{error.code}]: {error.message.strip()}")
    if error.hint:
        lines.append(f"Hint: {error.hint.strip()}")
    lines.append("Return a corrected query that follows all rules above.")
    return "\n".join(lines)


def text2sql_inputs(
    question: str,
    schema: SchemaSlice,
    *,
    metrics: Sequence[MetricDef] = (),
    examples: Sequence[FewShotExample] = (),
    error: ErrorContext | None = None,
    default_limit: int = 100,
) -> ContextInputs:
    """Same ingredients as ``text2sql.prompts.build_messages``, budgeted instead of unbounded."""
    return ContextInputs(
        system_rules=build_system_prompt(default_limit=default_limit),
        objective=f"Question: {question.strip()}",
        metrics=[m.render() for m in metrics],
        schema=schema_items(schema),
        few_shot=few_shot_items(examples),
        error_context=error_text(error) if error else "",
    )
