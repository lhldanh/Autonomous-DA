"""Adapters from the existing text2sql / planning objects to context sections.

They only read those objects; nothing in the pipeline has to change to use them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dataworker.connectors.base import (
    ColumnScale,
    Connector,
    ConnectorError,
    ScaleStatsProvider,
    TableScale,
)
from dataworker.context.layout import ContextInputs
from dataworker.context.sections import Item
from dataworker.text2sql.fewshot import FewShotExample
from dataworker.text2sql.linking import SchemaSlice, SliceTable
from dataworker.text2sql.prompts import ErrorContext, build_system_prompt
from dataworker.text2sql.semantic import MetricDef

LARGE_TABLE_ROWS = 10_000_000
_RANGE_COLUMNS = 5
_TEMPORAL = ("date", "timestamp")
_NUMERIC = ("int", "uint", "float", "double", "decimal")


def humanize_count(n: int) -> str:
    for unit, size in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if n >= size:
            value = n / size
            return f"{value:.1f}".rstrip("0").rstrip(".") + unit
    return str(n)


def humanize_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.1f}".rstrip("0").rstrip(".") + f" {unit}"
        value /= 1024
    return f"{value:.1f}".rstrip("0").rstrip(".") + " TB"


def _range_columns(scale: TableScale) -> list[ColumnScale]:
    """Columns whose min/max help write filters: temporal first, then numeric, capped."""
    usable = [c for c in scale.columns if c.has_stats and c.min is not None and c.max is not None]
    temporal = [c for c in usable if c.data_type.startswith(_TEMPORAL)]
    numeric = [c for c in usable if c.data_type.startswith(_NUMERIC)]
    return (temporal + numeric)[:_RANGE_COLUMNS]


def scale_note(scale: TableScale, *, ranges: bool = True) -> str:
    """One comment line with the table's size from file metadata (ADA-165), for the schema section.

    ``ranges=False`` gives the short form (rows and size only)."""
    parts: list[str] = []
    if scale.row_count is not None:
        approx = "" if scale.exact else "~"
        parts.append(f"{approx}{humanize_count(scale.row_count)} rows")
    parts.append(f"{scale.file_count} files, {humanize_bytes(scale.size_bytes)}")
    if scale.partition_columns:
        parts.append("partitioned by " + ", ".join(scale.partition_columns))
    if ranges:
        parts += [f"{c.name} {c.min}..{c.max}" for c in _range_columns(scale)]
    note = f"-- scale: {'; '.join(parts)}"
    if scale.row_count is not None and scale.row_count >= LARGE_TABLE_ROWS:
        note += " (large: filter early and aggregate before selecting rows)"
    return note


def scales_from_connector(
    connector: Connector, tables: Sequence[str] | None = None
) -> dict[str, TableScale]:
    """Scale of each table (default: all) when the connector can read it from metadata; tables
    that fail or a connector without the capability simply have no entry."""
    if not isinstance(connector, ScaleStatsProvider):
        return {}
    out: dict[str, TableScale] = {}
    for name in tables if tables is not None else connector.list_tables():
        try:
            out[name] = connector.table_scale(name)
        except ConnectorError:
            continue
    return out


def _with_scale(variants: tuple[str, ...], scale: TableScale) -> tuple[str, ...]:
    """Scale line on every variant but the smallest, where it shrinks to a ``~N rows`` suffix."""
    if len(variants) == 1:
        return (f"{scale_note(scale)}\n{variants[0]}",)
    rows = f" ~{humanize_count(scale.row_count)} rows" if scale.row_count is not None else ""
    out = [f"{scale_note(scale)}\n{variants[0]}"]
    out += [f"{scale_note(scale, ranges=False)}\n{v}" for v in variants[1:-1]]
    out.append(variants[-1] + rows)
    return tuple(dict.fromkeys(out))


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


def schema_items(schema: SchemaSlice, scales: Mapping[str, TableScale] | None = None) -> list[Item]:
    """One item per table (full DDL with comments, then typed columns, then names only), scored by
    the linker's table score; the join hints are one item that outranks every table. ``scales``
    (table name -> metadata scale) adds a size line that is kept in the shrunk variants too."""
    items = []
    for t in schema.tables:
        variants = _table_variants(t)
        scale = (scales or {}).get(t.name)
        if scale is not None:
            variants = _with_scale(variants, scale)
        items.append(Item(variants, score=t.score, key=t.name))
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
    scales: Mapping[str, TableScale] | None = None,
) -> ContextInputs:
    """Same ingredients as ``text2sql.prompts.build_messages``, budgeted instead of unbounded."""
    return ContextInputs(
        system_rules=build_system_prompt(default_limit=default_limit),
        objective=f"Question: {question.strip()}",
        metrics=[m.render() for m in metrics],
        schema=schema_items(schema, scales),
        few_shot=few_shot_items(examples),
        error_context=error_text(error) if error else "",
    )
