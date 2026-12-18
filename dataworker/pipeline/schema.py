"""Schema text for prompts when no schema linker is injected (small or unknown datasets)."""

from __future__ import annotations

from dataworker.connectors import Connector

MAX_SCHEMA_CHARS = 12_000


def render_connector_schema(connector: Connector, *, max_chars: int = MAX_SCHEMA_CHARS) -> str:
    """Every table as compact DDL, exactly as the connector registers it (capped)."""
    blocks: list[str] = []
    for table in connector.list_tables():
        info = connector.describe_table(table)
        cols = ",\n".join(f"  {c.name} {c.data_type}" for c in info.columns)
        blocks.append(f"CREATE TABLE {table} (\n{cols}\n);")
    text = "\n\n".join(blocks)
    return text if len(text) <= max_chars else text[: max_chars - 15] + "\n-- (truncated)"


def render_table_list(connector: Connector, *, max_chars: int = 4_000) -> str:
    """One line per table, `name(col, col, ...)`: what the verifier may query (capped, cut on a
    line boundary)."""
    lines: list[str] = []
    for table in connector.list_tables():
        cols = ", ".join(c.name for c in connector.describe_table(table).columns)
        lines.append(f"{table}({cols})")
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit("\n", 1)[0] + "\n-- (more tables: use describe_schema)"
