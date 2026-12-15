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
