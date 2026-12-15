"""Schema catalog the validator checks references against (tables and their columns)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dataworker.connectors.base import Connector


class SchemaCatalog:
    """Immutable, case-insensitive map ``table -> columns``.

    Names are matched case-insensitively (Spark's default) but reported in their declared
    spelling so hints show what the schema really calls things.
    """

    def __init__(self, tables: Mapping[str, Sequence[str]]) -> None:
        self._tables: dict[str, list[str]] = {t.lower(): list(cols) for t, cols in tables.items()}
        self._names: dict[str, str] = {t.lower(): t for t in tables}

    @classmethod
    def from_connector(cls, connector: Connector) -> SchemaCatalog:
        """Snapshot table and column names via ``list_tables``/``describe_table`` (no data read)."""
        return cls(
            {
                name: [c.name for c in connector.describe_table(name).columns]
                for name in connector.list_tables()
            }
        )

    @property
    def table_names(self) -> list[str]:
        return sorted(self._names.values())

    def has_table(self, name: str) -> bool:
        return name.lower() in self._tables

    def columns(self, table: str) -> list[str] | None:
        cols = self._tables.get(table.lower())
        return list(cols) if cols is not None else None

    def canonical_name(self, table: str) -> str:
        return self._names.get(table.lower(), table)
