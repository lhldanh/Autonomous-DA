"""In-memory connector used to exercise the contract without Spark (runs in CI)."""

from __future__ import annotations

import re
import time

from dataworker.connectors import (
    ColumnInfo,
    ColumnProfile,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
    TableInfo,
    TableProfile,
    validate_select_only,
)

_SIMPLE = re.compile(r"^SELECT \* FROM (\w+)(?: LIMIT (\d+))?$", re.IGNORECASE)


class FakeConnector:
    capabilities = ConnectorCapabilities(kind="other", supports_dry_run=True, max_rows=50)

    def __init__(self) -> None:
        self.cols = [
            ColumnInfo(name="order_id", data_type="int"),
            ColumnInfo(name="status", data_type="string"),
        ]
        self.rows = [[1, "a"], [2, "b"], [3, "c"], [4, "d"]]

    def list_tables(self) -> list[str]:
        return ["orders"]

    def describe_table(self, name: str) -> TableInfo:
        if name != "orders":
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")
        return TableInfo(name=name, columns=self.cols)

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        return self.execute_query(f"SELECT * FROM {name} LIMIT {limit}", max_rows=limit)

    def profile_data(self, name: str) -> TableProfile:
        return TableProfile(
            table=name,
            row_count=len(self.rows),
            columns=[
                ColumnProfile(name=c.name, data_type=c.data_type, null_count=0) for c in self.cols
            ],
        )

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
        artifact_dir: str | None = None,
    ) -> QueryResult:
        normalized = validate_select_only(sql, allowed_tables={"orders"})
        match = _SIMPLE.match(normalized.replace("\n", " ").strip())
        if not match:
            raise ConnectorError(ErrorKind.INVALID_QUERY, "unsupported by fake connector")
        cap = min(max_rows, self.capabilities.max_rows)
        start = time.monotonic()
        rows = self.rows[: int(match.group(2))] if match.group(2) else self.rows
        out = rows[:cap]
        return QueryResult(
            columns=self.cols,
            rows=out,
            row_count=len(out),
            truncated=len(rows) > cap,
            elapsed_ms=int((time.monotonic() - start) * 1000),
            query_id=query_id or "fake",
        )

    def explain_query(self, sql: str) -> ExplainResult:
        validate_select_only(sql, allowed_tables={"orders"})
        return ExplainResult(plan="== fake plan ==")

    def cancel_query(self, query_id: str) -> bool:
        return False

    def close(self) -> None:
        return None
