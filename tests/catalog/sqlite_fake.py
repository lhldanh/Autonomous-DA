"""Multi-table in-memory sqlite `Connector` fake for profiling tests (read-only, records SQL)."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

from dataworker.connectors import (
    ColumnInfo,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
    TableInfo,
    TableProfile,
)

_KINDS = {"INTEGER": "bigint", "REAL": "double", "TEXT": "string"}


class MultiSqliteConnector:
    capabilities = ConnectorCapabilities(kind="other", max_rows=1000)

    def __init__(self, ddl: dict[str, tuple[str, list[tuple[Any, ...]]]]) -> None:
        """``ddl``: table -> (column definitions, rows)."""
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        for table, (cols, rows) in ddl.items():
            self.conn.execute(f"CREATE TABLE {table} ({cols})")
            if rows:
                marks = ",".join("?" * len(rows[0]))
                self.conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        self.conn.commit()
        self.conn.execute("PRAGMA query_only = ON")
        self.tables = list(ddl)
        self.sqls: list[str] = []

    def list_tables(self) -> list[str]:
        return list(self.tables)

    def describe_table(self, name: str) -> TableInfo:
        rows = self.conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        if not rows:
            raise ConnectorError(ErrorKind.NOT_FOUND, f"unknown table {name!r}")
        return TableInfo(
            name=name,
            columns=[ColumnInfo(name=r[1], data_type=_KINDS.get(r[2], "string")) for r in rows],
        )

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        return self.execute_query(f"SELECT * FROM {name} LIMIT {limit}", max_rows=limit)

    def profile_data(self, name: str) -> TableProfile:  # pragma: no cover - unused
        raise NotImplementedError

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        self.sqls.append(sql)
        t0 = time.monotonic()
        try:
            cur = self.conn.execute(sql)
            cap = min(max_rows, self.capabilities.max_rows)
            fetched = cur.fetchmany(cap + 1)
        except sqlite3.Error as exc:
            raise ConnectorError(ErrorKind.INVALID_QUERY, str(exc)) from exc
        rows = [list(r) for r in fetched[:cap]]
        cols = [ColumnInfo(name=d[0], data_type="string") for d in cur.description or []]
        return QueryResult(
            columns=cols,
            rows=rows,
            row_count=len(rows),
            truncated=len(fetched) > cap,
            elapsed_ms=int((time.monotonic() - t0) * 1000),
            query_id=query_id or "q",
        )

    def explain_query(self, sql: str) -> ExplainResult:
        return ExplainResult(plan="")

    def cancel_query(self, query_id: str) -> bool:
        return False

    def close(self) -> None:
        self.conn.close()


ORDERS = [
    (1, "c1", "delivered", 120.0, "2017-01-05"),
    (2, "c2", "delivered", 80.0, "2017-01-09"),
    (3, "c1", "shipped", 45.5, "2017-02-01"),
    (4, "c3", "canceled", None, "2017-02-03"),
    (5, "c2", "delivered", 200.0, "2017-03-11"),
    (6, "c4", "delivered", 100.0, "2017-03-12"),
]
CUSTOMERS = [("c1", "rio"), ("c2", "sao paulo"), ("c3", "rio"), ("c4", "recife"), ("c5", "rio")]
ITEMS = [(1, 1, 10, 60.0), (1, 2, 12, 60.0), (2, 1, 8, 80.0), (3, 1, 8, 45.5), (5, 1, 9, 200.0),
         (5, 2, 9, 0.0), (6, 1, 9, 100.0)]  # fmt: skip
# order_id repeats on purpose; "product_lenght" is a misspelt column; "Order Date" needs quoting.
SCHEMA: dict[str, tuple[str, list[tuple[Any, ...]]]] = {
    "orders": (
        "order_id INTEGER, customer_id TEXT, status TEXT, amount REAL, created_at TEXT",
        ORDERS,
    ),
    "customers": ("customer_id TEXT, city TEXT", CUSTOMERS),
    "order_items": (
        "order_id INTEGER, item_no INTEGER, product_lenght INTEGER, price REAL",
        ITEMS,
    ),
}


def make_connector() -> MultiSqliteConnector:
    return MultiSqliteConnector(SCHEMA)
