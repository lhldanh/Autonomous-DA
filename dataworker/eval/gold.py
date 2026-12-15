"""Maintenance CLI for the gold set.

``python -m dataworker.eval.gold fill``   run every reference SQL against the real Olist
                                          database (read-only role, PostgreSQL) and store the
                                          answers plus the dataset version in the task files
``python -m dataworker.eval.gold schema`` rewrite benchmarks/olist/task.schema.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from dataworker.eval.tasks import (
    SCHEMA_PATH,
    TASKS_DIR,
    Answer,
    GoldTask,
    ScalarAnswer,
    TableAnswer,
    dataset_counts_sha256,
    task_json_schema,
)

DEFAULT_DSN = "postgresql://analyst_ro:analyst_ro@localhost:5433/dataworker"


def connect(dsn: str | None = None) -> psycopg.Connection:
    """Read-only session on the olist schema (the role has SELECT only; belt and braces)."""
    conn = psycopg.connect(
        dsn or os.environ.get("DW_OLIST_DSN", DEFAULT_DSN),
        options="-c search_path=olist -c default_transaction_read_only=on",
        connect_timeout=5,
    )
    return conn


def to_json_value(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime | date):
        return v.isoformat()
    return v


def run_reference(conn: psycopg.Connection, sql: str) -> tuple[list[str], list[list[Any]]]:
    cur = conn.execute(sql)  # pyright: ignore[reportArgumentType, reportCallIssue]
    cols = [d.name for d in cur.description or []]
    return cols, [[to_json_value(v) for v in row] for row in cur.fetchall()]


def answer_from_result(columns: list[str], rows: list[list[Any]]) -> Answer:
    if len(rows) == 1 and len(columns) == 1:
        return ScalarAnswer(value=rows[0][0])
    return TableAnswer(columns=columns, rows=rows)


def fill(tasks_dir: Path = TASKS_DIR, dsn: str | None = None) -> None:
    sha = dataset_counts_sha256()
    with connect(dsn) as conn:
        for path in sorted(tasks_dir.glob("*.json")):
            raw = json.loads(path.read_text())
            raw["dataset"] = {"name": "olist", "counts_sha256": sha}
            cols, rows = run_reference(conn, raw["reference_sql"])
            raw["expected_answer"] = answer_from_result(cols, rows).model_dump(mode="json")
            for alt in raw.get("alternatives", []):
                acols, arows = run_reference(conn, alt["reference_sql"])
                alt["expected_answer"] = answer_from_result(acols, arows).model_dump(mode="json")
            task = GoldTask.model_validate(raw)  # fail loudly on a malformed file
            path.write_text(json.dumps(task.model_dump(mode="json"), indent=2) + "\n")
            print(f"filled {task.id}")


def write_schema() -> None:
    SCHEMA_PATH.write_text(json.dumps(task_json_schema(), indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["fill", "schema"])
    args = ap.parse_args()
    if args.command == "fill":
        fill()
    write_schema()


if __name__ == "__main__":
    main()
