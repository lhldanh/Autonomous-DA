"""Row-count validation for the Olist load (pure functions, no database needed)."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CountMismatch:
    table: str
    expected: int | None
    actual: int | None

    def __str__(self) -> str:
        if self.actual is None:
            return f"{self.table}: expected {self.expected} rows but table is missing/not loaded"
        if self.expected is None:
            return f"{self.table}: loaded {self.actual} rows but no expected count was given"
        return f"{self.table}: expected {self.expected} rows, loaded {self.actual}"


def validate_row_counts(
    actual: Mapping[str, int], expected: Mapping[str, int]
) -> list[CountMismatch]:
    """Compare loaded counts to expected counts; return every mismatch (empty list = OK)."""
    mismatches: list[CountMismatch] = []
    for table in sorted(set(actual) | set(expected)):
        exp, act = expected.get(table), actual.get(table)
        if exp != act:
            mismatches.append(CountMismatch(table, exp, act))
    return mismatches


def count_csv_records(path: Path) -> int:
    """Count data records (excluding the header). Uses a real CSV parser because review
    comments contain quoted newlines, so counting lines would overcount."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return sum(1 for _ in reader)


def load_expected_counts(path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in raw.items()}


def write_expected_counts(path: Path, counts: Mapping[str, int]) -> None:
    path.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n", encoding="utf-8")
