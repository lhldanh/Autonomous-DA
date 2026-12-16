"""Execution-accuracy comparator: a produced result set against an expected answer."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from dataworker.connectors.typing import coerce_rows
from dataworker.eval.tasks import (
    Answer,
    ComparisonRules,
    GoldTask,
    ScalarAnswer,
    TableAnswer,
)

_MAX_COLUMN_PERMUTATIONS_WIDTH = 7


@dataclass(frozen=True, slots=True)
class Verdict:
    correct: bool
    reason: str
    matched: str | None = None  # "primary" or the alternative label that matched


def comparable_rows(columns: Sequence[Any], rows: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Rows from a connector result with DECIMAL cells turned into floats.

    Delegates to the shared declared-type coercion (``dataworker.connectors.typing``): the type
    comes from the column's ``data_type``, never from guessing at strings (a numeric-looking
    string column stays a string, see ``test_numeric_string_is_not_a_number``).
    """
    return coerce_rows(columns, rows, decimals_as_float=True)


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float | Decimal) and not isinstance(v, bool)


def _norm(v: Any, rules: ComparisonRules) -> Any:
    if v is None:
        return None
    if _is_number(v):
        return float(v)
    if isinstance(v, bool):
        return v
    s = str(v).strip()
    return s if rules.case_sensitive else s.lower()


def _equal(a: Any, b: Any, rules: ComparisonRules) -> bool:
    """``a`` is the produced value, ``b`` the expected one (both already normalised)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(a - b) <= max(rules.abs_tol, rules.rel_tol * abs(b))
    if isinstance(a, bool) or isinstance(b, bool):
        # bool vs 0/1 integers from engines that return tinyint
        return float(a) == float(b) if _is_number(a) or _is_number(b) else a == b
    if isinstance(a, str) and isinstance(b, float):
        return _is_canonical_number(a) and abs(float(a) - b) <= max(
            rules.abs_tol, rules.rel_tol * abs(b)
        )
    return a == b


def _is_canonical_number(s: str) -> bool:
    """A plain integer or decimal with no leading zero, so ``'201701'`` equals 201701 but a zip
    prefix such as ``'01310'`` never equals 1310."""
    return re.fullmatch(r"-?(0|[1-9]\d*)(\.\d+)?", s) is not None


def _rows_equal(got: Sequence[Any], exp: Sequence[Any], rules: ComparisonRules) -> bool:
    return all(_equal(a, b, rules) for a, b in zip(got, exp, strict=True))


def _match_rows(got: list[list[Any]], exp: list[list[Any]], rules: ComparisonRules) -> bool:
    if rules.order_sensitive:
        return all(_rows_equal(g, e, rules) for g, e in zip(got, exp, strict=True))
    remaining = list(got)
    for e in exp:
        for i, g in enumerate(remaining):
            if _rows_equal(g, e, rules):
                del remaining[i]
                break
        else:
            return False
    return not remaining


def compare_table(
    rows: list[list[Any]], expected: TableAnswer, rules: ComparisonRules
) -> tuple[bool, str]:
    if len(rows) != len(expected.rows):
        return False, f"row count {len(rows)} != expected {len(expected.rows)}"
    width = len(expected.columns)
    if any(len(r) != width for r in rows):
        got_w = len(rows[0]) if rows else 0
        return False, f"column count {got_w} != expected {width}"
    got = [[_norm(v, rules) for v in r] for r in rows]
    exp = [[_norm(v, rules) for v in r] for r in expected.rows]
    if not exp:
        return True, "both empty"
    if rules.column_order_sensitive or width > _MAX_COLUMN_PERMUTATIONS_WIDTH:
        perms: Any = [tuple(range(width))]
    else:
        perms = itertools.permutations(range(width))
    for perm in perms:
        permuted = [[r[i] for i in perm] for r in got]
        if _match_rows(permuted, exp, rules):
            return True, "match"
    kind = "ordered" if rules.order_sensitive else "unordered"
    return False, f"values differ from expected ({kind} table comparison)"


def compare_answer(
    columns: Sequence[str], rows: list[list[Any]], expected: Answer, rules: ComparisonRules
) -> tuple[bool, str]:
    del columns  # names never matter; see ComparisonRules
    if isinstance(expected, ScalarAnswer):
        if len(rows) != 1 or len(rows[0]) != 1:
            shape = f"{len(rows)} rows x {len(rows[0]) if rows else 0} cols"
            return False, f"expected a single value, got {shape}"
        ok = _equal(_norm(rows[0][0], rules), _norm(expected.value, rules), rules)
        return (True, "match") if ok else (False, f"value {rows[0][0]!r} != {expected.value!r}")
    return compare_table(rows, expected, rules)


def compare_to_task(
    task: GoldTask, columns: Sequence[str], rows: list[list[Any]], *, truncated: bool = False
) -> Verdict:
    """Correct when the result matches the primary answer or any accepted alternative."""
    if truncated:
        return Verdict(False, "result was truncated by the row cap")
    reasons: list[str] = []
    for label, answer in task.accepted_answers:
        ok, reason = compare_answer(columns, rows, answer, task.comparison)
        if ok:
            return Verdict(True, reason, matched=label)
        reasons.append(f"{label}: {reason}")
    return Verdict(False, "; ".join(reasons))
