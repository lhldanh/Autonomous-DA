from __future__ import annotations

from decimal import Decimal
from typing import Any

from dataworker.eval.compare import compare_answer, compare_table
from dataworker.eval.tasks import ComparisonRules, ScalarAnswer, TableAnswer


def table(cols: list[str], rows: list[list[Any]]) -> TableAnswer:
    return TableAnswer(columns=cols, rows=rows)


def test_scalar_tolerance_and_types() -> None:
    exp = ScalarAnswer(value=2.5665)
    rules = ComparisonRules(abs_tol=0.01)
    assert compare_answer(["x"], [[Decimal("2.57")]], exp, rules)[0]
    assert not compare_answer(["x"], [[2.6]], exp, rules)[0]
    assert compare_answer(["x"], [[3]], ScalarAnswer(value=3), ComparisonRules())[0]
    assert compare_answer(["x"], [[3.0]], ScalarAnswer(value=3), ComparisonRules())[0]


def test_scalar_shape_must_be_one_by_one() -> None:
    exp = ScalarAnswer(value=1)
    assert not compare_answer(["a", "b"], [[1, 2]], exp, ComparisonRules())[0]
    assert not compare_answer(["a"], [[1], [1]], exp, ComparisonRules())[0]
    assert not compare_answer(["a"], [], exp, ComparisonRules())[0]


def test_relative_tolerance() -> None:
    exp = ScalarAnswer(value=1_000_000.0)
    assert compare_answer(["x"], [[1_000_000.5]], exp, ComparisonRules(rel_tol=1e-6))[0]
    assert not compare_answer(["x"], [[1_000_100.0]], exp, ComparisonRules(rel_tol=1e-6))[0]


def test_unordered_rows_and_column_names_ignored() -> None:
    exp = table(["state", "n"], [["SP", 3], ["RJ", 2]])
    assert compare_table([["RJ", 2], ["SP", 3]], exp, ComparisonRules())[0]


def test_ordered_rows_enforced() -> None:
    exp = table(["state", "n"], [["SP", 3], ["RJ", 2]])
    rules = ComparisonRules(order_sensitive=True)
    assert compare_table([["SP", 3], ["RJ", 2]], exp, rules)[0]
    assert not compare_table([["RJ", 2], ["SP", 3]], exp, rules)[0]


def test_column_order_insensitive_by_default_and_strict_on_request() -> None:
    exp = table(["state", "n"], [["SP", 3], ["RJ", 2]])
    swapped = [[3, "SP"], [2, "RJ"]]
    assert compare_table(swapped, exp, ComparisonRules())[0]
    assert not compare_table(swapped, exp, ComparisonRules(column_order_sensitive=True))[0]


def test_extra_missing_columns_and_rows_fail() -> None:
    exp = table(["state", "n"], [["SP", 3]])
    assert not compare_table([["SP", 3, 1]], exp, ComparisonRules())[0]
    assert not compare_table([["SP"]], exp, ComparisonRules())[0]
    assert not compare_table([["SP", 3], ["RJ", 2]], exp, ComparisonRules())[0]
    assert not compare_table([], exp, ComparisonRules())[0]


def test_duplicate_rows_are_multiset_matched() -> None:
    exp = table(["v"], [[1], [1], [2]])
    assert compare_table([[2], [1], [1]], exp, ComparisonRules())[0]
    assert not compare_table([[2], [2], [1]], exp, ComparisonRules())[0]


def test_strings_trim_and_case() -> None:
    exp = table(["s"], [["SP"]])
    assert compare_table([[" sp "]], exp, ComparisonRules())[0]
    assert not compare_table([[" sp "]], exp, ComparisonRules(case_sensitive=True))[0]


def test_null_and_nan_handling() -> None:
    assert compare_table([[None]], table(["v"], [[None]]), ComparisonRules())[0]
    assert not compare_table([[None]], table(["v"], [[0]]), ComparisonRules())[0]
    assert not compare_answer(["v"], [[float("nan")]], ScalarAnswer(value=1.0), ComparisonRules())[
        0
    ]


def test_canonical_numeric_string_matches_a_number_but_zip_prefix_does_not() -> None:
    # a YYYYMM month returned as text is the same value as the expected number ...
    assert compare_answer(["v"], [["201701"]], ScalarAnswer(value=201701), ComparisonRules())[0]
    # ... but a leading zero (zip prefix, id) is a different value, never coerced
    assert not compare_answer(["v"], [["01310"]], ScalarAnswer(value=1310), ComparisonRules())[0]
    assert not compare_answer(["v"], [["abc"]], ScalarAnswer(value=3), ComparisonRules())[0]


def test_comparable_rows_converts_only_decimal_columns() -> None:
    from dataworker.connectors import ColumnInfo
    from dataworker.eval.compare import comparable_rows

    cols = [
        ColumnInfo(name="rev", data_type="decimal(38,2)", nullable=True),
        ColumnInfo(name="zip", data_type="string", nullable=True),
    ]
    out = comparable_rows(cols, [["10.50", "01310"], [None, "99"]])
    assert out == [[10.5, "01310"], [None, "99"]]
    exp = table(["rev", "zip"], [[10.5, "01310"]])
    assert compare_table(out[:1], exp, ComparisonRules())[0]
