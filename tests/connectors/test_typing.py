"""Declared-type coercion of connector cells (the rule documented in docs/sql-safety.md)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from dataworker.connectors import ColumnInfo, QueryResult
from dataworker.connectors.typing import coerce_cell, coerce_rows, column_kind, decimal_spec
from dataworker.execution import LocalArtifactStore
from dataworker.execution.artifacts import Provenance
from dataworker.execution.executor import to_frame


def test_decimal_spec_parsing() -> None:
    assert decimal_spec("decimal(38,2)") == (38, 2)
    assert decimal_spec("DECIMAL( 10 , 0 )") == (10, 0)
    assert decimal_spec("decimal(7)") == (7, 0)
    assert decimal_spec("decimal") == (10, 0)  # Spark default
    assert decimal_spec("string") is None and decimal_spec("decimals") is None


def test_low_precision_decimal_becomes_float() -> None:
    v = coerce_cell("decimal(15,2)", "705220.61")
    assert isinstance(v, float) and v == pytest.approx(705220.61)
    assert coerce_cell("decimal(10,0)", "42") == pytest.approx(42.0)
    assert isinstance(coerce_cell("decimal(10,0)", "42"), float)


def test_high_precision_decimal_stays_exact() -> None:
    v = coerce_cell("decimal(38,2)", "123456789012345678901234567890123456.78")
    assert v == Decimal("123456789012345678901234567890123456.78")
    assert column_kind("decimal(16,2)") == "decimal" and column_kind("decimal(15,2)") == "float"


def test_precision_beyond_38_is_left_a_string() -> None:
    assert column_kind("decimal(40,2)") == "string_decimal"
    assert coerce_cell("decimal(40,2)", "1.50") == "1.50"
    assert coerce_cell("decimal(40,2)", "1.50", decimals_as_float=True) == pytest.approx(1.5)


def test_nulls_and_unparseable_cells_pass_through() -> None:
    assert coerce_cell("decimal(10,2)", None) is None
    assert coerce_cell("decimal(10,2)", "n/a") == "n/a"
    assert coerce_cell("bigint", None) is None


def test_integer_strings_follow_the_declared_type() -> None:
    assert coerce_cell("bigint", "9007199254740993") == 9007199254740993
    assert coerce_cell("int", "7") == 7


@pytest.mark.parametrize("dtype", ["string", "boolean", "date", "timestamp", "array<int>"])
def test_other_types_are_untouched(dtype: str) -> None:
    assert coerce_cell(dtype, "01310") == "01310"
    assert coerce_cell(dtype, "2017-01-05") == "2017-01-05"
    assert coerce_cell(dtype, True) is True


def test_string_column_with_numeric_looking_values_stays_a_string() -> None:
    cols = [
        ColumnInfo(name="zip", data_type="string"),
        ColumnInfo(name="amt", data_type="decimal(10,2)"),
    ]
    out = coerce_rows(cols, [["01310", "1.50"], ["1310", None]])
    assert out == [["01310", pytest.approx(1.5)], ["1310", None]]


def _result(columns: list[tuple[str, str]], rows: list[list[object]]) -> QueryResult:
    return QueryResult(
        columns=[ColumnInfo(name=n, data_type=t) for n, t in columns],
        rows=rows,
        row_count=len(rows),
        truncated=False,
        elapsed_ms=1,
        query_id="q",
    )


def test_frame_dtypes_and_parquet_round_trip(tmp_path: Path) -> None:
    res = _result(
        [
            ("zip", "string"),
            ("small", "decimal(12,2)"),
            ("big", "decimal(38,2)"),
            ("n", "bigint"),
            ("ok", "boolean"),
            ("d", "date"),
        ],
        [
            ["01310", "705220.61", "99999999999999999999.99", 3, True, "2017-01-05"],
            ["1310", None, None, None, None, None],
        ],
    )
    frame = to_frame(res)
    assert frame.schema == pl.Schema(
        {
            "zip": pl.String,
            "small": pl.Float64,
            "big": pl.Decimal(38, 2),
            "n": pl.Int64,
            "ok": pl.Boolean,
            "d": pl.String,
        }
    )
    store = LocalArtifactStore(tmp_path)
    prov = Provenance(
        normalized_sql="select 1",
        original_sql_sha256="0" * 64,
        connector_kind="other",
        dialect="spark",
        tables=[],
        columns=[],
        started_at="2026-01-01T00:00:00+00:00",
        elapsed_ms=1,
        row_count=2,
        row_cap=10,
        truncated=False,
        limit_enforced=None,
        executor_version="1",
        query_id="q",
    )
    back = store.read_table(store.put(frame, prov).artifact_id)
    assert back.schema == frame.schema
    assert back["zip"].to_list() == ["01310", "1310"]
    assert back["small"][0] == pytest.approx(705220.61)
    assert back["big"][0] == Decimal("99999999999999999999.99")


def test_exact_decimal_objects_become_floats_only_when_asked() -> None:
    assert coerce_cell("decimal(18,2)", Decimal("7.00")) == Decimal("7.00")
    out = coerce_cell("decimal(18,2)", Decimal("7.00"), decimals_as_float=True)
    assert isinstance(out, float) and out == pytest.approx(7.0)
