"""L1 checks on artifacts materialized from DECIMAL (string) connector cells.

Before the executor coerced by declared type, a `decimal(38,2)` column was a polars String and
`claim_number` found "no claimed number in the artifact".
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import polars as pl

from dataworker.connectors import ColumnInfo, QueryResult
from dataworker.execution.executor import to_frame
from dataworker.verification import Severity, verify_deterministic
from dataworker.verification.checks import CHECK_CLAIM_NUMBER, CHECK_NULLS, CHECK_NUMERIC
from tests.verification.helpers import art, finding, sev


def frame(decl: str, values: list[Any]) -> pl.DataFrame:
    res = QueryResult(
        columns=[
            ColumnInfo(name="k", data_type="string"),
            ColumnInfo(name="score", data_type=decl),
        ],
        rows=[["a", v] for v in values],
        row_count=len(values),
        truncated=False,
        elapsed_ms=1,
        query_id="q",
    )
    return to_frame(res)


def test_claim_number_matches_decimal_column() -> None:
    claim = "average review score 4.09"
    for decl in ("decimal(10,2)", "decimal(38,2)"):
        report = verify_deterministic(finding(claim), [art(frame(decl, ["4.09"]))])
        assert sev(report, CHECK_CLAIM_NUMBER) is Severity.INFO, decl


def test_claim_number_still_rejects_a_wrong_number() -> None:
    report = verify_deterministic(
        finding("average review score 4.5"), [art(frame("decimal(10,2)", ["4.09"]))]
    )
    assert sev(report, CHECK_CLAIM_NUMBER) is Severity.FAIL


def test_numeric_sanity_and_nulls_work_on_decimal_columns() -> None:
    df = frame("decimal(38,2)", ["1.50", None, "3.25"])
    assert df["score"].dtype == pl.Decimal(38, 2) and df["score"][2] == Decimal("3.25")
    report = verify_deterministic(finding("score is 3.25"), [art(df)])
    assert sev(report, CHECK_NUMERIC) is not Severity.FAIL
    assert sev(report, CHECK_NULLS) in (Severity.INFO, Severity.WARN)
