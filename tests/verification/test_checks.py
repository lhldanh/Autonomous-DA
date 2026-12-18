"""Table-driven tests for every L1 check, positive and negative."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from dataworker.verification import Severity, verify_deterministic
from dataworker.verification.checks import (
    CHECK_CLAIM_NUMBER,
    CHECK_FAN_OUT,
    CHECK_NULLS,
    CHECK_NUMERIC,
    CHECK_ROW_COUNT,
    CHECK_TIME_WINDOW,
    CHECK_UNITS,
    static_fan_out_risks,
)
from dataworker.verification.deterministic import CHECK_EVIDENCE
from tests.verification.helpers import art, finding, sev

F, W, P = Severity.FAIL, Severity.WARN, Severity.INFO

# (id, check name, claim, artifact kwargs, expected worst severity for that check)
CASES: list[tuple[str, str, str, dict[str, Any], Severity]] = [
    # --- row count
    ("empty", CHECK_ROW_COUNT, "Revenue was 5", {"data": {"v": []}}, F),
    (
        "truncated-total",
        CHECK_ROW_COUNT,
        "Total orders were 5",
        {"data": {"v": [5]}, "truncated": True},
        F,
    ),
    (
        "truncated-plain",
        CHECK_ROW_COUNT,
        "Sellers are 5 and 6",
        {"data": {"v": [5, 6]}, "truncated": True},
        W,
    ),
    ("single-row-per", CHECK_ROW_COUNT, "Revenue per state was 5", {"data": {"v": [5]}}, W),
    ("single-row-top", CHECK_ROW_COUNT, "The top 5 states had 5 orders", {"data": {"v": [5]}}, W),
    (
        "single-row-top1-ok",
        CHECK_ROW_COUNT,
        "The top 1 state had 5 orders",
        {"data": {"v": [5]}},
        P,
    ),
    (
        "single-row-scalar-ok",
        CHECK_ROW_COUNT,
        "There were 5 delivered orders",
        {"data": {"v": [5]}},
        P,
    ),
    ("rows-ok", CHECK_ROW_COUNT, "Revenue per state: 5", {"data": {"v": [5, 6]}}, P),
    # --- nulls
    (
        "all-null-numeric",
        CHECK_NULLS,
        "Average was 5",
        {"data": {"v": [None, None]}, "schema": {"v": pl.Float64}},
        F,
    ),
    (
        "all-null-text",
        CHECK_NULLS,
        "State was 5",
        {"data": {"v": [5, 6], "s": [None, None]}, "schema": {"v": pl.Int64, "s": pl.String}},
        W,
    ),
    (
        "mostly-null",
        CHECK_NULLS,
        "Score was 5",
        {"data": {"v": [5, None, None, None]}, "schema": {"v": pl.Int64}},
        W,
    ),
    (
        "nulls-ok",
        CHECK_NULLS,
        "Score was 5",
        {"data": {"v": [5, None, 1, 1]}, "schema": {"v": pl.Int64}},
        P,
    ),
    # --- numeric sanity
    ("negative-revenue", CHECK_NUMERIC, "Revenue was 5", {"data": {"revenue": [5.0, -2.0]}}, F),
    ("negative-count", CHECK_NUMERIC, "Orders were 5", {"data": {"order_count": [5, -1]}}, F),
    (
        "negative-delta-ok",
        CHECK_NUMERIC,
        "Change was 5",
        {"data": {"revenue_change": [5.0, -2.0]}},
        P,
    ),
    ("nan", CHECK_NUMERIC, "Avg was 5", {"data": {"avg_x": [5.0, float("nan")]}}, F),
    ("inf", CHECK_NUMERIC, "Avg was 5", {"data": {"avg_x": [5.0, float("inf")]}}, F),
    (
        "pct-over-100-late-skipped",
        CHECK_NUMERIC,
        "Late was 120",
        {"data": {"late_pct": [120.0]}},
        P,
    ),
    (
        "share-lone-over-100-not-a-share",
        CHECK_NUMERIC,
        "Share was 140",
        {"data": {"share": [140.0]}},
        P,
    ),
    (
        "share-plain-name-few-outliers-fails",
        CHECK_NUMERIC,
        "Share was 140",
        {"data": {"share": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 140.0]}},
        F,
    ),
    (
        "shares-sum-fraction",
        CHECK_NUMERIC,
        "Share of total was 0.7 and 0.6",
        {"data": {"share": [0.7, 0.6]}},
        F,
    ),
    (
        "shares-sum-percent",
        CHECK_NUMERIC,
        "Share of total was 70 and 60",
        {"data": {"share_pct": [70.0, 60.0]}},
        F,
    ),
    ("shares-ok", CHECK_NUMERIC, "Shares were 0.7 and 0.3", {"data": {"share": [0.7, 0.3]}}, P),
    (
        "shares-rounding-ok",
        CHECK_NUMERIC,
        "Shares were 33.4, 33.4, 33.3",
        {"data": {"share_pct": [33.4, 33.4, 33.3]}},
        P,
    ),
    (
        "negative-pct",
        CHECK_NUMERIC,
        "Pct was 5",
        {"data": {"pct": [5.0, 6.0, 7.0, 8.0, 9.0, -1.0]}},
        F,
    ),
    (
        "negative-pct-few-values-not-a-share",
        CHECK_NUMERIC,
        "Pct was 5",
        {"data": {"pct": [5.0, -1.0]}},
        P,
    ),
    # pipeline-accuracy regressions: t21 (growth is signed and unbounded), t34 (a per-group rate
    # has its own denominator, so its rows need not sum to 100)
    (
        "growth-pct-signed",
        CHECK_NUMERIC,
        "Monthly growth",
        {"data": {"growth_pct": [None, 109.51, 53.36, -5.16, -26.5]}},
        P,
    ),
    (
        "per-group-rate-sums-past-100",
        CHECK_NUMERIC,
        "Same-state items",
        {"data": {"same_state_pct": [76.27, 7.66, 12.92, 5.23, 14.25]}},
        P,
    ),
    ("rate-over-100-not-a-share", CHECK_NUMERIC, "Late", {"data": {"same_state_pct": [101.0]}}, P),
    # b1_3 real-run shapes: a per-state late share and pairwise-comparison shares are not
    # partitions of a whole, whatever they sum to
    (
        "late-share-per-state",
        CHECK_NUMERIC,
        "AL had a late share of 0.24",
        {
            "data": {
                "state": ["AL", "MA", "PI"],
                "n": [397, 717, 476],
                "late_share": [0.24, 0.2, 0.16],
            }
        },
        P,
    ),
    (
        "pairwise-share-a-b",
        CHECK_NUMERIC,
        "AL vs MA",
        {
            "data": {
                "a": ["AL", "AL"],
                "b": ["MA", "PI"],
                "share_a": [0.24, 0.24],
                "share_b": [0.2, 0.16],
            }
        },
        P,
    ),
    (
        "share-of-total-over-100-keyed-fails",
        CHECK_NUMERIC,
        "Share of total by state",
        {"data": {"state": ["SP", "RJ"], "share_of_total": [0.7, 0.6]}},
        F,
    ),
    (
        "ambiguous-share-sum-only-warns",
        CHECK_NUMERIC,
        "Shares by state and year",
        {"data": {"state": ["SP", "RJ"], "year": ["2017", "2017"], "share": [0.7, 0.6]}},
        W,
    ),
    (
        "two-share-columns-only-warn",
        CHECK_NUMERIC,
        "Shares",
        {"data": {"state": ["SP", "RJ"], "share_2017": [0.7, 0.6], "share_2018": [0.5, 0.5]}},
        W,
    ),
    (
        "late-share-over-100-not-a-share",
        CHECK_NUMERIC,
        "Late",
        {"data": {"state": ["SP"], "late_share": [120.0]}},
        P,
    ),
    # b2_2: a per-category cancellation share (each row its own rate) and a correlation column
    (
        "b2-cancel-share-per-category",
        CHECK_NUMERIC,
        "Share of canceled orders by category",
        {
            "data": {
                "category": [f"c{i}" for i in range(74)],
                "canceled_order_share": [0.0, 0.02, 0.05] * 24 + [1.0, 0.5],
            }
        },
        P,
    ),
    (
        "b2-cancel-share-percent-scale",
        CHECK_NUMERIC,
        "Share of total canceled orders by category",
        {
            "data": {
                "category": [f"c{i}" for i in range(74)],
                "canceled_order_share": [50.0, 20.0, 5.0] * 24 + [100.0, 50.0],
            }
        },
        P,
    ),
    (
        "b2-pearson-share-column-negative",
        CHECK_NUMERIC,
        "Cancellation share correlates with delivery days",
        {
            "data": {
                "category": ["a", "b", "c"],
                "pearson_cancel_share_vs_delivery_days": [-0.15, 0.05, 0.3],
            }
        },
        P,
    ),
    (
        "share-sum-without-composition-claim-warns",
        CHECK_NUMERIC,
        "Order shares by state were high",
        {"data": {"state": ["SP", "RJ"], "order_share": [0.7, 0.6]}},
        W,
    ),
    (
        "share-sum-repeated-categories-warns",
        CHECK_NUMERIC,
        "Share of total by state",
        {"data": {"state": ["SP", "SP"], "order_share": [0.7, 0.6]}},
        W,
    ),
    # b1_5: "0%" against a fraction column of 0 is the same value in both units
    (
        "zero-percent-vs-zero-fraction",
        CHECK_UNITS,
        "Seller cancellation rates ranged from 0% to 5.66%",
        {"data": {"cancellation_rate": [0.0, 0.0566]}},
        P,
    ),
    # --- claim number in artifact
    ("number-present", CHECK_CLAIM_NUMBER, "There were 9,406 orders", {"data": {"n": [9406]}}, P),
    (
        "number-rounded",
        CHECK_CLAIM_NUMBER,
        "Revenue was 1.2 million",
        {"data": {"r": [1_234_567.0]}},
        P,
    ),
    ("number-absent", CHECK_CLAIM_NUMBER, "There were 9,500 orders", {"data": {"n": [9406]}}, F),
    (
        "number-partly-absent",
        CHECK_CLAIM_NUMBER,
        "Orders grew from 100 to 125, up 40%",
        {"data": {"n": [100, 125]}},
        W,
    ),
    (
        "number-row-count",
        CHECK_CLAIM_NUMBER,
        "The top 3 states are listed",
        {"data": {"s": ["a", "b", "c"]}},
        P,
    ),
    (
        "number-percent-as-fraction",
        CHECK_CLAIM_NUMBER,
        "Late rate was 8.1%",
        {"data": {"late_rate": [0.081]}},
        P,
    ),
    ("no-numbers", CHECK_CLAIM_NUMBER, "Sales rose in SP", {"data": {"n": [1]}}, P),
    # --- units
    ("pct-fraction-ok", CHECK_UNITS, "Late rate was 8.1%", {"data": {"late_rate": [0.081]}}, P),
    ("pct-raw-ok", CHECK_UNITS, "Late rate was 8.1%", {"data": {"late_pct": [8.1]}}, P),
    ("pct-unit-mismatch", CHECK_UNITS, "Late rate was 0.08%", {"data": {"late_rate": [0.08]}}, F),
    # --- time window
    (
        "window-match",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-01-01' AND d < '2018-01-01'",
        },
        P,
    ),
    (
        "window-year-func",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE YEAR(purchased_at) = 2017",
        },
        P,
    ),
    (
        "window-extract",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE EXTRACT(YEAR FROM purchased_at) = 2017",
        },
        P,
    ),
    (
        "window-between",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d BETWEEN '2017-01-01' AND '2017-12-31'",
        },
        P,
    ),
    (
        "window-half-year",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-01-01' AND d < '2017-07-01'",
        },
        F,
    ),
    (
        "window-exclusive-end-day-in-claim",  # t04: the end day is named, but excluded
        CHECK_TIME_WINDOW,
        "Orders from 2017-01-01 (inclusive) to 2018-01-01 (exclusive) were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-01-01' AND d < '2018-01-01'",
        },
        P,
    ),
    (
        "window-operator-bound-in-claim",  # t24: "... >= 2017-01-01 and < 2018-09-01"
        CHECK_TIME_WINDOW,
        "Filter purchase timestamp >= 2017-01-01 and < 2018-09-01; 20 rows",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-01-01' AND d < '2018-09-01'",
        },
        P,
    ),
    (
        "window-exclusive-marker-clipped",  # the claim is clipped upstream: "(e..."
        CHECK_TIME_WINDOW,
        "Orders from 2017-01-01 (inclusive) to 2018-01-01 (e...: 12 rows",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-01-01' AND d < '2018-01-01'",
        },
        P,
    ),
    (
        "window-wrong-year",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {"data": {"n": [5]}, "sql": "SELECT COUNT(*) AS n FROM orders WHERE YEAR(d) = 2018"},
        F,
    ),
    (
        "window-wider",
        CHECK_TIME_WINDOW,
        "Orders in Q2 2017 were 5",
        {"data": {"n": [5]}, "sql": "SELECT COUNT(*) AS n FROM orders WHERE YEAR(d) = 2017"},
        W,
    ),
    (
        "window-quarter-ok",
        CHECK_TIME_WINDOW,
        "Orders in Q2 2017 were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) AS n FROM orders WHERE d >= '2017-04-01' AND d < '2017-07-01'",
        },
        P,
    ),
    (
        "window-month-ok",
        CHECK_TIME_WINDOW,
        "In March 2018 orders were 5",
        {
            "data": {"n": [5]},
            "sql": "SELECT COUNT(*) FROM orders WHERE d >= DATE '2018-03-01' AND d <= '2018-03-31'",
        },
        P,
    ),
    (
        "window-no-filter",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {"data": {"n": [5]}, "sql": "SELECT COUNT(*) AS n FROM orders"},
        W,
    ),
    (
        "window-no-period",
        CHECK_TIME_WINDOW,
        "Orders were 5",
        {"data": {"n": [5]}, "sql": "SELECT COUNT(*) AS n FROM orders"},
        P,
    ),
    (
        "window-unparseable-sql",
        CHECK_TIME_WINDOW,
        "Orders in 2017 were 5",
        {"data": {"n": [5]}, "sql": "SELEC ((("},
        W,
    ),
]


@pytest.mark.parametrize(
    ("check", "claim", "kwargs", "expected"),
    [pytest.param(c, cl, kw, e, id=i) for i, c, cl, kw, e in CASES],
)
def test_check(check: str, claim: str, kwargs: dict[str, Any], expected: Severity) -> None:
    report = verify_deterministic(finding(claim), [art(**kwargs)])
    assert sev(report, check) is expected, [
        (r.name, r.severity.value, r.message) for r in report.results if r.name == check
    ]


def test_results_are_typed_and_reference_evidence() -> None:
    report = verify_deterministic(finding("Revenue was 5"), [art({"revenue": [5.0, -2.0]})])
    bad = report.failures[0]
    assert (
        bad.name == CHECK_NUMERIC and bad.evidence_refs == ["art-1"] and "negative" in bad.message
    )
    assert not report.passed and report.severity is F


def test_every_check_reports_info_when_clean() -> None:
    report = verify_deterministic(
        finding("There were 9,406 orders"),
        [art({"n": [9406]}, sql="SELECT COUNT(*) AS n FROM orders")],
    )
    assert report.passed and {r.name for r in report.results} >= {
        CHECK_ROW_COUNT,
        CHECK_NULLS,
        CHECK_FAN_OUT,
        CHECK_NUMERIC,
        CHECK_CLAIM_NUMBER,
        CHECK_UNITS,
        CHECK_TIME_WINDOW,
    }
    assert report.severity is P


def test_missing_evidence_fails() -> None:
    report = verify_deterministic(finding("x is 5", ["art-9"]), [art({"n": [5]})])
    assert sev(report, CHECK_EVIDENCE) is F and not report.passed


def test_partially_missing_evidence_still_checks_the_rest() -> None:
    report = verify_deterministic(finding("x is 5", ["art-1", "art-9"]), [art({"n": [5]})])
    assert sev(report, CHECK_EVIDENCE) is F
    assert sev(report, CHECK_CLAIM_NUMBER) is P


def test_crashing_check_is_a_warning_not_silence() -> None:
    def boom(ctx):
        raise RuntimeError("kaput")

    report = verify_deterministic(finding("x is 5"), [art({"n": [5]})], checks=[("boom", boom)])
    assert report.results[0].severity is W and "kaput" in report.results[0].message


def test_accepts_mapping_of_artifacts() -> None:
    a = art({"n": [5]})
    report = verify_deterministic(finding("x is 5"), {a.artifact_id: a})
    assert report.passed


# ------------------------------------------------------------------ fan-out (join traps)

# The duplicate-join trap shapes from benchmarks/olist t13 and t14.
T13_BAD_SQL = (
    "SELECT SUM(i.price) AS item_revenue FROM order_items i "
    "JOIN order_payments p ON p.order_id = i.order_id WHERE p.payment_type = 'voucher'"
)
T13_GOOD_SQL = (
    "SELECT SUM(price) AS item_revenue FROM order_items WHERE order_id IN "
    "(SELECT order_id FROM order_payments WHERE payment_type = 'voucher')"
)
T14_BAD_SQL = (
    "SELECT COUNT(*) AS orders FROM orders o JOIN order_reviews r ON r.order_id = o.order_id "
    "WHERE o.order_status = 'delivered' AND r.review_score = 1"
)
T14_GOOD_SQL = T14_BAD_SQL.replace("COUNT(*)", "COUNT(DISTINCT o.order_id)")


@pytest.mark.parametrize(
    ("sql", "risky"),
    [
        (T13_BAD_SQL, True),  # SUM over a join
        (T13_GOOD_SQL, False),  # filtered with IN: no join before the aggregate
        (T14_BAD_SQL, True),  # COUNT(*) over a join
        (T14_GOOD_SQL, False),  # COUNT(DISTINCT key)
        ("SELECT AVG(x) FROM (SELECT a.x FROM a JOIN b ON a.k = b.k) t", True),
        ("SELECT MAX(x) FROM a JOIN b ON a.k = b.k", False),
        ("SELECT COUNT(*) FROM a", False),
        ("not sql at all (((", False),
        (None, False),
    ],
)
def test_static_fan_out_detection(sql: str | None, risky: bool) -> None:
    assert bool(static_fan_out_risks(sql)) is risky


def test_t13_shape_warns_statically() -> None:
    report = verify_deterministic(
        finding("Voucher orders' item revenue was 659,473.64"),
        [art({"item_revenue": [659473.64]}, sql=T13_BAD_SQL)],
    )
    assert sev(report, CHECK_FAN_OUT) is W
    assert "COUNT(DISTINCT" in next(r for r in report.warnings if r.name == CHECK_FAN_OUT).message


def test_t13_correct_shape_is_clean() -> None:
    report = verify_deterministic(
        finding("Voucher orders' item revenue was 416,938.30"),
        [art({"item_revenue": [416938.3]}, sql=T13_GOOD_SQL)],
    )
    assert sev(report, CHECK_FAN_OUT) is P


def test_t14_artifact_reporting_rows_and_distinct_fails() -> None:
    """The artifact carries both counts: 9,406 review rows over 9,381 distinct orders."""
    report = verify_deterministic(
        finding("9,406 delivered orders received a 1-star review"),
        [art({"n_rows": [9406], "n_distinct_orders": [9381]}, sql=T14_BAD_SQL)],
    )
    assert sev(report, CHECK_FAN_OUT) is F
    assert "fan-out" in report.failures[0].message


def test_equal_row_and_distinct_counts_pass() -> None:
    report = verify_deterministic(
        finding("9,381 delivered orders received a 1-star review"),
        [art({"n_rows": [9381], "n_distinct_orders": [9381]}, sql=T14_GOOD_SQL)],
    )
    assert sev(report, CHECK_FAN_OUT) is P


def test_row_level_join_result_with_duplicate_keys() -> None:
    df = {"order_id": ["a", "a", "b"], "review_score": [1, 1, 1]}
    sql = "SELECT o.order_id, r.review_score FROM orders o JOIN order_reviews r USING (order_id)"
    counted = verify_deterministic(finding("3 orders received a 1-star review"), [art(df, sql=sql)])
    assert sev(counted, CHECK_FAN_OUT) is F  # claim counts rows, but order_id repeats
    other = verify_deterministic(finding("Reviews were all 1-star"), [art(df, sql=sql)])
    assert sev(other, CHECK_FAN_OUT) is W
    unique = verify_deterministic(
        finding("2 orders received a 1-star review"),
        [art({"order_id": ["a", "b"], "review_score": [1, 1]}, sql=sql)],
    )
    assert sev(unique, CHECK_FAN_OUT) is P


def test_no_sql_means_no_static_fan_out_claim() -> None:
    assert sev(verify_deterministic(finding("x is 5"), [art({"n": [5]})]), CHECK_FAN_OUT) is P
