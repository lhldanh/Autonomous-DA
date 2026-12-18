"""L1 rejections that real runs showed to be false (b18_4, b17_3, b14_1): a negative correlation, a
reported minimum of a raw column and a test statistic quoted from a stats tool are not defects."""

from __future__ import annotations

import pytest

from dataworker.verification import Severity, verify_deterministic
from dataworker.verification.checks import CHECK_NUMERIC
from tests.verification.helpers import art, finding


def _fails(report, name: str) -> list[str]:
    return [r.message for r in report.results if r.name == name and r.severity is Severity.FAIL]


@pytest.mark.parametrize(
    "column",
    [
        "corr_gap_avg_freight",
        "corr_gap_freight_price_ratio",
        "pearson_freight",
        "spearman_rho_freight",
        "freight_slope",
        "price_coef",
        "freight_zscore",
        "freight_residual",
    ],
)
def test_a_correlation_or_coefficient_of_a_nonnegative_measure_may_be_negative(
    column: str,
) -> None:
    a = art({column: [-0.1257]})
    report = verify_deterministic(finding("Correlation with freight is -0.126."), [a])
    assert _fails(report, CHECK_NUMERIC) == []


@pytest.mark.parametrize("column", ["min_fare_amount", "lowest_price", "fare_amount_min"])
def test_the_reported_minimum_of_a_raw_column_may_be_negative(column: str) -> None:
    a = art({column: [-1087.3]})
    report = verify_deterministic(finding("The minimum fare is -1087.3."), [a])
    assert _fails(report, CHECK_NUMERIC) == []


def test_a_negative_total_is_still_a_failure() -> None:
    a = art({"total_revenue": [-5.0]})
    report = verify_deterministic(finding("Revenue was -5."), [a])
    assert _fails(report, CHECK_NUMERIC)


def test_a_negative_freight_cell_is_still_a_failure() -> None:
    a = art({"avg_freight": [-3.0, 4.0]})
    report = verify_deterministic(finding("Average freight was 4."), [a])
    assert _fails(report, CHECK_NUMERIC)


MEANS = {
    "payment_type": ["credit_card", "boleto", "debit_card", "voucher"],
    "n": [72122, 19191, 1484, 1498],
    "avg_order_value": [165.82, 144.33, 140.447, 105.14],
}


@pytest.mark.parametrize(
    "claim",
    [
        "Mean order value differs by payment type (F=137.42, p=1.43e-84).",
        "Welch ANOVA found differences (F(3, 3838.8) = 137.42).",
        "The t statistic was t = 137.42 across methods.",
        "chi-square = 137.42 on 3 degrees of freedom.",
    ],
)
def test_a_test_statistic_quoted_from_a_stats_tool_is_not_a_misquoted_cell(claim: str) -> None:
    report = verify_deterministic(finding(claim), [art(MEANS)])
    assert [
        r.message
        for r in report.results
        if r.name == "near_miss_number" and r.severity is Severity.FAIL
    ] == []


def test_a_plain_figure_near_a_cell_is_still_a_near_miss() -> None:
    report = verify_deterministic(
        finding("Debit card orders average 137.42 per order."), [art(MEANS)]
    )
    assert any(r.name == "near_miss_number" and r.severity is Severity.FAIL for r in report.results)
