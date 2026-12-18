from __future__ import annotations

import polars as pl
import pytest

from dataworker.verification.numbers import (
    MatchKind,
    extract_numbers,
    match_in_frame,
    numbers_match,
)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("There were 9,406 orders", [9406.0]),
        ("Revenue was R$ 1,234.56 in total", [1234.56]),
        ("up 12.3% year over year", [12.3]),
        ("about 1.2 million customers", [1.2e6]),
        ("3.5M and 40k", [3.5e6, 40e3]),
        ("grew 5 percent", [5.0]),
        ("down -4.5%", [-4.5]),
        ("In 2017 sales rose", []),  # bare year is not a quantity
        ("On 2017-03-01 and 2017-03", []),  # dates are masked
        ("see [f-12ab34] and art-0f9e8d", []),  # ids are masked
        ("Q2 was 1st by volume", []),  # Q2 and 1st are not numbers
        ("2,017 units", [2017.0]),  # a comma makes it a quantity, not a year
        ("2017.5 units", [2017.5]),
    ],
)
def test_extract_numbers(text: str, values: list[float]) -> None:
    assert [n.value for n in extract_numbers(text)] == pytest.approx(values)


def test_percent_and_precision_flags() -> None:
    (n,) = extract_numbers("share was 12.30%")
    assert n.is_percent and n.decimals == 2 and n.abs_tol == pytest.approx(0.005)
    (m,) = extract_numbers("1.2 million")
    assert m.abs_tol == pytest.approx(50_000)


@pytest.mark.parametrize(
    ("claim_num", "cells", "expected"),
    [
        ("9,406", [9406], [("v", MatchKind.DIRECT)]),
        ("9,406", [9405], []),  # integers must match exactly (to rounding)
        ("12.3%", [12.3], [("v", MatchKind.DIRECT)]),
        ("12.3%", [0.123], [("v", MatchKind.FRACTION)]),
        ("1.2 million", [1_234_567], [("v", MatchKind.DIRECT)]),  # rounded figure
        ("1.2 million", [1_400_000], []),
        ("12%", [-12.0], [("v", MatchKind.DIRECT)]),  # sign-insensitive ("fell 12%")
        ("45", [44.0, None], []),
    ],
)
def test_match_in_frame(claim_num: str, cells: list[float | None], expected: list) -> None:
    (n,) = extract_numbers(claim_num)
    df = pl.DataFrame({"v": cells}, schema={"v": pl.Float64})
    assert match_in_frame(n, df) == expected


def test_match_in_frame_ignores_non_numeric_and_nan() -> None:
    (n,) = extract_numbers("5")
    df = pl.DataFrame({"s": ["5"], "x": [float("nan")]})
    assert match_in_frame(n, df) == []


def test_numbers_match_is_percent_aware() -> None:
    (a,) = extract_numbers("12.3%")
    (b,) = extract_numbers("12.3 percent")
    (c,) = extract_numbers("12.3")
    assert numbers_match(a, b) and not numbers_match(a, c)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("The interaction is -0.129 (95% CI -0.401 to 0.144)", [-0.129, -0.401, 0.144]),
        ("interval 95% confidence interval [-40.17, 12.5]", [-40.17, 12.5]),
        ("with a 99 % confidence level the gap is 3.2", [3.2]),
        ("confidence level of 95%, gap 3.2", [3.2]),
        ("significant at the 5% level, effect 0.8", [0.8]),
        ("alpha = 0.05 and effect 0.8", [0.8]),
        ("p < 0.05, effect 0.8", [0.8]),
        ("top 10 categories hold 62% of revenue", [62.0]),
        ("over the last 6 months revenue was 1,200", [1200.0]),
        ("groups with at least 100 orders: 7 groups", [7.0]),
        ("n >= 30 per cell, mean 4.2", [4.2]),
        # real results are kept
        ("late share 5%", [5.0]),
        ("p = 0.003 and effect 0.8", [0.003, 0.8]),
        ("at least 5% of orders were late", [5.0]),
        ("95 orders were late", [95.0]),
    ],
)
def test_extract_numbers_skips_analysis_parameters(text: str, values: list[float]) -> None:
    got = [n.value for n in extract_numbers(text, skip_parameters=True)]
    assert got == values


def test_parameters_are_kept_by_default() -> None:
    assert [n.value for n in extract_numbers("95% CI -0.4 to 0.1")] == [95.0, -0.4, 0.1]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("p=9.50\u00d710^-83", 9.5e-83),  # the run b19_2 claim: three numbers when not parsed
        ("p = 9.50 \u00d7 10^-83", 9.5e-83),
        ("p=1.426x10^-84", 1.426e-84),
        ("p=2.1*10^-5", 2.1e-5),
        ("p=3.2\u00d710\u207b\u2078", 3.2e-8),  # superscript exponent
        ("p=9.50\u00d710^\u221283", 9.5e-83),  # unicode minus
        ("grew 2.5\u00d710^6 units", 2.5e6),
    ],
)
def test_times_ten_to_the_power_is_one_number(text: str, value: float) -> None:
    [n] = extract_numbers(text)
    assert n.value == pytest.approx(value, rel=1e-9)


def test_times_without_a_power_of_ten_is_not_scientific_notation() -> None:
    assert [n.value for n in extract_numbers("3 x 10 orders")] == [3.0, 10.0]
