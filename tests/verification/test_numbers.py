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
