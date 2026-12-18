"""Adversarial cases found in review: parameter masks that swallowed results, scientific
notation, and time windows at the edge of the datetime range."""

from __future__ import annotations

import random
from datetime import datetime

import pytest

from dataworker.verification.numbers import extract_numbers
from dataworker.verification.timewindow import claim_groups, claim_periods, sql_windows


def vals(text: str, *, params: bool = True) -> list[float]:
    return [n.value for n in extract_numbers(text, skip_parameters=params)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("at least 100 million orders", [1e8]),
        ("at least 1.5 million customers", [1.5e6]),
        ("at most 5.2 days late", [5.2]),
        ("at least 2 thousand sellers", [2000.0]),
        ("at least 100 orders.", []),  # a real threshold is still a parameter
        ("sellers with at least 3 orders hold 40%", [40.0]),
        ("at least 1,000 orders, then 12%", [12.0]),
        ("the top 10% of sellers earn 68%", [68.0]),
        ("last 6 months revenue was 5%", [5.0]),
    ],
)
def test_parameter_masks_keep_results(text: str, expected: list[float]) -> None:
    assert vals(text) == expected


def test_scientific_notation_is_one_number() -> None:
    [n] = extract_numbers("p = 5.83e-10")
    assert n.value == pytest.approx(5.83e-10)
    assert n.abs_tol == pytest.approx(5e-13)
    [m] = extract_numbers("a total of 2.5E+3")
    assert m.value == 2500.0
    assert vals("1e\u22125", params=False) == [pytest.approx(1e-5)]


def test_timewindow_never_crashes_or_inverts() -> None:
    rnd = random.Random(7)
    months = ["Jan", "February", "Dec", "sept", "May", "Sep."]

    def piece() -> str:
        m, y = rnd.choice(months), rnd.choice([1899, 1900, 2017, 2018, 2099, 9999])
        d = rnd.choice([0, 1, 29, 30, 31, 32])
        return rnd.choice(
            [
                f"{m} {d}, {y}",
                f"{m} {y}",
                f"{y}-{rnd.randint(0, 14):02d}-{rnd.choice([0, 1, 28, 31, 32]):02d}",
                f"Q{rnd.randint(0, 6)} {y}",
            ]
        )

    for _ in range(3000):
        text = piece() + rnd.choice([" - ", " to ", " through ", "\u2013", " until "]) + piece()
        claim_periods(text)
        for w in claim_groups(text):
            assert w.start <= w.end, text


@pytest.mark.parametrize(
    "sql",
    [
        "select 1 from t where d <= '9999-12-31'",
        "select 1 from t where d between '2017-01-01' and '9999-12-31'",
        "select 1 from t where d > '9999-12-31'",
        "select 1 from t where d = '9999-12-31'",
    ],
)
def test_sql_windows_survive_the_end_of_time(sql: str) -> None:
    sql_windows(sql)  # no OverflowError


def test_open_ended_upper_bound_keeps_the_lower_one() -> None:
    w = sql_windows("select 1 from t where d between '2017-01-01' and '9999-12-31'")["d"]
    assert (w.start, w.end) == (datetime(2017, 1, 1), datetime.max)
