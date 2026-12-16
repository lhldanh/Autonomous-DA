from __future__ import annotations

from datetime import datetime

import pytest

from dataworker.verification.timewindow import (
    Window,
    claim_periods,
    compare_windows,
    hull,
    sql_windows,
)


def w(a: str, b: str) -> Window:
    return Window(datetime.fromisoformat(a), datetime.fromisoformat(b))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 2017", [w("2017-01-01", "2018-01-01")]),
        ("in Q4 2017", [w("2017-10-01", "2018-01-01")]),
        ("in the second quarter of 2018", [w("2018-04-01", "2018-07-01")]),
        ("2016 Q1", [w("2016-01-01", "2016-04-01")]),
        ("in December 2017", [w("2017-12-01", "2018-01-01")]),
        ("Sep. 2016", [w("2016-09-01", "2016-10-01")]),
        ("on 2017-03-05", [w("2017-03-05", "2017-03-06")]),
        ("during 2017-03", [w("2017-03-01", "2017-04-01")]),
        ("between 2017 and 2018", [w("2017-01-01", "2018-01-01"), w("2018-01-01", "2019-01-01")]),
        (
            "from 2017-01-01 to 2018-01-01 (exclusive)",
            [w("2017-01-01", "2017-01-02"), w("2018-01-01", "2018-01-01")],
        ),
        (
            "purchased >= 2017-01-01 and < 2018-09-01",  # t24
            [w("2017-01-01", "2017-01-02"), w("2018-09-01", "2018-09-01")],
        ),
        ("until 2018-09-01", [w("2018-09-01", "2018-09-01")]),
        ("<= 2018-09-01", [w("2018-09-01", "2018-09-02")]),
        ("before 2018-01-01 exclusive", [w("2018-01-01", "2018-01-01")]),
        ("on 2017-03-05 (the whole day)", [w("2017-03-05", "2017-03-06")]),
        ("revenue of 2,017 units", []),
        ("no period here, 12.5%", []),
    ],
)
def test_claim_periods(text: str, expected: list[Window]) -> None:
    assert sorted(claim_periods(text), key=lambda x: x.start) == expected


def test_hull() -> None:
    assert hull([]) is None
    assert hull(claim_periods("2016 and 2018")) == w("2016-01-01", "2019-01-01")


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT 1 FROM t WHERE d >= '2017-01-01' AND d < '2018-01-01'",
            {"d": w("2017-01-01", "2018-01-01")},
        ),
        (
            "SELECT 1 FROM t WHERE '2017-01-01' <= d",
            {"d": Window(datetime(2017, 1, 1), datetime.max)},
        ),
        (
            "SELECT 1 FROM t WHERE d > '2017-12-31'",
            {"d": Window(datetime(2018, 1, 1), datetime.max)},
        ),
        ("SELECT 1 FROM t WHERE d = '2017-05-05'", {"d": w("2017-05-05", "2017-05-06")}),
        (
            "SELECT 1 FROM t WHERE d BETWEEN '2017-01-01' AND '2017-01-31'",
            {"d": w("2017-01-01", "2017-02-01")},
        ),
        ("SELECT 1 FROM t WHERE YEAR(d) = 2017", {"year(d)": w("2017-01-01", "2018-01-01")}),
        ("SELECT 1 FROM t WHERE x = 5", {}),
        ("SELECT 1 FROM t", {}),
        ("garbage (((", {}),
    ],
)
def test_sql_windows(sql: str, expected: dict[str, Window]) -> None:
    got = sql_windows(sql)
    if "year(d)" in expected:  # year() keys by the column inside
        assert list(got.values()) == list(expected.values())
    else:
        assert got == expected


def test_compare_prefers_best_overlapping_column() -> None:
    claim = w("2017-01-01", "2018-01-01")
    wins = {"delivered": w("2018-01-01", "2019-01-01"), "purchased": claim}
    sev, msg = compare_windows(claim, wins)
    assert sev.value == "info" and "purchased" in msg


def test_sql_windows_of_two_selects_are_combined_not_intersected() -> None:
    sql = (
        "WITH a AS (SELECT 1 FROM o WHERE o.ts >= DATE'2017-01-01' AND o.ts < DATE'2018-01-01'), "
        "b AS (SELECT 1 FROM o WHERE o.ts >= DATE'2018-01-01' AND o.ts < DATE'2019-01-01') "
        "SELECT COUNT(*) FROM a JOIN b ON 1 = 1"
    )
    got = sql_windows(sql)
    assert got["o.ts"].start.year == 2017 and got["o.ts"].end.year == 2019
