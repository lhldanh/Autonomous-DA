from __future__ import annotations

from datetime import datetime

import pytest

from dataworker.verification import verify_deterministic
from dataworker.verification.timewindow import (
    Window,
    claim_groups,
    claim_periods,
    compare_windows,
    hull,
    sql_split_columns,
    sql_windows,
)
from tests.verification.helpers import art, finding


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


# --- b2_4 real shapes: explicit end days, ranges sharing a year, two periods in one claim


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("purchased Jan 1\u2013Jul 1, 2017", [w("2017-01-01", "2017-07-01")]),
        ("Jul 1, 2017\u2013Jan 1, 2018", [w("2017-07-01", "2018-01-01")]),
        ("Jan 1, 2017 to Jul 1, 2017", [w("2017-01-01", "2017-07-01")]),
        ("Dec 1 - Jan 1, 2018", [w("2017-12-01", "2018-01-01")]),
        ("Jan 1 through Jul 1, 2017", [w("2017-01-01", "2017-07-02")]),
        ("through Jan 2018", [w("2018-01-01", "2018-02-01")]),
        ("Jan\u2013Mar 2017", [w("2017-01-01", "2017-04-01")]),
        ("Jan 2017 to Mar 2017", [w("2017-01-01", "2017-04-01")]),
        ("on Jul 1, 2017", [w("2017-07-01", "2017-07-02")]),
        ("2017-01-01 to 2018-01-01 (exclusive)", [w("2017-01-01", "2018-01-01")]),
        ("in 2017 and 2018", [w("2017-01-01", "2018-01-01"), w("2018-01-01", "2019-01-01")]),
        (
            "Jan 1\u2013Jul 1, 2017 was 162.26; Jul 1, 2017\u2013Jan 1, 2018 was 158.02",
            [w("2017-01-01", "2017-07-01"), w("2017-07-01", "2018-01-01")],
        ),
        ("purchased >= 2017-01-01 and < 2018-09-01", [w("2017-01-01", "2018-09-01")]),
    ],
)
def test_claim_groups(text: str, expected: list[Window]) -> None:
    assert claim_groups(text) == expected


B2_4_CLAIM = (
    "For delivered orders purchased Jan 1\u2013Jul 1, 2017 (n=13,933), mean AOV was 162.26; "
    "for Jul 1, 2017\u2013Jan 1, 2018 (n=29,495), it was 158.02. Welch p=0.0827."
)
B2_4_CASE_SQL = (
    "WITH t AS (SELECT o.order_id, CASE WHEN o.order_purchase_timestamp < "
    "TIMESTAMP '2017-07-01 00:00:00' THEN 'H1' ELSE 'H2' END AS half, SUM(oi.price) AS total "
    "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
    "WHERE o.order_status = 'delivered' "
    "AND o.order_purchase_timestamp >= TIMESTAMP '2017-01-01 00:00:00' "
    "AND o.order_purchase_timestamp < TIMESTAMP '2018-01-01 00:00:00' GROUP BY 1, 2) "
    "SELECT half, AVG(total) FROM t GROUP BY half"
)


def _tw(claim: str, sql: str) -> list[tuple[str, str]]:
    report = verify_deterministic(
        finding(claim), [art({"half": ["H1", "H2"], "avg": [162.26, 158.02]}, sql=sql)]
    )
    return [(r.severity.value, r.message) for r in report.results if r.name == "time_window"]


def test_case_branch_does_not_narrow_the_filter() -> None:
    assert sql_windows(B2_4_CASE_SQL) == {
        "o.order_purchase_timestamp": w("2017-01-01", "2018-01-01")
    }
    assert sql_split_columns(B2_4_CASE_SQL) == {"o.order_purchase_timestamp"}


def test_two_halves_claim_passes_against_year_filter() -> None:
    res = _tw(B2_4_CLAIM, B2_4_CASE_SQL)
    assert res and all(sev != "fail" for sev, _ in res), res


def test_two_halves_claim_still_fails_when_a_period_is_outside() -> None:
    sql = B2_4_CASE_SQL.replace("< TIMESTAMP '2018-01-01 00:00:00'", "< TIMESTAMP '2017-07-01'")
    res = _tw(B2_4_CLAIM, sql)
    assert any(sev == "fail" for sev, _ in res), res


def test_case_only_split_without_filter_does_not_fail() -> None:
    sql = (
        "SELECT CASE WHEN ts < TIMESTAMP '2017-07-01' THEN 'H1' ELSE 'H2' END AS half, "
        "AVG(v) FROM t GROUP BY 1"
    )
    res = _tw(B2_4_CLAIM, sql)
    assert res and all(sev == "info" for sev, _ in res), res


def test_group_by_period_function_does_not_fail() -> None:
    sql = "SELECT date_trunc('month', ts) AS m, AVG(v) FROM t GROUP BY date_trunc('month', ts)"
    res = _tw("In 2017 the average was 5", sql)
    assert res and all(sev == "info" for sev, _ in res), res


def test_one_day_slack_on_inclusive_end() -> None:
    res = _tw(
        "Orders Jan 1 through Jul 1, 2017 were 5",
        "SELECT COUNT(*) FROM orders WHERE d >= '2017-01-01' AND d < '2017-07-01'",
    )
    assert all(sev == "info" for sev, _ in res), res


# --- b2_6: "Jan-Apr, 2018 vs the corresponding 2017 month" with OR-ed year branches


B2_6_CLAIM = (
    "For delivered orders purchased Jan\u2013Apr, 2018 revenue exceeded the corresponding 2017 "
    "month in every case: $1,077,887.46 vs $127,482.37 (Jan)."
)
B2_6_SQL = (
    "SELECT date_format(order_purchase_timestamp, 'yyyy-MM') AS m, SUM(price) FROM orders "
    "WHERE (order_purchase_timestamp >= '2017-01-01' AND order_purchase_timestamp < '2017-05-01') "
    "OR (order_purchase_timestamp >= '2018-01-01' AND order_purchase_timestamp < '2018-05-01') "
    "GROUP BY 1"
)


def test_or_branches_union_instead_of_intersecting() -> None:
    assert sql_windows(B2_6_SQL) == {"order_purchase_timestamp": w("2017-01-01", "2018-05-01")}


def test_month_range_with_comma_year() -> None:
    assert claim_groups("purchased Jan\u2013Apr, 2018") == [w("2018-01-01", "2018-05-01")]


def test_b2_6_claim_passes_against_or_filter() -> None:
    res = _tw(B2_6_CLAIM, B2_6_SQL)
    assert res and all(sev != "fail" for sev, _ in res), res


def test_b2_6_claim_fails_when_2018_branch_missing() -> None:
    sql = B2_6_SQL.replace("2018-05-01", "2018-02-01")
    assert any(sev == "fail" for sev, _ in _tw(B2_6_CLAIM, sql))
