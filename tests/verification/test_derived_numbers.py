"""A claimed number that is the difference / ratio / percentage change / sum of two cells of one
artifact is `derived`, not missing; and the fan-out warning skips already-aggregated inputs."""

from __future__ import annotations

import polars as pl

from dataworker.verification import Severity, verify_deterministic
from dataworker.verification.checks import (
    CHECK_CLAIM_NUMBER,
    CHECK_FAN_OUT,
    static_fan_out_risks,
)
from dataworker.verification.consistency import CHECK_NEAR_MISS
from dataworker.verification.numbers import derive_from_cells, extract_numbers
from tests.verification.helpers import art, finding

CLAIM = (
    "Late orders (7,661) average a review score of 2.567 vs 4.294 for on-time orders "
    "(88,163): a difference of 1.728 points."
)
TABLE = {"late": [0, 1], "orders": [88_163, 7_661], "avg_score": [4.294, 2.567]}


def checks(claim: str, data: dict, name: str = CHECK_CLAIM_NUMBER):
    rep = verify_deterministic(finding(claim, ["art-1"]), [art(data)])
    return [r for r in rep.results if r.name == name]


def one(claim: str) -> pl.DataFrame:
    return pl.DataFrame({"a": [4.294], "b": [2.567], "n": [200], "m": [50]})


def test_the_real_difference_is_derived_and_recorded_in_the_message() -> None:
    [r] = checks(CLAIM, TABLE)
    assert r.severity is Severity.INFO
    assert "1.728" in r.message and "difference" in r.message and "4.294 - 2.567" in r.message


def test_a_difference_off_by_more_than_rounding_is_still_missing() -> None:
    [r] = checks(CLAIM.replace("1.728", "1.9"), TABLE)
    assert r.severity is Severity.WARN and "1.9" in r.message and "derived?" in r.message


def test_derived_only_numbers_do_not_make_an_all_missing_failure() -> None:
    [r] = checks("The gap is 1.728 points", TABLE)
    assert r.severity is Severity.INFO
    [r2] = checks("The gap is 3.5 points", TABLE)
    assert r2.severity is Severity.FAIL  # nothing derives it


def test_each_operation() -> None:
    df = one("x")
    (n,) = extract_numbers("1.727")
    d = derive_from_cells(n, df)
    assert d is not None and d.op == "difference"
    (s,) = extract_numbers("6.861")
    assert (d := derive_from_cells(s, df)) is not None and d.op == "sum"
    (r,) = extract_numbers("4")  # 200 / 50
    assert (d := derive_from_cells(r, df)) is not None and d.op == "ratio"
    (p,) = extract_numbers("300%")  # (200 - 50) / 50 * 100
    assert (d := derive_from_cells(p, df)) is not None and d.op == "pct_change"
    (sh,) = extract_numbers("80%")  # 200 / (200 + 50) * 100
    assert (d := derive_from_cells(sh, df)) is not None and d.op == "share"
    (no,) = extract_numbers("7.5")
    assert derive_from_cells(no, df) is None


def test_percentage_change_between_two_rows() -> None:
    [r] = checks("Orders grew from 100 to 125, up 25%", {"n": [100, 125]})
    assert r.severity is Severity.INFO and "pct_change" in r.message


def test_a_single_cell_cannot_derive_anything() -> None:
    (n,) = extract_numbers("2")
    assert derive_from_cells(n, pl.DataFrame({"a": [4]})) is None


def test_derived_figure_is_not_flagged_as_a_near_miss() -> None:
    # 1,300 - 1,000 = 300 is derived; 1,210 is far from every cell and from any derivation
    data = {"n": [1_000, 1_300, 5_000]}
    assert [r.severity for r in checks("It rose by 300 orders", data, CHECK_NEAR_MISS)] == [
        Severity.INFO
    ]


# -- fan-out ---------------------------------------------------------------------------------

PER_ORDER_CTE = """
WITH per_order AS (
  SELECT o.order_id, AVG(TRY_CAST(r.review_score AS DOUBLE)) AS score
  FROM orders o JOIN order_reviews r ON o.order_id = r.order_id
  GROUP BY o.order_id
)
SELECT o.late, AVG(p.score) FROM per_order p JOIN orders o ON o.order_id = p.order_id
GROUP BY o.late
"""


def test_avg_over_an_already_aggregated_cte_is_not_a_fan_out() -> None:
    assert static_fan_out_risks(PER_ORDER_CTE) == []


def test_avg_per_join_key_is_not_a_fan_out() -> None:
    sql = (
        "SELECT o.order_id, AVG(r.score) FROM orders o JOIN reviews r "
        "ON o.order_id = r.order_id GROUP BY o.order_id"
    )
    assert static_fan_out_risks(sql) == []


def test_avg_over_a_grouped_subquery_with_unqualified_column() -> None:
    sql = (
        "SELECT o.status, AVG(s) FROM orders o JOIN "
        "(SELECT order_id, AVG(score) AS s FROM reviews GROUP BY order_id) p "
        "ON o.order_id = p.order_id GROUP BY o.status"
    )
    assert static_fan_out_risks(sql) == []


def test_real_fan_out_shapes_still_warn() -> None:
    assert static_fan_out_risks(
        "SELECT AVG(r.score) FROM orders o JOIN reviews r ON o.order_id = r.order_id"
    )
    assert static_fan_out_risks(
        "SELECT SUM(i.price) FROM orders o JOIN items i ON o.order_id = i.order_id"
    )
    # SUM per join key is still a fan-out against a second child table
    assert static_fan_out_risks(
        "SELECT o.order_id, SUM(i.price) FROM orders o JOIN items i ON o.order_id = i.order_id "
        "JOIN reviews r ON o.order_id = r.order_id GROUP BY o.order_id"
    )
    # AVG over an ungrouped CTE joined to a child: the CTE does not make the input per-group
    assert static_fan_out_risks(
        "WITH x AS (SELECT order_id, price FROM items) "
        "SELECT AVG(x.price) FROM x JOIN reviews r ON x.order_id = r.order_id"
    )


def test_the_check_reports_info_for_the_cte_shape() -> None:
    rep = verify_deterministic(
        finding("Late orders score 2.567 vs 4.294", ["art-1"]),
        [art({"late": [0, 1], "avg": [4.294, 2.567]}, sql=PER_ORDER_CTE)],
    )
    [r] = [x for x in rep.results if x.name == CHECK_FAN_OUT]
    assert r.severity is Severity.INFO
