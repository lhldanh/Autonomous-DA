"""The L1 checks added by the fault-injection suite: positive, negative and benign cases."""

from __future__ import annotations

import polars as pl

from dataworker.verification import DEFAULT_CHECKS, Severity, verify_deterministic
from dataworker.verification.consistency import (
    ALL_CHECKS,
    CHECK_DIRECTION,
    CHECK_DISTINCT,
    CHECK_DUPLICATES,
    CHECK_LIMIT,
    CHECK_NEAR_MISS,
    CHECK_RATIO,
    NEW_CHECKS,
)
from tests.verification.helpers import art, finding, sev

F, W, P = Severity.FAIL, Severity.WARN, Severity.INFO


def run(claim: str, data: dict, sql: str | None = None, **kw):
    return verify_deterministic(finding(claim), [art(data, sql=sql, **kw)])


def test_check_lists_are_additive() -> None:
    assert ALL_CHECKS[: len(DEFAULT_CHECKS)] == DEFAULT_CHECKS
    assert len(NEW_CHECKS) == 6
    assert len({n for n, _ in ALL_CHECKS}) == len(ALL_CHECKS)


# ---------------------------------------------------------------------------- limit_truncation


def test_limit_hit_and_counted_fails() -> None:
    rep = run("20 orders were placed in Q1.", {"id": list(range(20))}, "SELECT id FROM o LIMIT 20")
    assert sev(rep, CHECK_LIMIT) is F


def test_limit_hit_without_count_claim_warns() -> None:
    rep = run("Some orders look late.", {"id": list(range(20))}, "SELECT id FROM o LIMIT 20")
    assert sev(rep, CHECK_LIMIT) is W


def test_top_n_with_limit_is_clean() -> None:
    rep = run(
        "The top 5 customers by revenue are listed.",
        {"c": list("abcde"), "r": [5, 4, 3, 2, 1]},
        "SELECT c, r FROM t ORDER BY r DESC LIMIT 5",
    )
    assert sev(rep, CHECK_LIMIT) is P


def test_limit_not_reached_or_absent_is_clean() -> None:
    assert sev(run("3 orders.", {"id": [1, 2, 3]}, "SELECT id FROM o LIMIT 20"), CHECK_LIMIT) is P
    assert sev(run("3 orders.", {"id": [1, 2, 3]}, "SELECT id FROM o"), CHECK_LIMIT) is P


def test_limit_one_is_not_flagged() -> None:
    rep = run("East led.", {"r": ["east"]}, "SELECT r FROM t ORDER BY v DESC LIMIT 1")
    assert sev(rep, CHECK_LIMIT) is P


# ---------------------------------------------------------------------------- ratio_bounds


def test_claimed_share_above_100_fails() -> None:
    rep = run("300% of Q1 orders were delivered.", {"delivered_rate": [3.0]})
    assert sev(rep, CHECK_RATIO) is F


def test_growth_above_100_is_fine() -> None:
    rep = run("Revenue grew 150% year over year.", {"revenue_growth": [150.0]})
    assert sev(rep, CHECK_RATIO) is P


def test_share_column_above_100_fails() -> None:
    rep = run("Delivered orders dominate.", {"delivered_share": [250.0, 10.0]})
    assert sev(rep, CHECK_RATIO) is F


def test_fraction_and_percent_shares_pass() -> None:
    assert sev(run("The rate was 12.3%.", {"cancel_rate": [0.123]}), CHECK_RATIO) is P
    assert sev(run("The rate was 12.3%.", {"cancel_rate": [12.3]}), CHECK_RATIO) is P
    assert sev(run("A 100% share.", {"share": [100.0]}), CHECK_RATIO) is P


def test_unbounded_ratio_column_is_exempt() -> None:
    rep = run("Orders per customer is 4.", {"orders_per_customer": [400.0]})
    assert sev(rep, CHECK_RATIO) is P


def test_count_column_that_mentions_a_rate_is_not_a_share() -> None:
    # b1_5: 'min_rate_orders' (the order count needed to rate a seller) reached 200 and failed
    rep = run("Rates were rated over 429 sellers.", {"min_rate_orders": [200, 200], "n": [1, 2]})
    assert sev(rep, CHECK_RATIO) is P
    assert sev(run("x", {"late_rate": [250.0]}), CHECK_RATIO) is F


# ------------------------------------------------------------------------------ near miss


def test_nudged_figure_fails() -> None:
    rep = run("27 orders generated 2,450.24 in revenue.", {"n": [27], "total_revenue": [2356.0]})
    assert sev(rep, CHECK_NEAR_MISS) is F


def test_exact_and_derived_figures_pass() -> None:
    data = {"n": [27], "total_revenue": [2356.0]}
    assert sev(run("27 orders generated 2,356.00 in revenue.", data), CHECK_NEAR_MISS) is P
    # derived per-order figure is small and far from any cell
    assert sev(run("27 orders, 2,356 revenue, 87.26 per order.", data), CHECK_NEAR_MISS) is P


def test_far_off_figure_is_left_to_claim_number() -> None:
    rep = run("27 orders generated 9,999 in revenue.", {"n": [27], "total_revenue": [2356.0]})
    assert sev(rep, CHECK_NEAR_MISS) is P


def test_cell_already_matched_by_another_number_is_not_reused() -> None:
    # 2,450 is "derived" next to 2,356, which another claimed number already accounts for
    rep = run("Revenue 2,356 grew to 2,450.", {"a": [2356.0]})
    assert sev(rep, CHECK_NEAR_MISS) is P


def test_claimed_entity_count_equal_to_row_count_is_not_a_near_miss() -> None:
    # b1_5: "429 sellers" is the row count after a HAVING filter, 423 an unrelated cell
    data = {"seller_id": [f"s{i}" for i in range(429)], "orders_count": [423] + [1] * 428}
    rep = run("Among 429 sellers, cancellation rates ranged widely.", data)
    assert sev(rep, CHECK_NEAR_MISS) is P
    # distinct count of a key column, with more rows than keys
    data2 = {"k": ["a", "a", "b"] * 150, "orders_count": [423] * 450}
    assert sev(run("There were 2 or 450 keys, 2,000 sellers.", data2), CHECK_NEAR_MISS) is P


def test_small_numbers_never_trigger_near_miss() -> None:
    assert sev(run("About 9 customers (8 active).", {"c": [9]}), CHECK_NEAR_MISS) is P


# ------------------------------------------------------------------------------- direction


def test_flipped_direction_fails_both_ways() -> None:
    data = {"revenue_growth": [-46.9]}
    assert sev(run("Revenue rose 46.9% quarter over quarter.", data), CHECK_DIRECTION) is F
    data = {"revenue_growth": [12.5]}
    assert sev(run("Revenue fell 12.5% quarter over quarter.", data), CHECK_DIRECTION) is F


def test_correct_direction_passes() -> None:
    assert sev(run("Revenue fell 46.9%.", {"revenue_growth": [-46.9]}), CHECK_DIRECTION) is P
    assert sev(run("Revenue rose 12.5%.", {"revenue_growth": [12.5]}), CHECK_DIRECTION) is P
    assert sev(run("Revenue is up 12.5%.", {"pct_change": [12.5]}), CHECK_DIRECTION) is P


def test_direction_without_signed_column_is_silent() -> None:
    assert sev(run("Orders rose 12%.", {"orders": [12]}), CHECK_DIRECTION) is P


def test_fraction_scale_growth_column() -> None:
    assert sev(run("Revenue fell 12%.", {"growth": [0.12]}), CHECK_DIRECTION) is F


# --------------------------------------------------------------------------------- distinct

JOIN = "FROM orders o JOIN items i ON i.order_id = o.order_id"


def test_unique_claim_without_distinct_fails() -> None:
    rep = run("63 unique customers ordered.", {"n": [63]}, f"SELECT COUNT(o.customer_id) {JOIN}")
    assert sev(rep, CHECK_DISTINCT) is F


def test_unique_claim_with_distinct_or_group_by_passes() -> None:
    sql = f"SELECT COUNT(DISTINCT o.customer_id) {JOIN}"
    assert sev(run("9 unique customers ordered.", {"n": [9]}, sql), CHECK_DISTINCT) is P
    sql = "SELECT COUNT(*) FROM (SELECT DISTINCT customer_id FROM orders)"
    assert sev(run("9 distinct customers.", {"n": [9]}, sql), CHECK_DISTINCT) is P
    sql = "SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id"
    assert sev(run("9 different customers.", {"n": [9]}, sql), CHECK_DISTINCT) is P


def test_plain_count_claim_is_not_a_unique_claim() -> None:
    rep = run("32 orders were placed.", {"n": [32]}, "SELECT COUNT(*) FROM orders")
    assert sev(rep, CHECK_DISTINCT) is P


# ------------------------------------------------------------------------------ duplicates


def test_duplicated_listing_counted_fails_without_join() -> None:
    ids = [1, 2, 3] * 2
    rep = run("6 orders were placed.", {"order_id": ids, "status": ["a"] * 6}, "SELECT * FROM o")
    assert sev(rep, CHECK_DUPLICATES) is F


def test_duplicates_not_counted_warn_only() -> None:
    rep = run(
        "Orders are mostly delivered.",
        {"order_id": [1, 1, 2], "status": ["a", "a", "b"]},
        "SELECT * FROM o",
    )
    assert sev(rep, CHECK_DUPLICATES) is W


def test_unique_rows_and_natural_repeats_pass() -> None:
    assert sev(run("3 orders.", {"order_id": [1, 2, 3]}), CHECK_DUPLICATES) is P
    # repeats without an id column (a plain category listing) are not entity duplication
    assert sev(run("4 rows.", {"status": ["a", "a", "b", "b"]}), CHECK_DUPLICATES) is P


def test_joined_repeats_are_left_to_fan_out() -> None:
    df = pl.DataFrame({"order_id": [1, 1, 2], "amount": [5.0, 6.0, 7.0]})
    rep = verify_deterministic(
        finding("3 orders."), [art(df, sql=f"SELECT o.order_id, i.amount {JOIN}")]
    )
    assert sev(rep, CHECK_DUPLICATES) is P
