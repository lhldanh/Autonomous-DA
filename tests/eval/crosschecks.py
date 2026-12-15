"""Independent cross-checks for the gold tasks: polars over the raw Olist CSVs.

Each function recomputes a task's answer without SQL and without the database, so a wrong
reference query cannot hide behind itself. Keys are task ids; every task needs an entry
(``tests/eval/test_gold_integration.py`` asserts that). Functions return the result as
``(columns, rows)`` and are compared with the task's own comparison rules.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from dataworker.eval.tasks import REPO_ROOT

Result = tuple[list[str], list[list[Any]]]
TS = "%Y-%m-%d %H:%M:%S"


def data_dir() -> Path | None:
    for cand in (os.environ.get("DW_OLIST_DATA_DIR"), str(REPO_ROOT / "data" / "olist")):
        if cand and (Path(cand) / "olist_orders_dataset.csv").exists():
            return Path(cand)
    return None


class Csv:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _read(self, name: str) -> pl.DataFrame:
        return pl.read_csv(self.root / name, infer_schema_length=0)  # all strings, cast per use

    @property
    def orders(self) -> pl.DataFrame:
        ts = [
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
        df = self._read("olist_orders_dataset.csv")
        return df.with_columns([pl.col(c).str.to_datetime(TS) for c in ts])

    @property
    def customers(self) -> pl.DataFrame:
        return self._read("olist_customers_dataset.csv")

    @property
    def items(self) -> pl.DataFrame:
        return self._read("olist_order_items_dataset.csv").with_columns(
            pl.col("price").cast(pl.Float64), pl.col("freight_value").cast(pl.Float64)
        )

    @property
    def payments(self) -> pl.DataFrame:
        return self._read("olist_order_payments_dataset.csv").with_columns(
            pl.col("payment_installments").cast(pl.Int64), pl.col("payment_value").cast(pl.Float64)
        )

    @property
    def reviews(self) -> pl.DataFrame:
        return self._read("olist_order_reviews_dataset.csv").with_columns(
            pl.col("review_score").cast(pl.Int64)
        )

    @property
    def products(self) -> pl.DataFrame:
        return self._read("olist_products_dataset.csv")

    @property
    def translation(self) -> pl.DataFrame:
        return self._read("product_category_name_translation.csv")


def _rows(df: pl.DataFrame) -> Result:
    return df.columns, [list(r) for r in df.iter_rows()]


def t01(c: Csv) -> Result:
    return ["n"], [[int((c.orders["order_status"] == "delivered").sum())]]


def t02(c: Csv) -> Result:
    scores = c.reviews["review_score"].to_list()
    return ["avg"], [[sum(scores) / len(scores)]]


def t03(c: Csv) -> Result:
    per_state: dict[str, set[str]] = {}
    for state, uid in c.customers.select("customer_state", "customer_unique_id").iter_rows():
        per_state.setdefault(state, set()).add(uid)
    ranked = sorted(per_state.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
    return ["state", "n"], [[s, len(u)] for s, u in ranked]


def t04(c: Csv) -> Result:
    o = c.orders.filter(pl.col("order_purchase_timestamp").dt.year() == 2017)
    counts = o.group_by(pl.col("order_purchase_timestamp").dt.month().alias("month")).len()
    return _rows(counts.sort("month"))


def t05(c: Csv) -> Result:
    o = c.orders.filter(
        (pl.col("order_status") == "delivered")
        & (pl.col("order_purchase_timestamp").dt.year() == 2017)
    ).with_columns(pl.col("order_purchase_timestamp").dt.quarter().alias("quarter"))
    # semi-join the quarter onto items instead of a SQL-style join + group
    j = c.items.join(o.select("order_id", "quarter"), on="order_id", how="inner")
    return _rows(j.group_by("quarter").agg(pl.col("price").sum()).sort("quarter"))


def t06(c: Csv) -> Result:
    d = c.orders.filter(
        (pl.col("order_status") == "delivered")
        & pl.col("order_delivered_customer_date").is_not_null()
    )
    late = d.filter(
        pl.col("order_delivered_customer_date") > pl.col("order_estimated_delivery_date")
    ).height
    return ["rate"], [[late / d.height]]


def t07(c: Csv) -> Result:
    trans = dict(c.translation.iter_rows())
    cat_of = dict(c.products.select("product_id", "product_category_name").iter_rows())
    counts: dict[str, int] = {}
    for pid in c.items["product_id"]:
        cat = cat_of.get(pid)
        if cat and cat in trans:
            counts[trans[cat]] = counts.get(trans[cat], 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return ["category", "n"], [[k, v] for k, v in top]


def t08(c: Csv) -> Result:
    cc = c.payments.filter(pl.col("payment_type") == "credit_card")
    return ["avg"], [[cc["payment_installments"].mean()]]


def t09(c: Csv) -> Result:
    seen: dict[str, set[str]] = {}
    for oid, ptype in c.payments.select("order_id", "payment_type").iter_rows():
        seen.setdefault(ptype, set()).add(oid)
    return ["payment_type", "n"], [[k, len(v)] for k, v in sorted(seen.items())]


def t10(c: Csv) -> Result:
    late_ids = c.orders.filter(
        (pl.col("order_status") == "delivered")
        & (pl.col("order_delivered_customer_date") > pl.col("order_estimated_delivery_date"))
    )["order_id"]
    scores = c.reviews.filter(pl.col("order_id").is_in(late_ids.implode()))["review_score"]
    return ["avg"], [[scores.mean()]]


def t11(c: Csv) -> Result:
    cust_of = dict(c.orders.select("order_id", "customer_id").iter_rows())
    state_of = dict(c.customers.select("customer_id", "customer_state").iter_rows())
    sums: dict[str, list[float]] = {}
    for oid, fr in c.items.select("order_id", "freight_value").iter_rows():
        agg = sums.setdefault(state_of[cust_of[oid]], [0.0, 0])
        agg[0] += fr
        agg[1] += 1
    best = max(sums.items(), key=lambda kv: kv[1][0] / kv[1][1])
    return ["state", "avg"], [[best[0], best[1][0] / best[1][1]]]


def _delivered_2017_ids(c: Csv) -> pl.Series:
    return c.orders.filter(
        (pl.col("order_status") == "delivered")
        & (pl.col("order_purchase_timestamp").dt.year() == 2017)
    )["order_id"]


def t12(c: Csv) -> Result:
    ids = _delivered_2017_ids(c)
    it = c.items.filter(pl.col("order_id").is_in(ids.implode()))
    return ["revenue"], [[float(it["price"].sum()) + float(it["freight_value"].sum())]]


def t12_item_price_only(c: Csv) -> Result:
    it = c.items.filter(pl.col("order_id").is_in(_delivered_2017_ids(c).implode()))
    return ["revenue"], [[float(it["price"].sum())]]


def t12_payment_value(c: Csv) -> Result:
    pay = c.payments.filter(pl.col("order_id").is_in(_delivered_2017_ids(c).implode()))
    return ["revenue"], [[float(pay["payment_value"].sum())]]


def t13(c: Csv) -> Result:
    voucher_orders = set(c.payments.filter(pl.col("payment_type") == "voucher")["order_id"])
    total = sum(
        p for oid, p in c.items.select("order_id", "price").iter_rows() if oid in voucher_orders
    )
    return ["total"], [[total]]


def t14(c: Csv) -> Result:
    delivered = set(c.orders.filter(pl.col("order_status") == "delivered")["order_id"])
    one_star = set(c.reviews.filter(pl.col("review_score") == 1)["order_id"])
    return ["n"], [[len(delivered & one_star)]]


def t15(c: Csv) -> Result:
    totals: dict[str, float] = {}
    for sid, price in c.items.select("seller_id", "price").iter_rows():
        totals[sid] = totals.get(sid, 0.0) + price
    top = sorted(totals.items(), key=lambda kv: -kv[1])[:3]
    return ["seller_id", "total"], [[k, v] for k, v in top]


CROSSCHECKS: dict[str, Callable[[Csv], Result]] = {
    "t01_delivered_order_count": t01,
    "t02_average_review_score": t02,
    "t03_top_states_by_customers": t03,
    "t04_monthly_orders_2017": t04,
    "t05_quarterly_item_revenue_2017": t05,
    "t06_late_delivery_rate": t06,
    "t07_top_categories_by_items": t07,
    "t08_avg_credit_card_installments": t08,
    "t09_orders_by_payment_type": t09,
    "t10_review_score_late_deliveries": t10,
    "t11_state_highest_avg_freight": t11,
    "t12_total_revenue_2017": t12,
    "t13_voucher_orders_item_revenue": t13,
    "t14_delivered_orders_with_one_star_review": t14,
    "t15_top_sellers_by_sales": t15,
}
# Cross-checks for the alternative interpretations of ambiguous tasks, keyed (task id, label)
ALT_CROSSCHECKS: dict[tuple[str, str], Callable[[Csv], Result]] = {
    ("t12_total_revenue_2017", "item_price_only"): t12_item_price_only,
    ("t12_total_revenue_2017", "payment_value"): t12_payment_value,
}
