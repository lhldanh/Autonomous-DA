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
            "order_approved_at",
            "order_delivered_carrier_date",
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
    def sellers(self) -> pl.DataFrame:
        return self._read("olist_sellers_dataset.csv")

    @property
    def geolocation(self) -> pl.DataFrame:
        return self._read("olist_geolocation_dataset.csv")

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


# --- gold suite v1 (t16..t43) -----------------------------------------------------------------


def _ym(col: str = "order_purchase_timestamp") -> pl.Expr:
    return pl.col(col).dt.year() * 100 + pl.col(col).dt.month()


def _delivered(c: Csv) -> pl.DataFrame:
    return c.orders.filter(pl.col("order_status") == "delivered")


def _delivery_ok(c: Csv) -> pl.DataFrame:
    return _delivered(c).filter(pl.col("order_delivered_customer_date").is_not_null())


def _secs(df: pl.DataFrame, later: str, earlier: str) -> list[float]:
    """Seconds between two timestamp columns, for rows where both are present."""
    both = df.filter(pl.col(later).is_not_null() & pl.col(earlier).is_not_null())
    return [(a - b).total_seconds() for a, b in both.select(later, earlier).iter_rows()]


def _full_days(df: pl.DataFrame) -> pl.DataFrame:
    """Full 24h periods between purchase and delivery (truncated toward zero)."""
    secs = _secs(df, "order_delivered_customer_date", "order_purchase_timestamp")
    return pl.DataFrame({"days": [int(s // 86400) if s >= 0 else -int(-s // 86400) for s in secs]})


def _person_orders(c: Csv) -> pl.DataFrame:
    """Delivered orders with the person id (customer_unique_id) attached."""
    return _delivered(c).join(
        c.customers.select("customer_id", "customer_unique_id"), on="customer_id", how="inner"
    )


def t16(c: Csv) -> Result:
    trans = dict(c.translation.iter_rows())
    sp_orders = (
        _delivered(c)
        .join(c.customers.filter(pl.col("customer_state") == "SP"), on="customer_id")
        .select("order_id")
    )
    j = (
        c.items.join(sp_orders, on="order_id")
        .join(c.sellers.filter(pl.col("seller_state") != "SP").select("seller_id"), on="seller_id")
        .join(c.products.select("product_id", "product_category_name"), on="product_id")
    )
    rev: dict[str, float] = {}
    ords: dict[str, set[str]] = {}
    for oid, price, cat in j.select("order_id", "price", "product_category_name").iter_rows():
        if cat in trans:
            rev[trans[cat]] = rev.get(trans[cat], 0.0) + price
            ords.setdefault(trans[cat], set()).add(oid)
    top = sorted(rev.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return ["category", "revenue", "orders"], [[k, v, len(ords[k])] for k, v in top]


def t17(c: Csv) -> Result:
    trans = set(c.translation["product_category_name"])
    cat_of = dict(c.products.select("product_id", "product_category_name").iter_rows())
    no_cat = untranslated = 0
    for pid in c.items["product_id"]:
        cat = cat_of[pid]
        if cat is None:
            no_cat += 1
        elif cat not in trans:
            untranslated += 1
    return ["no_category", "untranslated"], [[no_cat, untranslated]]


def t18(c: Csv) -> Result:
    pt_names = [pt for pt, en in c.translation.iter_rows() if en == "perfumery"]
    p = c.products.filter(pl.col("product_category_name").is_in(pt_names))
    name = p["product_name_lenght"].cast(pl.Float64).mean()
    desc = p["product_description_lenght"].cast(pl.Float64).mean()
    return ["name", "description"], [[name, desc]]


def t19(c: Csv) -> Result:
    no_items = c.orders.filter(~pl.col("order_id").is_in(c.items["order_id"].implode()))
    counts = no_items.group_by("order_status").len().rename({"len": "n"})
    return _rows(counts.sort(["n", "order_status"], descending=[True, False]))


def t20(c: Csv) -> Result:
    per_person = (
        c.orders.join(c.customers.select("customer_id", "customer_unique_id"), on="customer_id")
        .group_by("customer_unique_id")
        .len()
    )
    return ["n"], [[per_person.filter(pl.col("len") > 1).height]]


def _monthly_item_revenue(c: Csv, year: int) -> dict[int, float]:
    o = _delivered(c).filter(pl.col("order_purchase_timestamp").dt.year() == year)
    j = c.items.join(o.select("order_id", _ym().alias("ym")), on="order_id")
    return {int(k): float(v) for k, v in j.group_by("ym").agg(pl.col("price").sum()).iter_rows()}


def t21(c: Csv) -> Result:
    rev = _monthly_item_revenue(c, 2017)
    rows: list[list[Any]] = []
    prev: float | None = None
    for ym in sorted(rev):
        growth = None if prev is None else 100.0 * (rev[ym] - prev) / prev
        rows.append([ym, rev[ym], growth])
        prev = rev[ym]
    return ["ym", "revenue", "growth"], rows


def _monthly_delivered_orders(c: Csv, start: int, end: int) -> list[tuple[int, int]]:
    counts = _delivered(c).group_by(_ym().alias("ym")).len().sort("ym")
    return [(int(ym), n) for ym, n in counts.iter_rows() if start <= ym <= end]


def t22(c: Csv) -> Result:
    rows: list[list[Any]] = []
    total = 0
    for ym, n in _monthly_delivered_orders(c, 201701, 999999):
        total += n
        rows.append([ym, n, total])
    return ["ym", "orders", "cumulative"], rows


def t23(c: Csv) -> Result:
    seller_state = dict(c.sellers.select("seller_id", "seller_state").iter_rows())
    j = c.items.join(_delivered(c).select("order_id"), on="order_id")
    totals: dict[str, float] = {}
    for sid, price in j.select("seller_id", "price").iter_rows():
        totals[sid] = totals.get(sid, 0.0) + price
    best: dict[str, tuple[str, float]] = {}
    for sid, rev in totals.items():
        st = seller_state[sid]
        if st not in best or (-rev, sid) < (-best[st][1], best[st][0]):
            best[st] = (sid, rev)
    return ["state", "seller_id", "revenue"], [[st, *best[st]] for st in sorted(best)]


def t24(c: Csv) -> Result:
    series = _monthly_delivered_orders(c, 201701, 201808)
    rows: list[list[Any]] = []
    for i, (ym, n) in enumerate(series):
        window = [v for _, v in series[max(0, i - 2) : i + 1]]
        rows.append([ym, n, sum(window) / len(window)])
    return ["ym", "orders", "ma3"], rows


def t25(c: Csv) -> Result:
    po = _person_orders(c).with_columns(
        _ym().alias("ym"),
        (
            pl.col("order_purchase_timestamp").dt.year() * 12
            + pl.col("order_purchase_timestamp").dt.month()
        ).alias("mi"),
    )
    months: dict[str, set[int]] = {}
    ym_of: dict[int, int] = {}
    for uid, ym, mi in po.select("customer_unique_id", "ym", "mi").iter_rows():
        months.setdefault(uid, set()).add(mi)
        ym_of[mi] = ym
    size: dict[int, int] = {}
    kept: dict[int, int] = {}
    for ms in months.values():
        first = min(ms)
        cohort = ym_of[first]
        if 201701 <= cohort <= 201712:
            size[cohort] = size.get(cohort, 0) + 1
            kept[cohort] = kept.get(cohort, 0) + (first + 1 in ms)
    return ["cohort", "size", "retained"], [[k, size[k], kept.get(k, 0)] for k in sorted(size)]


def t26(c: Csv) -> Result:
    po = _person_orders(c).sort(["order_purchase_timestamp", "order_id"])
    seq: dict[str, list[Any]] = {}
    for uid, ts in po.select("customer_unique_id", "order_purchase_timestamp").iter_rows():
        seq.setdefault(uid, []).append(ts)
    from datetime import timedelta

    n = rep = 0
    for stamps in seq.values():
        if stamps[0].year != 2017:
            continue
        n += 1
        if len(stamps) > 1 and stamps[1] <= stamps[0] + timedelta(days=90):
            rep += 1
    return ["n", "repeat", "pct"], [[n, rep, 100.0 * rep / n]]


def t27(c: Csv) -> Result:
    g = c.orders.group_by(pl.col("order_purchase_timestamp").dt.year().alias("year")).agg(
        pl.len().alias("total"),
        (pl.col("order_status") == "delivered").sum().alias("delivered"),
        (pl.col("order_status") == "canceled").sum().alias("canceled"),
    )
    g = g.with_columns((100.0 * pl.col("canceled") / pl.col("total")).alias("pct")).sort("year")
    return _rows(g)


def _median(values: list[float]) -> float:
    v = sorted(values)
    mid = len(v) // 2
    return float(v[mid]) if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def t28(c: Csv) -> Result:
    return ["median"], [[_median(_full_days(_delivery_ok(c))["days"].to_list())]]


def t29(c: Csv) -> Result:
    d = _delivery_ok(c).join(c.customers.select("customer_id", "customer_state"), on="customer_id")
    per_state: dict[str, list[int]] = {}
    for st, later, earlier in d.select(
        "customer_state", "order_delivered_customer_date", "order_purchase_timestamp"
    ).iter_rows():
        per_state.setdefault(st, []).append(int((later - earlier).total_seconds() // 86400))
    top = sorted(per_state, key=lambda s: (-len(per_state[s]), s))[:5]
    rows: list[list[Any]] = []
    for st in sorted(top):
        v = sorted(per_state[st])
        rank = -(-9 * len(v) // 10)  # ceil(0.9 * n), 1-based
        rows.append([st, v[rank - 1]])
    return ["state", "p90"], rows


def t30(c: Csv) -> Result:
    from datetime import timedelta

    d = _delivery_ok(c).join(c.customers.select("customer_id", "customer_state"), on="customer_id")
    stats: dict[str, list[int]] = {}
    for st, got, est in d.select(
        "customer_state", "order_delivered_customer_date", "order_estimated_delivery_date"
    ).iter_rows():
        s = stats.setdefault(st, [0, 0])
        s[0] += 1
        s[1] += got > est + timedelta(days=5)
    rows = [[st, n, 100.0 * b / n] for st, (n, b) in stats.items() if n >= 1000]
    rows.sort(key=lambda r: (-round(r[2], 2), r[0]))
    return ["state", "n", "pct"], rows[:5]


def t31(c: Csv) -> Result:
    counts = {"0-7": 0, "8-14": 0, "15-30": 0, "31+": 0}
    for days in _full_days(_delivery_ok(c))["days"]:
        key = "0-7" if days <= 7 else "8-14" if days <= 14 else "15-30" if days <= 30 else "31+"
        counts[key] += 1
    return ["bucket", "n"], [[k, v] for k, v in counts.items()]


def t32(c: Csv) -> Result:
    po = _person_orders(c).with_columns(pl.col("order_purchase_timestamp").dt.year().alias("y"))
    y17 = set(po.filter(pl.col("y") == 2017)["customer_unique_id"])
    y18 = set(po.filter(pl.col("y") == 2018)["customer_unique_id"])
    return ["n"], [[len(y17 & y18)]]


def t33(c: Csv) -> Result:
    items = c.items.select("order_id", "seller_id")
    delivered_ids = set(_delivered(c)["order_id"])
    five_star_orders = set(c.reviews.filter(pl.col("review_score") == 5)["order_id"])
    active: set[str] = set()
    with_five: set[str] = set()
    for oid, sid in items.iter_rows():
        if oid in delivered_ids:
            active.add(sid)
        if oid in five_star_orders:
            with_five.add(sid)
    return ["n"], [[len(active - with_five)]]


def t34(c: Csv) -> Result:
    j = (
        _delivered(c)
        .join(c.customers.select("customer_id", "customer_state"), on="customer_id")
        .join(c.items.select("order_id", "seller_id"), on="order_id")
        .join(c.sellers.select("seller_id", "seller_state"), on="seller_id")
    )
    g = j.group_by("customer_state").agg(
        pl.len().alias("items"),
        (pl.col("seller_state") == pl.col("customer_state")).sum().alias("same"),
    )
    g = g.with_columns((100.0 * pl.col("same") / pl.col("items")).alias("pct"))
    g = g.sort(["items", "customer_state"], descending=[True, False]).head(5)
    return ["state", "items", "pct"], [[s, n, p] for s, n, _, p in g.iter_rows()]


def t35(c: Csv) -> Result:
    zips = set(c.geolocation["geolocation_zip_code_prefix"])
    prefixes = c.customers["customer_zip_code_prefix"].to_list()
    matched = sum(z in zips for z in prefixes)
    return ["matched", "unmatched"], [[matched, len(prefixes) - matched]]


def t36(c: Csv) -> Result:
    types: dict[str, set[str]] = {}
    for oid, ptype in c.payments.select("order_id", "payment_type").iter_rows():
        types.setdefault(oid, set()).add(ptype)
    return ["n"], [[sum(len(v) > 1 for v in types.values())]]


def _order_totals(c: Csv, *, with_freight: bool) -> list[float]:
    delivered = set(_delivered(c)["order_id"])
    totals: dict[str, float] = {}
    for oid, price, freight in c.items.select("order_id", "price", "freight_value").iter_rows():
        if oid in delivered:
            totals[oid] = totals.get(oid, 0.0) + price + (freight if with_freight else 0.0)
    return list(totals.values())


def t37(c: Csv) -> Result:
    v = _order_totals(c, with_freight=True)
    return ["avg"], [[sum(v) / len(v)]]


def t37_item_price_only(c: Csv) -> Result:
    v = _order_totals(c, with_freight=False)
    return ["avg"], [[sum(v) / len(v)]]


def t37_payment_value(c: Csv) -> Result:
    delivered = set(_delivered(c)["order_id"])
    totals: dict[str, float] = {}
    for oid, val in c.payments.select("order_id", "payment_value").iter_rows():
        if oid in delivered:
            totals[oid] = totals.get(oid, 0.0) + val
    return ["avg"], [[sum(totals.values()) / len(totals)]]


def _best_product(c: Csv, key: str) -> Result:
    j = c.items.join(_delivered(c).select("order_id"), on="order_id")
    score: dict[str, float] = {}
    seen: set[tuple[str, str]] = set()
    for oid, pid, price in j.select("order_id", "product_id", "price").iter_rows():
        if key == "units":
            score[pid] = score.get(pid, 0) + 1
        elif key == "revenue":
            score[pid] = score.get(pid, 0.0) + price
        elif (oid, pid) not in seen:
            seen.add((oid, pid))
            score[pid] = score.get(pid, 0) + 1
    best = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return ["product_id"], [[best]]


def t38(c: Csv) -> Result:
    return _best_product(c, "units")


def t38_revenue(c: Csv) -> Result:
    return _best_product(c, "revenue")


def t38_distinct_orders(c: Csv) -> Result:
    return _best_product(c, "orders")


def _avg_days(c: Csv, later: str, earlier: str) -> Result:
    secs = _secs(_delivery_ok(c), later, earlier)
    return ["avg_days"], [[sum(secs) / len(secs) / 86400.0]]


def t39(c: Csv) -> Result:
    return _avg_days(c, "order_delivered_customer_date", "order_purchase_timestamp")


def t39_approval_to_delivery(c: Csv) -> Result:
    return _avg_days(c, "order_delivered_customer_date", "order_approved_at")


def t39_carrier_to_delivery(c: Csv) -> Result:
    return _avg_days(c, "order_delivered_customer_date", "order_delivered_carrier_date")


def _active_people(c: Csv, orders: pl.DataFrame) -> Result:
    o = orders.filter(pl.col("order_purchase_timestamp").dt.year() == 2018)
    people = o.join(c.customers.select("customer_id", "customer_unique_id"), on="customer_id")
    return ["n"], [[people["customer_unique_id"].n_unique()]]


def t40(c: Csv) -> Result:
    return _active_people(c, _delivered(c))


def t40_placed_not_canceled(c: Csv) -> Result:
    return _active_people(
        c, c.orders.filter(~pl.col("order_status").is_in(["canceled", "unavailable"]))
    )


def t40_any_order(c: Csv) -> Result:
    return _active_people(c, c.orders)


def t41(c: Csv) -> Result:
    cc = c.payments.filter(pl.col("payment_type") == "credit_card")
    many = cc.filter(pl.col("payment_installments") >= 6)
    single = cc.filter(pl.col("payment_installments") == 1)
    return ["pct", "avg6", "avg1"], [
        [
            100.0 * many.height / cc.height,
            many["payment_value"].mean(),
            single["payment_value"].mean(),
        ]
    ]


def t42(c: Csv) -> Result:
    orders_of: dict[str, set[str]] = {}
    for rid, oid in c.reviews.select("review_id", "order_id").iter_rows():
        orders_of.setdefault(rid, set()).add(oid)
    return ["distinct", "shared"], [[len(orders_of), sum(len(v) > 1 for v in orders_of.values())]]


def t43(c: Csv) -> Result:
    hits = c.reviews.filter(
        pl.col("review_comment_message").str.to_lowercase().str.contains("atras", literal=True)
    )
    return ["n", "avg"], [[hits.height, hits["review_score"].mean()]]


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
    "t16_sp_buyers_out_of_state_sellers_top_categories": t16,
    "t17_items_without_category_or_translation": t17,
    "t18_perfumery_name_description_lengths": t18,
    "t19_orders_without_items_by_status": t19,
    "t20_repeat_buyers": t20,
    "t21_monthly_item_revenue_mom_growth_2017": t21,
    "t22_cumulative_delivered_orders_by_month": t22,
    "t23_top_seller_per_state": t23,
    "t24_three_month_moving_average_orders": t24,
    "t25_2017_cohort_next_month_retention": t25,
    "t26_second_order_within_90_days": t26,
    "t27_cancellation_rate_by_year": t27,
    "t28_median_delivery_days": t28,
    "t29_p90_delivery_days_top_states": t29,
    "t30_states_with_most_sla_breaches": t30,
    "t31_delivery_time_buckets": t31,
    "t32_customers_in_both_2017_and_2018": t32,
    "t33_sellers_without_five_star_reviews": t33,
    "t34_same_state_fulfilment_top_states": t34,
    "t35_customers_with_geolocation_match": t35,
    "t36_orders_with_multiple_payment_types": t36,
    "t37_average_order_value": t37,
    "t38_best_selling_product": t38,
    "t39_average_delivery_time": t39,
    "t40_active_customers_2018": t40,
    "t41_credit_card_installment_profile": t41,
    "t42_distinct_review_ids": t42,
    "t43_delay_mentions_in_review_comments": t43,
}
# Cross-checks for the alternative interpretations of ambiguous tasks, keyed (task id, label)
ALT_CROSSCHECKS: dict[tuple[str, str], Callable[[Csv], Result]] = {
    ("t12_total_revenue_2017", "item_price_only"): t12_item_price_only,
    ("t12_total_revenue_2017", "payment_value"): t12_payment_value,
    ("t37_average_order_value", "item_price_only"): t37_item_price_only,
    ("t37_average_order_value", "payment_value"): t37_payment_value,
    ("t38_best_selling_product", "revenue"): t38_revenue,
    ("t38_best_selling_product", "distinct_orders"): t38_distinct_orders,
    ("t39_average_delivery_time", "approval_to_delivery"): t39_approval_to_delivery,
    ("t39_average_delivery_time", "carrier_to_delivery"): t39_carrier_to_delivery,
    ("t40_active_customers_2018", "placed_not_canceled"): t40_placed_not_canceled,
    ("t40_active_customers_2018", "any_order"): t40_any_order,
}
