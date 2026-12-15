from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dataworker.catalog.profile import TableProfile, profile_table
from dataworker.text2sql.linking import (
    CatalogDescriptions,
    LinkerConfig,
    SchemaLinker,
    SchemaSlice,
)
from dataworker.text2sql.retrieval_v2 import (
    GENERIC_SYNONYMS,
    OLIST_SYNONYMS,
    SchemaLinkerV2,
    V2Config,
    analyse_query,
    load_value_samples,
    make_linker,
    structural_profiles,
)
from tests.catalog.sqlite_fake import make_connector

FIXTURES = Path(__file__).parents[1] / "fixtures"
OLIST_VALUES = (
    Path(__file__).parents[2] / "dataworker" / "text2sql" / "data" / "olist_value_samples.json"
)


@pytest.fixture(scope="module")
def v2() -> SchemaLinkerV2:
    linker = make_linker("v2", value_samples=load_value_samples(OLIST_VALUES))
    assert isinstance(linker, SchemaLinkerV2)
    return linker


@pytest.fixture(scope="module")
def toy() -> SchemaLinkerV2:
    d = CatalogDescriptions.load(FIXTURES / "toy_retail_schema.json")
    linker = make_linker(
        "v2", descriptions=d, value_samples=load_value_samples(FIXTURES / "toy_retail_values.json")
    )
    assert isinstance(linker, SchemaLinkerV2)
    return linker


# -- factory ------------------------------------------------------------------------------------


def test_factory_selects_version() -> None:
    assert isinstance(make_linker("v1"), SchemaLinker)
    assert isinstance(make_linker("v2"), SchemaLinkerV2)
    with pytest.raises(ValueError):
        make_linker("v3")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_linker("v1", config=V2Config())


def test_v2_is_a_drop_in_for_v1(v2: SchemaLinkerV2) -> None:
    q = "Average review score by customer state"
    one, two = make_linker("v1").link(q), v2.link(q)
    assert isinstance(two, SchemaSlice) and isinstance(one, SchemaSlice)
    assert "CREATE TABLE" in two.render()
    assert v2.link(q, LinkerConfig(k_tables=2)).tables  # the v1 config object is accepted
    assert [s.question for s in v2.link_many(["orders", "payments"])] == ["orders", "payments"]
    assert v2.link("zzzz qqqq").tables == []


# -- query analysis -----------------------------------------------------------------------------


def _plan(q: str):
    d = CatalogDescriptions.olist()
    tables = {n: list(t.columns) for n, t in d.tables.items()}
    return analyse_query(q, synonyms=GENERIC_SYNONYMS, tables=tables)


def test_query_plan_pins_quoted_and_snake_case_identifiers() -> None:
    p = _plan('Sum `price` per "orders" and order_payments.payment_value')
    assert p.pinned_tables == ["orders"]
    assert set(p.pinned_columns) == {"order_items.price", "order_payments.payment_value"}
    assert "price" not in p.terms  # consumed as an identifier
    assert _plan("orders with status 'delivered'").literals == ["delivered"]


def test_query_plan_drops_shape_words_and_digits_and_sets_time_cue() -> None:
    p = _plan("Top 5 average total sales in 2017")
    assert not {"top", "averag", "average", "total", "2017", "5"} & set(p.terms)
    assert p.time_cue == 1.0
    assert _plan("trend of sales").time_cue == pytest.approx(0.6)
    assert _plan("sales by seller").time_cue == 0.0
    assert _plan("orders in the last 30 days").time_cue == 1.0
    assert _plan("orders on 2018-03-04").time_cue == 1.0
    assert _plan("I may have a Q3 target").time_cue == 1.0
    assert _plan("it may happen").time_cue == 0.0  # "may" is not the month here


# -- ambiguity ----------------------------------------------------------------------------------


def test_generic_word_state_follows_the_other_tables(v2: SchemaLinkerV2) -> None:
    sellers = v2.link("What is the average freight value per seller state?")
    assert "sellers" in sellers.table_names and "customers" not in sellers.table_names
    assert "state" in sellers.ambiguous_terms
    cust = v2.link("Average review score by customer state")
    assert set(cust.table_names) >= {"order_reviews", "customers", "orders"}
    assert "sellers" not in cust.table_names
    assert any(t.bridge and t.name == "orders" for t in cust.tables)


def test_damping_removes_the_far_table_that_only_shares_the_word(v2: SchemaLinkerV2) -> None:
    q = "average review score per state"
    on = v2.link(q)
    off = v2.link(q, V2Config(ambiguity_damp=1.0))
    assert "geolocation" not in on.table_names and "customers" in on.table_names
    assert "geolocation" in off.table_names  # without damping the generic word pulls it in


def test_toy_city_is_disambiguated_by_the_table_that_is_named(toy: SchemaLinkerV2) -> None:
    sl = toy.link("Which cities have the most platinum customers?")
    assert sl.table_names == ["customers"]
    sl = toy.link("How many sales per store city?")
    assert "stores" in sl.table_names and "customers" not in sl.table_names


# -- relationship expansion ---------------------------------------------------------------------


def test_bridge_table_and_join_keys_are_added(v2: SchemaLinkerV2) -> None:
    sl = v2.link("Which customer state has the highest average freight value per order item?")
    by = {t.name: t for t in sl.tables}
    assert {"order_items", "orders", "customers"} <= set(by)
    assert by["orders"].bridge and len(sl.tables) <= 4 + 2
    keys = {(j.left, j.right) for j in sl.joins}
    assert ("orders.customer_id", "customers.customer_id") in keys
    assert {"customer_id", "order_id"} <= {c.name for c in by["orders"].columns}


def test_hop_limit_and_table_cap(v2: SchemaLinkerV2) -> None:
    q = "Which customer state has the highest average freight value per order item?"
    capped = v2.link(q, V2Config(max_bridges=0))
    assert "orders" not in capped.table_names
    assert any("table cap" in w for w in capped.warnings) or any(
        "no confident join path" in w or "dropped" in w for w in capped.warnings
    )
    one_hop = v2.link(q, V2Config(max_hops=1))
    assert "orders" not in one_hop.table_names


def test_fanout_is_flagged_in_the_rendered_slice(v2: SchemaLinkerV2) -> None:
    sl = v2.link("What was the total item revenue of delivered orders and the payments in 2017?")
    assert {"orders", "order_items", "order_payments"} <= set(sl.table_names)
    text = sl.render()
    assert "one-to-many" in text and "aggregate" in text
    assert any("orders has several one-to-many children" in w for w in sl.warnings)
    assert "-- Join cautions:" in text


def test_soft_join_is_rendered_with_a_caveat(v2: SchemaLinkerV2) -> None:
    sl = v2.link("Top product categories in English by number of items sold")
    soft = [j for j in sl.joins if j.right.startswith("product_category_translation.")]
    assert soft and "not a declared FK" in soft[0].note and "LEFT JOIN" in soft[0].note
    declared = [j for j in sl.joins if j.left.startswith("order_items.product_id")]
    assert declared and declared[0].note.startswith("declared")


def test_structural_profiles_have_no_invented_row_counts(v2: SchemaLinkerV2) -> None:
    sl = v2.link("total item revenue of delivered orders and payments in 2017")
    assert "rows per key" not in sl.render()  # declared keys, not measured data
    profs = structural_profiles(CatalogDescriptions.olist())
    oi = next(p for p in profs if p.table == "order_items")
    assert oi.column("order_id").distinct_ratio < 0.98  # type: ignore[union-attr]
    assert next(p for p in profs if p.table == "orders").column("order_id").distinct_ratio == 1.0  # type: ignore[union-attr]


def test_measured_profiles_report_rows_per_key() -> None:
    conn = make_connector()
    profs: list[TableProfile] = [profile_table(conn, t) for t in conn.list_tables()]
    linker = make_linker("v2", profiles=profs)
    sl = linker.link("average price of items per customer")
    assert {"order_items", "orders", "customers"} <= set(sl.table_names)
    assert linker.index.measured  # type: ignore[union-attr]
    assert "rows per key" in sl.render()


# -- column pruning -----------------------------------------------------------------------------


def test_column_pruning_keeps_keys_time_and_filters(v2: SchemaLinkerV2) -> None:
    sl = v2.link("What was the total item revenue of delivered orders in each quarter of 2017?")
    cols = {c for c in sl.column_refs()}
    assert "orders.order_status" in cols  # 'delivered' is a stored value: filter column
    assert "orders.order_purchase_timestamp" in cols  # time cue
    assert "order_items.price" in cols
    assert {"orders.order_id", "order_items.order_id"} <= cols  # join keys
    # other date columns are not dragged in by the time cue alone
    assert "orders.order_approved_at" not in cols


def test_per_table_column_cap(v2: SchemaLinkerV2) -> None:
    q = "order status purchase approved delivered carrier customer estimated date of orders"
    wide = v2.link(q, V2Config(max_columns_per_table=2))
    orders = next(t for t in wide.tables if t.name == "orders")
    assert sum(1 for c in orders.columns if not c.is_key) <= 2 + 2  # +2: filter, time
    free = v2.link(q, V2Config(max_columns_per_table=8))
    assert len(next(t for t in free.tables if t.name == "orders").columns) > len(orders.columns)


def test_value_in_profile_selects_the_column(toy: SchemaLinkerV2) -> None:
    sl = toy.link("Revenue of gold customers")
    assert "customers.loyalty_tier" in sl.column_refs()
    assert {"customers", "sales"} <= set(sl.table_names)


def test_pinned_column_is_kept() -> None:
    sl = make_linker("v2").link("Show `order_approved_at` for orders")
    assert "orders.order_approved_at" in sl.column_refs()


# -- determinism --------------------------------------------------------------------------------


def _dump(linker: SchemaLinkerV2) -> str:
    qs = [
        "Which customer state has the highest average freight value per order item?",
        "total revenue in 2017",
        "payments with vouchers and delivered orders",
    ]
    return json.dumps([linker.link(q).model_dump(mode="json") for q in qs], sort_keys=True)


def test_determinism_across_instances_and_hash_seeds() -> None:
    a = _dump(make_linker("v2", synonyms=OLIST_SYNONYMS))  # type: ignore[arg-type]
    b = _dump(make_linker("v2", synonyms=OLIST_SYNONYMS))  # type: ignore[arg-type]
    assert a == b
    code = (
        "import json;from dataworker.text2sql.retrieval_v2 import make_linker, OLIST_SYNONYMS;"
        "l=make_linker('v2', synonyms=OLIST_SYNONYMS);"
        "qs=['Which customer state has the highest average freight value per order item?',"
        "'total revenue in 2017','payments with vouchers and delivered orders'];"
        "print(json.dumps([l.link(q).model_dump(mode='json') for q in qs], sort_keys=True))"
    )
    outs = set()
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            cwd=Path(__file__).parents[2],
        )
        outs.add(r.stdout.strip())
    assert outs == {a}


# -- recall layers: entities, metrics, low-signal widening -----------------------------------------


def _tables(linker: SchemaLinkerV2, q: str, cfg: V2Config | None = None) -> set[str]:
    return {t.name for t in linker.link(q, cfg).tables}


def test_person_nouns_seed_customers_with_the_stable_identifier(v2: SchemaLinkerV2) -> None:
    for q in (
        "How many active customers did we have in 2018?",
        "How many shoppers placed more than one order?",
        "How many people ordered twice within 90 days?",
    ):
        sl = v2.link(q)
        assert {"customers", "orders"} <= {t.name for t in sl.tables}, q
        cols = {f"{t.name}.{c.name}" for t in sl.tables for c in t.columns}
        assert "customers.customer_unique_id" in cols, q
    off = V2Config(use_entities=False, use_metrics=False)
    assert "customers" not in _tables(v2, "How many active customers did we have in 2018?", off)


def test_plural_names_are_entities_but_singular_modifiers_are_not(v2: SchemaLinkerV2) -> None:
    assert "sellers" in _tables(v2, "Which sellers shipped the heaviest products?")
    # "the customer" modifies the delivery date: no entity seed for the customers table
    q = "Average number of days between purchase and delivery to the customer"
    assert "customers" not in _tables(v2, q)


def test_metric_registry_seeds_tables_and_columns(v2: SchemaLinkerV2) -> None:
    sl = v2.link("What is the gross merchandise value in 2017?")
    cols = {f"{t.name}.{c.name}" for t in sl.tables for c in t.columns}
    assert {"orders", "order_items"} <= {t.name for t in sl.tables}
    assert {"order_items.price", "orders.order_status"} <= cols  # expression + filter columns


def test_low_signal_question_widens_with_metric_tables(v2: SchemaLinkerV2) -> None:
    q = "What is the average order value?"
    assert {"orders", "order_items"} <= _tables(v2, q)
    assert _tables(v2, q, V2Config(widen_low_signal=False, use_entities=False)) != _tables(v2, q)


def test_ambiguous_metric_includes_every_candidate_interpretation_when_low_signal(
    v2: SchemaLinkerV2,
) -> None:
    generic = make_linker("v2", synonyms=GENERIC_SYNONYMS)
    assert isinstance(generic, SchemaLinkerV2)
    got = _tables(generic, "What is the revenue?")
    assert {"orders", "order_items", "order_payments"} <= got  # GMV, incl. freight, paid
    # without the low-signal widening only the default interpretation (incl. freight) is seeded
    assert "order_payments" not in _tables(
        generic, "What is the revenue?", V2Config(widen_low_signal=False)
    )


def test_recall_layers_need_a_semantic_layer_for_foreign_schemas() -> None:
    d = CatalogDescriptions.load(FIXTURES / "toy_retail_schema.json")
    toy = make_linker("v2", descriptions=d)
    assert isinstance(toy, SchemaLinkerV2) and toy.semantic is None
    assert {"employees", "stores"} <= _tables(toy, "Which cashiers work in the Berlin stores?")
