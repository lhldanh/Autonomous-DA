from __future__ import annotations

import re
from pathlib import Path

import pytest
import sqlglot
from sqlglot import exp

from dataworker.sql.catalog import SchemaCatalog
from dataworker.text2sql.linking import (
    CatalogDescriptions,
    LinkerConfig,
    SchemaIndex,
    SchemaLinker,
    build_query,
    merge_slices,
)
from dataworker.text2sql.text import split_identifier, stem, tokenize

DDL = Path(__file__).parents[2] / "infra" / "sql" / "01_olist_schema.sql"


@pytest.fixture(scope="module")
def linker() -> SchemaLinker:
    return SchemaLinker.for_olist()


def test_identifier_splitting_and_stemming() -> None:
    assert split_identifier("order_purchaseTimestamp") == ["order", "purchase", "timestamp"]
    assert tokenize("How many orders were cancelled?") == ["order", "cancel"]
    assert stem("status") == "status"
    assert stem("categories") == "category"


def test_descriptions_match_ddl() -> None:
    d = CatalogDescriptions.olist()
    parsed = sqlglot.parse(DDL.read_text(), read="postgres")
    ddl_cols: dict[str, list[str]] = {}
    ddl_fks: set[tuple[str, str, str, str]] = set()
    for stmt in parsed:
        if not isinstance(stmt, exp.Create) or stmt.args.get("kind") != "TABLE":
            continue
        schema = stmt.this
        table = schema.this.name
        ddl_cols[table] = [c.name for c in schema.expressions if isinstance(c, exp.ColumnDef)]
        for c in schema.expressions:
            ref = c.find(exp.Reference)
            if ref is not None and isinstance(c, exp.ColumnDef):
                target = ref.this
                ddl_fks.add((table, c.name, target.this.name, target.expressions[0].name))
    assert set(ddl_cols) == set(d.tables)
    for t, cols in ddl_cols.items():
        assert list(d.tables[t].columns) == cols, t
        assert all(c.description for c in d.tables[t].columns.values()), t
    desc_fks = {
        (t, fk.columns[0], fk.ref_table, fk.ref_columns[0])
        for t, td in d.tables.items()
        for fk in td.foreign_keys
    }
    assert desc_fks == ddl_fks


def test_descriptions_record_known_quirks() -> None:
    d = CatalogDescriptions.olist()
    text = {
        t: (td.description + " ".join(c.description for c in td.columns.values())).lower()
        for t, td in d.tables.items()
    }
    assert "duplicate" in text["order_reviews"] or "not unique" in text["order_reviews"]
    assert "lenght" in text["products"]
    assert "many rows per zip" in text["geolocation"]
    assert "portuguese" in text["product_category_translation"]
    for status in ("delivered", "canceled", "shipped"):
        assert status in d.tables["orders"].columns["order_status"].description
    for pt in ("credit_card", "boleto", "voucher", "debit_card"):
        assert pt in d.tables["order_payments"].columns["payment_type"].description


def test_synonym_expansion() -> None:
    q = build_query("total revenue per month")
    assert {"price", "payment", "freight"} <= set(q)
    assert q["revenue"] == 1.0 and q["price"] < 1.0
    late = build_query("which orders arrived late?")
    assert set(tokenize("estimated delivery")) <= set(late)


def test_links_expected_tables_and_columns(linker: SchemaLinker) -> None:
    s = linker.link("What is the average review score of delivered orders by customer state?")
    assert {"order_reviews", "orders", "customers"} <= set(s.table_names)
    refs = s.column_refs()
    assert {"order_reviews.review_score", "customers.customer_state", "orders.order_status"} <= refs


def test_bridging_table_is_added_with_join_keys(linker: SchemaLinker) -> None:
    s = linker.link("average review score for each seller", LinkerConfig(k_tables=2))
    assert {"order_reviews", "sellers"} <= set(s.table_names)
    # order_reviews and sellers are only joinable through orders and order_items
    assert {"orders", "order_items"} <= set(s.table_names)
    bridges = {t.name for t in s.tables if t.bridge}
    assert bridges == {"orders", "order_items"}
    refs = s.column_refs()
    assert {
        "order_reviews.order_id",
        "orders.order_id",
        "order_items.order_id",
        "order_items.seller_id",
        "sellers.seller_id",
    } <= refs
    pairs = {(j.left, j.right) for j in s.joins}
    assert ("order_items.seller_id", "sellers.seller_id") in pairs


def test_join_keys_always_kept(linker: SchemaLinker) -> None:
    s = linker.link("total price of items", LinkerConfig(k_tables=1, k_columns=1))
    items = next(t for t in s.tables if t.name == "order_items")
    keys = {c.name for c in items.columns if c.is_key}
    assert {"order_id", "order_item_id", "product_id", "seller_id"} <= keys
    assert "order_items.price" in s.column_refs()


def test_every_slice_table_has_reason_and_score(linker: SchemaLinker) -> None:
    s = linker.link("how many customers per state")
    assert s.tables and all(t.reason for t in s.tables)
    primary = [t for t in s.tables if not t.bridge]
    assert all(t.score > 0 for t in primary)
    assert [t.score for t in primary] == sorted((t.score for t in primary), reverse=True)


def test_unrelated_question_gives_empty_slice(linker: SchemaLinker) -> None:
    assert linker.link("zzzz qqqq").tables == []


def test_render_is_compact_ddl_with_trimmed_descriptions(linker: SchemaLinker) -> None:
    text = linker.link("average review score per order").render(max_column_desc=40)
    assert "CREATE TABLE order_reviews (" in text
    assert "review_score SMALLINT" in text
    for line in text.splitlines():
        if line.strip().startswith(("review", "order_id")):
            assert len(line.split("-- ", 1)[-1]) <= 43
    assert re.search(r"-- Joins:\n--   order_reviews.order_id = orders.order_id", text)


def test_soft_join_adds_zip_columns_and_caveat(linker: SchemaLinker) -> None:
    s = linker.link("latitude of customer zip code", LinkerConfig(k_tables=2))
    if {"customers", "geolocation"} <= set(s.table_names):
        assert {
            "customers.customer_zip_code_prefix",
            "geolocation.geolocation_zip_code_prefix",
        } <= (s.column_refs())
        assert any("approximate" in j.note for j in s.joins)


def test_merge_slices_unions_tables_and_columns(linker: SchemaLinker) -> None:
    a = linker.link("how many orders were canceled")
    b = linker.link("average review score")
    m = merge_slices([a, b], question="both")
    assert set(m.table_names) >= set(a.table_names) | set(b.table_names)
    assert m.column_refs() >= a.column_refs() | b.column_refs()


def test_index_restricts_to_catalog() -> None:
    d = CatalogDescriptions.olist()
    catalog = SchemaCatalog({"orders": ["order_id", "order_status", "extra_col"]})
    idx = SchemaIndex(d, catalog)
    assert idx.table_names == ["orders"]
    s = SchemaLinker(idx).link("order status")
    assert s.table_names == ["orders"]
    assert "orders.extra_col" not in s.column_refs()


def test_deterministic(linker: SchemaLinker) -> None:
    q = "revenue by product category"
    assert linker.link(q).render() == linker.link(q).render()


def test_link_for_prompt_keeps_the_whole_small_schema(linker: SchemaLinker) -> None:
    # t16/t26/t39: pruned slices dropped customers/sellers, customer_unique_id, order_status
    sl = linker.link_for_prompt("Which categories had the most revenue?", "Top categories")
    cols = sl.column_refs()
    assert {"customers.customer_unique_id", "orders.order_status", "sellers.seller_state"} <= cols
    assert sorted(sl.table_names) == sorted(linker.index.table_names)
    assert sl.joins  # join hints cover every table
    assert "customer_unique_id" in sl.render()


def test_link_for_prompt_orders_tables_by_relevance_and_merges_texts(linker: SchemaLinker) -> None:
    sl = linker.link_for_prompt("review score", "")
    assert sl.table_names[0] == "order_reviews"
    assert sl.question == "review score"


def test_link_for_prompt_slices_a_schema_over_the_column_budget() -> None:
    small = SchemaLinker(
        SchemaIndex(CatalogDescriptions.olist()), LinkerConfig(full_schema_max_columns=10)
    )
    sl = small.link_for_prompt("average review score", "")
    assert len(sl.tables) < len(small.index.table_names)
    assert "order_reviews" in sl.table_names


def test_soft_join_bridges_category_translation_to_order_items_through_products(
    linker: SchemaLinker,
) -> None:
    """products <-> product_category_translation is an undeclared (soft) join; a slice that picks
    the translation table and order_items must still carry products, or the investigator sees no
    way to reach a category (the b11_1 run concluded 'no category variable')."""
    idx = linker.index
    assert idx.bridge_path("product_category_translation", "order_items") == [
        "product_category_translation",
        "products",
        "order_items",
    ]
    cfg = LinkerConfig()
    assert linker._bridges(["orders", "order_items", "product_category_translation"], cfg) == [
        "products"
    ]
