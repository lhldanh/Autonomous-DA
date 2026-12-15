from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.catalog.profile import CorruptProfileError, TableProfile, profile_table
from dataworker.catalog.relationships import (
    discover_relationships,
    load_relationships,
    relationships_stale_for,
    render_relationships_for_prompt,
    save_relationships,
)
from dataworker.text2sql.linking import CatalogDescriptions
from tests.catalog.sqlite_fake import MultiSqliteConnector, make_connector


def _profiles(conn: MultiSqliteConnector) -> list[TableProfile]:
    return [profile_table(conn, t) for t in conn.list_tables()]


def _find(rel, lt: str, lc: str, rt: str, rc: str):
    return next(
        (
            c
            for c in rel.candidates
            if (c.left_table, c.left_columns, c.right_table, c.right_columns)
            == (lt, [lc], rt, [rc])
        ),
        None,
    )


def test_inferred_joins_without_connector_are_capped() -> None:
    rel = discover_relationships(_profiles(make_connector()))
    c = _find(rel, "orders", "customer_id", "customers", "customer_id")
    assert c and c.source == "inferred"
    assert c.cardinality == "many_to_one" and c.fan_out_risk == "moderate"
    assert c.confidence <= 0.6 and c.value_overlap is None
    assert c.avg_rows_per_key_left == 1.5 and c.avg_rows_per_key_right == 1.0  # 6 rows / 4 keys
    # order_items.order_id repeats, orders.order_id is unique -> child is order_items
    d = _find(rel, "order_items", "order_id", "orders", "order_id")
    assert d and d.cardinality == "many_to_one"
    assert d.avg_rows_per_key_left == pytest.approx(7 / 5, abs=0.01)  # 5 distinct order ids


def test_value_overlap_raises_and_lowers_confidence() -> None:
    conn = make_connector()
    profs = _profiles(conn)
    rel = discover_relationships(profs, connector=conn)
    c = _find(rel, "orders", "customer_id", "customers", "customer_id")
    assert c and c.value_overlap == 1.0 and c.confidence == 0.4 + 0.2 + 0.4
    assert any("100% of sampled" in e for e in c.evidence)
    # all statements are validated read-only SELECTs
    assert conn.sqls and all(s.upper().startswith("SELECT") for s in conn.sqls)

    # same column names, disjoint values: overlap 0 -> confidence collapses below the threshold
    other = MultiSqliteConnector(
        {
            "a": ("k_id INTEGER, x TEXT", [(i, "x") for i in range(1, 6)]),
            "b": ("k_id INTEGER, y TEXT", [(i, "y") for i in range(101, 106)]),
        }
    )
    assert _find(discover_relationships(_profiles(other)), "a", "k_id", "b", "k_id") or _find(
        discover_relationships(_profiles(other)), "b", "k_id", "a", "k_id"
    )
    assert discover_relationships(_profiles(other), connector=other).candidates == []


def test_many_to_many_is_high_fan_out() -> None:
    conn = MultiSqliteConnector(
        {
            "left_t": ("grp_id INTEGER, a INTEGER", [(1, 1), (1, 2), (2, 3), (2, 4)]),
            "right_t": ("grp_id INTEGER, b INTEGER", [(1, 1), (1, 2), (2, 3), (2, 4)]),
        }
    )
    rel = discover_relationships(_profiles(conn), min_confidence=0.2)
    [c] = rel.candidates
    assert c.cardinality == "many_to_many" and c.fan_out_risk == "high"
    assert c.avg_rows_per_key_left == 2.0 and c.avg_rows_per_key_right == 2.0
    assert "FAN-OUT HIGH" in render_relationships_for_prompt(rel, min_confidence=0.0)


def test_one_to_one() -> None:
    conn = MultiSqliteConnector(
        {
            "users": ("user_id INTEGER", [(i,) for i in range(1, 6)]),
            "profiles": ("user_id INTEGER, bio TEXT", [(i, "b") for i in range(1, 6)]),
        }
    )
    [c] = discover_relationships(_profiles(conn)).candidates
    assert c.cardinality == "one_to_one" and c.fan_out_risk == "none"


def test_generic_names_and_unrelated_columns_are_not_joined() -> None:
    conn = MultiSqliteConnector(
        {
            "t1": ("id INTEGER, status TEXT", [(i, "s") for i in range(5)]),
            "t2": ("id INTEGER, status TEXT", [(i, "s") for i in range(5)]),
        }
    )
    assert discover_relationships(_profiles(conn)).candidates == []
    rel = discover_relationships(_profiles(make_connector()))
    assert _find(rel, "orders", "status", "customers", "city") is None
    assert all(c.confidence >= 0.4 for c in rel.candidates)


def test_declared_foreign_keys_and_soft_joins() -> None:
    cat = CatalogDescriptions.model_validate(
        {
            "tables": {
                "orders": {
                    "foreign_keys": [
                        {
                            "columns": ["customer_id"],
                            "ref_table": "customers",
                            "ref_columns": ["customer_id"],
                        }
                    ]
                },
                "customers": {},
            },
            "soft_joins": [
                {"left": "order_items.order_id", "right": "orders.order_id", "note": "via item"}
            ],
        }
    )
    rel = discover_relationships(_profiles(make_connector()), cat)
    fk = _find(rel, "orders", "customer_id", "customers", "customer_id")
    assert fk and fk.source == "declared" and fk.confidence == 1.0
    assert fk.cardinality == "many_to_one"  # fan-out still estimated from profiles
    soft = _find(rel, "order_items", "order_id", "orders", "order_id")
    assert soft and soft.source == "soft_join" and soft.confidence == 0.8
    # declared joins are not proposed a second time as inferred
    assert (
        sum(1 for c in rel.candidates if c.left_table == "orders" and c.right_table == "customers")
        == 1
    )
    assert rel.candidates[0].confidence == 1.0  # sorted by confidence


def test_declared_without_profiles_is_unknown_cardinality() -> None:
    cat = CatalogDescriptions.olist()
    rel = discover_relationships([], cat)
    assert rel.candidates and all(c.cardinality == "unknown" for c in rel.candidates)
    assert all(c.source in {"declared", "soft_join"} for c in rel.candidates)


def test_render_and_join_sql() -> None:
    rel = discover_relationships(_profiles(make_connector()))
    text = render_relationships_for_prompt(rel, min_confidence=0.5)
    assert text.startswith("JOINS:") and "orders l JOIN customers r ON" in text
    assert "fan-out" in text
    assert render_relationships_for_prompt(rel, min_confidence=2.0) == ""


def test_persistence_and_staleness(tmp_path: Path) -> None:
    conn = make_connector()
    profs = _profiles(conn)
    rel = discover_relationships(profs)
    path = save_relationships(tmp_path, rel)
    assert load_relationships(tmp_path) == rel
    assert load_relationships(tmp_path / "missing") is None
    assert relationships_stale_for(rel, profs) == []
    conn.conn.execute("PRAGMA query_only = OFF")
    conn.conn.execute("INSERT INTO customers VALUES ('c9', 'rio')")
    changed = _profiles(conn)
    assert relationships_stale_for(rel, changed) == ["customers"]
    # a table that disappeared counts as stale too
    assert relationships_stale_for(rel, changed[:1]) == ["customers", "order_items"]
    path.write_text(path.read_text().replace('"confidence": 0.6', '"confidence": 0.9'))
    with pytest.raises(CorruptProfileError):
        load_relationships(tmp_path)
