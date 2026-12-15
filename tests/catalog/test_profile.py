from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

import dataworker.catalog.profile as profile_mod
from dataworker.catalog.profile import (
    CorruptProfileError,
    ProfileError,
    ProfileLimits,
    ProfileStore,
    check_freshness,
    is_profile_stale,
    profile_table,
    render_profile_for_prompt,
    typo_suggestions,
)
from dataworker.connectors.sql_guard import parse_select_only
from tests.catalog.sqlite_fake import MultiSqliteConnector, make_connector

TODAY = dt.date(2024, 6, 1)


def test_orders_profile_hand_checked() -> None:
    conn = make_connector()
    p = profile_table(conn, "orders", today=TODAY)
    assert (p.row_count, p.sample_rows, p.sampled) == (6, 6, False)
    oid = p.column("order_id")
    assert oid and oid.distinct_estimate == 6 and oid.distinct_is_exact
    assert (oid.min, oid.max) == (1, 6) and oid.distinct_ratio == 1.0
    assert oid.quantiles["p50"] == 3.5 and oid.mean == 3.5  # type-7 quantile of 1..6
    amount = p.column("amount")
    assert amount and amount.null_count == 1 and amount.null_rate == pytest.approx(1 / 6, abs=1e-5)
    # values 45.5, 80, 100, 120, 200: median 100, p25 80, p75 120
    assert amount.quantiles["p25"] == 80 and amount.quantiles["p50"] == 100
    assert amount.quantiles["p75"] == 120
    assert amount.mean == pytest.approx(109.1)
    status = p.column("status")
    assert status and status.distinct_estimate == 3 and status.type_class == "string"
    assert [(t.value, t.count) for t in status.top_values] == [
        ("delivered", 4),
        ("canceled", 1),
        ("shipped", 1),
    ]  # ties broken by value, deterministic
    assert status.top_values[0].share == pytest.approx(4 / 6)
    assert (status.min_length, status.max_length) == (7, 9)
    created = p.column("created_at")
    assert created and created.type_class == "date"  # ISO strings detected
    assert created.date_range == ("2017-01-05", "2017-03-12")
    assert p.content_hash == p.compute_hash() and len(p.schema_fingerprint) == 32


def test_sampling_bounds_the_scan() -> None:
    conn = make_connector()
    p = profile_table(conn, "orders", sample_rows=3, today=TODAY)
    assert p.sampled and p.row_count == 6 and p.sample_rows == 3
    assert any("not random" in n for n in p.notes)
    oid = p.column("order_id")
    assert oid and oid.distinct_estimate == 6  # all-unique sample extrapolated to 6 rows
    assert oid.distinct_is_exact is False
    assert (
        conn.sqls[0].upper().startswith("SELECT COUNT(*)") and "LIMIT" not in conn.sqls[0].upper()
    )
    # every other statement scans at most the sample (or fewer rows via top-k LIMIT)
    assert all("LIMIT" in q.upper() for q in conn.sqls[1:])
    assert len(conn.sqls) == p.queries_run <= 10


def test_every_statement_goes_through_the_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = make_connector()
    calls: list[str] = []
    real = profile_mod.validate_sql

    def spy(sql, catalog, **kw):
        calls.append(sql)
        return real(sql, catalog, **kw)

    monkeypatch.setattr(profile_mod, "validate_sql", spy)
    p = profile_table(conn, "order_items")
    assert len(calls) == len(conn.sqls) == p.queries_run
    for sql in conn.sqls:  # what reached the connector is a single read-only SELECT
        parse_select_only(sql)


def test_rejected_sql_never_reaches_connector(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = make_connector()
    monkeypatch.setattr(profile_mod, "_qt", lambda n: "ghost_table")
    with pytest.raises(ProfileError, match="rejected"):
        profile_table(conn, "orders")
    assert conn.sqls == []
    # a rejected per-column statement is skipped with a note, still never executed
    monkeypatch.undo()
    monkeypatch.setattr(profile_mod, "_q", lambda n: "`no_such_column`")
    p = profile_table(conn, "orders")
    assert p.columns == [] and any("skipped" in n for n in p.notes)
    assert all("no_such_column" not in q for q in conn.sqls)


def test_unknown_table_and_case_insensitive() -> None:
    conn = make_connector()
    with pytest.raises(ProfileError, match="unknown table"):
        profile_table(conn, "nope")
    assert profile_table(conn, "ORDERS").table == "orders"


def test_suspicious_patterns() -> None:
    conn = make_connector()
    items = profile_table(conn, "order_items", today=TODAY)
    kinds = {(s.kind, s.column) for s in items.suspicions}
    assert ("typo_column_name", "product_lenght") in kinds
    typo = next(s for s in items.suspicions if s.kind == "typo_column_name")
    assert "length" in typo.detail
    orders = profile_table(conn, "orders", today=TODAY)
    assert not [
        s for s in orders.suspicions if s.kind in {"typo_column_name", "duplicate_heavy_key"}
    ]


def test_duplicate_heavy_key_constant_skew_and_dates() -> None:
    rows = [(1, "x", "2017-01-01", 7)] * 6 + [(2, "x", "9999-12-31", 7), (3, "x", "1900-01-01", 7)]
    rows += [(4 + i, "x", "2020-01-01", 7) for i in range(4)]
    conn = MultiSqliteConnector(
        {"dup": ("id INTEGER, owner_id TEXT, seen_at TEXT, const INTEGER", rows)}
    )
    p = profile_table(conn, "dup", today=TODAY)
    kinds = {(s.kind, s.column) for s in p.suspicions}
    assert ("duplicate_heavy_key", "id") in kinds  # 6 identical ids
    assert ("constant_column", "const") in kinds
    assert ("skewed_key", "owner_id") in kinds
    assert ("implausible_date_range", "seen_at") in kinds
    assert p.column("seen_at") and p.column("seen_at").date_range == (  # type: ignore[union-attr]
        "1900-01-01",
        "9999-12-31",
    )


def test_odd_column_names_are_quoted_and_flagged() -> None:
    conn = MultiSqliteConnector({"t": ('"Order Date" TEXT, qty INTEGER', [("a", 1), ("b", 2)])})
    p = profile_table(conn, "t")
    assert p.column("Order Date") is not None
    assert any(s.kind == "odd_column_name" and s.column == "Order Date" for s in p.suspicions)


def test_typo_heuristic_precision() -> None:
    sug = typo_suggestions(
        ["product_lenght", "product_description_lenght", "border", "order_id", "freight", "weight"]
    )
    assert set(sug) == {"product_lenght", "product_description_lenght"}
    assert typo_suggestions(["descripton"]) == {"descripton": [("descripton", "description")]}
    assert typo_suggestions(["shop_name", "shop_nmae"]) == {}  # short tokens are not judged


def test_max_columns_note() -> None:
    conn = make_connector()
    p = profile_table(conn, "orders", limits=ProfileLimits(max_columns=2))
    assert len(p.columns) == 2 and any("first 2 of 5" in n for n in p.notes)


def test_persistence_roundtrip_and_tamper(tmp_path: Path) -> None:
    conn = make_connector()
    store = ProfileStore(tmp_path / "catalog")
    p = profile_table(conn, "orders", today=TODAY)
    path = store.save(p)
    loaded = store.load("orders")
    assert loaded == p and json.loads(path.read_text())["format_version"] == 1
    assert store.load("customers") is None
    assert [x.table for x in store.load_all()] == ["orders"]
    body = json.loads(path.read_text())
    body["payload"]["row_count"] = 999
    path.write_text(json.dumps(body))
    with pytest.raises(CorruptProfileError, match="hash"):
        store.load("orders")
    body["format_version"] = 99
    path.write_text(json.dumps(body))
    with pytest.raises(CorruptProfileError):
        store.load("orders")
    path.write_text("not json")
    with pytest.raises(CorruptProfileError):
        store.load("orders")
    with pytest.raises(ValueError):
        store.load("../evil")


def test_hash_ignores_timestamp_but_not_content() -> None:
    conn = make_connector()
    a = profile_table(conn, "orders", today=TODAY, now=dt.datetime(2024, 1, 1, tzinfo=dt.UTC))
    b = profile_table(conn, "orders", today=TODAY, now=dt.datetime(2025, 1, 1, tzinfo=dt.UTC))
    assert a.content_hash == b.content_hash and a.created_at != b.created_at
    conn.conn.execute("PRAGMA query_only = OFF")
    conn.conn.execute("INSERT INTO orders VALUES (7, 'c1', 'shipped', 5.0, '2017-04-01')")
    assert profile_table(conn, "orders", today=TODAY).content_hash != a.content_hash


def test_staleness_detection() -> None:
    conn = make_connector()
    p = profile_table(conn, "orders", today=TODAY, now=dt.datetime(2024, 1, 1, tzinfo=dt.UTC))
    assert not is_profile_stale(conn, p).stale
    info = conn.describe_table("orders")
    old = check_freshness(p, info, max_age_s=3600, now=dt.datetime(2024, 1, 2, tzinfo=dt.UTC))
    assert old.stale and "old" in old.reasons[0]
    assert check_freshness(p, info, row_count=6).stale is False
    assert check_freshness(p, info, row_count=7).reasons == ["row count changed (6 -> 7)"]
    assert not check_freshness(p, info, row_count=7, row_tolerance=0.2).stale
    conn.conn.execute("PRAGMA query_only = OFF")
    conn.conn.execute("INSERT INTO orders VALUES (7, 'c1', 'shipped', 5.0, '2017-04-01')")
    assert is_profile_stale(conn, p).stale
    conn.conn.execute("ALTER TABLE orders ADD COLUMN note TEXT")
    fresh = is_profile_stale(conn, p, check_rows=False)
    assert fresh.stale and "schema" in fresh.reasons[0]


def test_render_is_compact_and_informative() -> None:
    conn = make_connector()
    p = profile_table(conn, "order_items", today=TODAY)
    text = render_profile_for_prompt(p)
    assert text.startswith("TABLE order_items: 7 rows (exact), 4 columns")
    assert "! typo_column_name [product_lenght]" in text
    assert "order_id (bigint)" in text and "nulls 0%" in text
    short = render_profile_for_prompt(p, max_chars=120)
    assert len(short) <= 120 and short.endswith("[TRUNCATED]")
    few = render_profile_for_prompt(p, max_columns=1)
    assert "3 more columns omitted" in few
