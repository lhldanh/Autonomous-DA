from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg import conninfo

from dataworker.catalog import olist_loader as loader
from dataworker.catalog.olist_validation import (
    CountMismatch,
    count_csv_records,
    load_expected_counts,
    validate_row_counts,
    write_expected_counts,
)
from tests.catalog.olist_fixture import EXPECTED_COUNTS, FILES, write_fixture


def test_validate_ok() -> None:
    assert validate_row_counts({"a": 1, "b": 2}, {"a": 1, "b": 2}) == []


def test_validate_reports_every_mismatch() -> None:
    bad = validate_row_counts({"a": 1, "c": 5}, {"a": 2, "b": 3})
    assert bad == [
        CountMismatch("a", expected=2, actual=1),
        CountMismatch("b", expected=3, actual=None),
        CountMismatch("c", expected=None, actual=5),
    ]
    assert "expected 2 rows, loaded 1" in str(bad[0])


def test_count_csv_records_handles_quoted_newlines(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    reviews = tmp_path / "olist_order_reviews_dataset.csv"
    assert len(reviews.read_text().splitlines()) == 4
    assert count_csv_records(reviews) == 2


def test_csv_row_counts_match_fixture(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    assert loader.csv_row_counts(tmp_path) == EXPECTED_COUNTS


def test_expected_counts_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "counts.json"
    write_expected_counts(path, EXPECTED_COUNTS)
    assert load_expected_counts(path) == EXPECTED_COUNTS


def test_missing_files_listed(tmp_path: Path) -> None:
    assert len(loader.missing_files(tmp_path)) == 9
    write_fixture(tmp_path)
    assert loader.missing_files(tmp_path) == []


def test_main_without_data_exits_2(tmp_path: Path) -> None:
    assert loader.main(["--data-dir", str(tmp_path)]) == 2


def test_main_write_expected_needs_no_database(tmp_path: Path) -> None:
    data = write_fixture(tmp_path / "data")
    out = tmp_path / "expected.json"
    assert loader.main(["--data-dir", str(data), "--write-expected", str(out)]) == 0
    assert load_expected_counts(out) == EXPECTED_COUNTS


def test_dsn_normalisation() -> None:
    assert loader.to_libpq_dsn("postgresql+psycopg://u:p@h/d") == "postgresql://u:p@h/d"


def test_schema_sql_covers_all_tables_with_keys() -> None:
    sql = loader.SCHEMA_SQL.read_text()
    for table in loader.TABLE_NAMES:
        assert re.search(rf"CREATE TABLE IF NOT EXISTS olist\.{table}\b", sql), table
    assert sql.count("PRIMARY KEY") >= 8
    assert "REFERENCES olist.orders" in sql and "timestamp" in sql and "numeric(12, 2)" in sql


def test_fixture_covers_every_table() -> None:
    assert {f for _, f in loader.TABLES} == set(FILES)


# --- integration: needs Postgres (Compose) -------------------------------------------------


def _admin_dsn() -> str:
    from dataworker.config import get_settings

    return os.environ.get("TEST_ADMIN_DSN") or loader.to_libpq_dsn(get_settings().database_url)


@pytest.fixture
def scratch_dsn():
    """A throwaway database so the real olist schema is never touched."""
    admin = _admin_dsn()
    name = f"olist_test_{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{name}"')  # type: ignore[arg-type]
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres not reachable: {exc}")
    base = conninfo.make_conninfo(admin, dbname=name)
    try:
        yield base
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')  # type: ignore[arg-type]


@pytest.mark.integration
def test_load_is_typed_idempotent_and_validated(scratch_dsn: str, tmp_path: Path) -> None:
    data = write_fixture(tmp_path)
    first = loader.load_olist(scratch_dsn, data, expected=EXPECTED_COUNTS)
    second = loader.load_olist(scratch_dsn, data, expected=EXPECTED_COUNTS)  # reload, no dupes
    assert first == second == EXPECTED_COUNTS
    with psycopg.connect(scratch_dsn) as conn:
        row = conn.execute(
            "SELECT pg_typeof(order_purchase_timestamp)::text FROM olist.orders LIMIT 1"
        ).fetchone()
        assert row == ("timestamp without time zone",)
        row = conn.execute("SELECT sum(price) FROM olist.order_items").fetchone()
        assert row is not None and str(row[0]) == "40.49"
        row = conn.execute(
            "SELECT review_comment_message FROM olist.order_reviews WHERE order_id='o1'"
        ).fetchone()
        assert row == ("great\nproduct",)


@pytest.mark.integration
def test_count_mismatch_rolls_back(scratch_dsn: str, tmp_path: Path) -> None:
    data = write_fixture(tmp_path)
    loader.load_olist(scratch_dsn, data, expected=EXPECTED_COUNTS)
    wrong = {**EXPECTED_COUNTS, "orders": 99}
    with pytest.raises(loader.RowCountError, match="orders: expected 99"):
        loader.load_olist(scratch_dsn, data, expected=wrong)
    with psycopg.connect(scratch_dsn) as conn:
        assert loader.table_row_counts(conn) == EXPECTED_COUNTS  # previous data intact
