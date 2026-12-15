"""Load the Olist CSVs into PostgreSQL schema ``olist`` with COPY.

    python -m dataworker.catalog.olist_loader --data-dir data/olist

Idempotent: the schema SQL uses IF NOT EXISTS, and every run truncates all Olist tables and
reloads them in a single transaction (a failed load leaves the previous data intact).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import psycopg
from psycopg import sql

from dataworker.catalog.olist_validation import (
    CountMismatch,
    count_csv_records,
    load_expected_counts,
    validate_row_counts,
    write_expected_counts,
)

SCHEMA = "olist"
DEFAULT_DATA_DIR = Path("data/olist")
SCHEMA_SQL = Path(__file__).resolve().parents[2] / "infra" / "sql" / "01_olist_schema.sql"

# (table, csv file) in foreign-key dependency order (parents first).
TABLES: tuple[tuple[str, str], ...] = (
    ("customers", "olist_customers_dataset.csv"),
    ("sellers", "olist_sellers_dataset.csv"),
    ("geolocation", "olist_geolocation_dataset.csv"),
    ("product_category_translation", "product_category_name_translation.csv"),
    ("products", "olist_products_dataset.csv"),
    ("orders", "olist_orders_dataset.csv"),
    ("order_items", "olist_order_items_dataset.csv"),
    ("order_payments", "olist_order_payments_dataset.csv"),
    ("order_reviews", "olist_order_reviews_dataset.csv"),
)
TABLE_NAMES = tuple(t for t, _ in TABLES)


def to_libpq_dsn(url: str) -> str:
    """Strip the SQLAlchemy driver suffix so psycopg/libpq accepts the URL."""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def missing_files(data_dir: Path) -> list[Path]:
    return [data_dir / f for _, f in TABLES if not (data_dir / f).is_file()]


def csv_row_counts(data_dir: Path) -> dict[str, int]:
    return {table: count_csv_records(data_dir / fname) for table, fname in TABLES}


def _ident(table: str) -> sql.Identifier:
    return sql.Identifier(SCHEMA, table)


def table_row_counts(conn: psycopg.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in TABLE_NAMES:
        query = sql.SQL("SELECT count(*) FROM {}").format(_ident(table))
        row = conn.execute(query).fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts


def apply_schema(conn: psycopg.Connection, schema_sql: Path = SCHEMA_SQL) -> None:
    conn.execute(sql.SQL(schema_sql.read_text(encoding="utf-8")))  # type: ignore[arg-type]


def _header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        line = fh.readline()
    return [c.strip().strip('"') for c in line.strip().split(",")]


def load_tables(conn: psycopg.Connection, data_dir: Path) -> None:
    """Truncate and reload every table. Caller owns the transaction."""
    names = sql.SQL(", ").join(_ident(t) for t in TABLE_NAMES)
    conn.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY").format(names))
    for table, fname in TABLES:
        path = data_dir / fname
        cols = sql.SQL(", ").join(sql.Identifier(c) for c in _header(path))
        stmt = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv, HEADER true)").format(
            _ident(table), cols
        )
        with conn.cursor() as cur, cur.copy(stmt) as copy, path.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                copy.write(chunk)


class RowCountError(RuntimeError):
    def __init__(self, mismatches: Sequence[CountMismatch]) -> None:
        super().__init__("; ".join(str(m) for m in mismatches))
        self.mismatches = list(mismatches)


def load_olist(
    dsn: str,
    data_dir: Path,
    schema_sql: Path = SCHEMA_SQL,
    expected: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Create schema if needed, reload all tables atomically, return loaded row counts.

    With ``expected`` given, a count mismatch raises RowCountError and rolls the load back."""
    absent = missing_files(data_dir)
    if absent:
        raise FileNotFoundError("missing Olist CSV files: " + ", ".join(str(p) for p in absent))
    with psycopg.connect(dsn) as conn:  # commits on clean exit, rolls back on error
        apply_schema(conn, schema_sql)
        load_tables(conn, data_dir)
        counts = table_row_counts(conn)
        if expected is not None and (bad := validate_row_counts(counts, expected)):
            raise RowCountError(bad)
        return counts


def report(actual: Mapping[str, int], expected: Mapping[str, int]) -> int:
    mismatches = validate_row_counts(actual, expected)
    for table in TABLE_NAMES:
        print(f"{table:32s} {actual.get(table, '-'):>10}")
    if mismatches:
        print("ROW COUNT MISMATCH", file=sys.stderr)
        for m in mismatches:
            print(f"  {m}", file=sys.stderr)
        return 1
    print("row counts OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dataworker.catalog.olist_loader", description=__doc__
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--dsn", help="libpq URL; default: DATABASE_URL / settings")
    p.add_argument(
        "--expected-counts",
        type=Path,
        help="JSON {table: rows}; default: count records in the CSV files themselves",
    )
    p.add_argument(
        "--write-expected",
        type=Path,
        metavar="PATH",
        help="write per-table CSV record counts to PATH and exit (no database needed)",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="do not load; compare current table counts to expected counts",
    )
    p.add_argument("--skip-validation", action="store_true", help="load without validating")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    absent = missing_files(args.data_dir)
    needs_csv = args.write_expected or not args.expected_counts or not args.validate_only
    if absent and needs_csv:
        print(
            f"Olist CSVs not found in {args.data_dir} (missing {len(absent)}). "
            "See docs/olist.md for how to download them.",
            file=sys.stderr,
        )
        return 2
    if args.write_expected:
        write_expected_counts(args.write_expected, csv_row_counts(args.data_dir))
        print(f"wrote {args.write_expected}")
        return 0

    if args.dsn:
        dsn = args.dsn
    else:
        from dataworker.config import get_settings

        dsn = to_libpq_dsn(get_settings().database_url)
    expected = (
        load_expected_counts(args.expected_counts)
        if args.expected_counts
        else csv_row_counts(args.data_dir)
    )
    if args.validate_only:
        with psycopg.connect(dsn) as conn:
            return report(table_row_counts(conn), expected)
    try:
        actual = load_olist(dsn, args.data_dir, expected=None if args.skip_validation else expected)
    except RowCountError as err:
        print("ROW COUNT MISMATCH (load rolled back)", file=sys.stderr)
        for m in err.mismatches:
            print(f"  {m}", file=sys.stderr)
        return 1
    return report(actual, actual)


if __name__ == "__main__":
    sys.exit(main())
