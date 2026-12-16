"""Turn an uploaded data file into plain CSV tables plus a generated schema description.

Only *data* is accepted: a SQLite database file, a CSV file or an Excel workbook. SQL scripts are
refused outright, and nothing in an uploaded file is ever executed: a SQLite file is opened
read-only and immutable, an authorizer allows only ``SELECT`` reads of tables plus the two
schema pragmas, views and triggers are ignored, and Excel formulas are read as their cached
values. Output is one CSV per table, which the Spark file connector registers as read-only views.
"""

from __future__ import annotations

import csv
import datetime as dt
import re
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dataworker.datasources.models import TableMeta
from dataworker.text2sql.linking import (
    CatalogDescriptions,
    ColumnDesc,
    ForeignKeyDesc,
    TableDesc,
)

SQLITE_MAGIC = b"SQLite format 3\x00"
ZIP_MAGIC = b"PK\x03\x04"
_IDENT = re.compile(r"[^0-9a-zA-Z_]+")
_CSV_DELIMITERS = ",;\t|"


class IngestError(Exception):
    """The upload cannot be used; ``code`` is stable, ``args[0]`` is for the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class IngestLimits:
    max_tables: int = 100
    max_rows_per_table: int = 2_000_000
    max_columns: int = 500


class IngestResult(BaseModel):
    kind: str
    tables: list[TableMeta]
    descriptions: CatalogDescriptions


def ident(raw: str, used: set[str], *, fallback: str) -> str:
    """A lower-case SQL-safe identifier, unique within ``used`` (which it is added to)."""
    base = _IDENT.sub("_", raw.strip().lower()).strip("_") or fallback
    if base[0].isdigit():
        base = f"{fallback}_{base}"
    name, n = base[:60], 2
    while name in used:
        name = f"{base[:56]}_{n}"
        n += 1
    used.add(name)
    return name


def detect_kind(path: Path, original_name: str) -> str:
    suffix = Path(original_name).suffix.lower()
    if suffix in {".sql", ".dump"}:
        raise IngestError(
            "sql_script_rejected",
            "SQL scripts are not accepted because they would run code. "
            "Upload a .sqlite/.db file, a CSV or an Excel workbook instead.",
        )
    with path.open("rb") as fh:
        head = fh.read(16)
    if head.startswith(SQLITE_MAGIC):
        return "sqlite"
    if head.startswith(ZIP_MAGIC):
        if suffix == ".xlsx":
            return "xlsx"
        raise IngestError("unsupported_file", "only .xlsx workbooks are supported")
    if suffix in {".csv", ".tsv", ".txt"}:
        return "csv"
    raise IngestError("unsupported_file", "supported files: .sqlite/.db, .csv/.tsv and .xlsx")


def ingest_file(
    src: Path, original_name: str, dest: Path, limits: IngestLimits | None = None
) -> IngestResult:
    """Write ``dest/<table>.csv`` for every table of ``src`` and describe the schema."""
    limits = limits or IngestLimits()
    kind = detect_kind(src, original_name)
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "sqlite":
        tables, desc = _ingest_sqlite(src, dest, limits)
    elif kind == "xlsx":
        tables, desc = _ingest_xlsx(src, dest, limits)
    else:
        stem = Path(original_name).stem
        tables, desc = _ingest_csv(src, stem, dest, limits)
    if not tables:
        raise IngestError("no_tables", "the file contains no tables with data")
    return IngestResult(kind=kind, tables=tables, descriptions=desc)


# --- shared writer -----------------------------------------------------------------------------


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


def _write_table(
    path: Path, header: list[str], rows: Iterable[Iterable[Any]], limits: IngestLimits, label: str
) -> int:
    n = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in rows:
            n += 1
            if n > limits.max_rows_per_table:
                raise IngestError(
                    "too_many_rows",
                    f"table {label!r} has more than {limits.max_rows_per_table:,} rows",
                )
            w.writerow([_clean(v) for v in row])
    return n


def _unique_columns(raw: Iterable[Any], limits: IngestLimits) -> list[str]:
    used: set[str] = set()
    cols = [ident(str(c or ""), used, fallback="col") for c in raw]
    if len(cols) > limits.max_columns:
        raise IngestError("too_many_columns", f"more than {limits.max_columns} columns")
    return cols


# --- SQLite ------------------------------------------------------------------------------------

_ALLOWED_PRAGMAS = {"table_info", "foreign_key_list"}


def _authorizer(
    action: int, arg1: str | None, arg2: str | None, db: str | None, src: str | None
) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() != "load_extension":
        return sqlite3.SQLITE_OK  # built-in scalar/aggregate functions (count, ...)
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _ALLOWED_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _qi(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _open_sqlite(path: Path) -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        conn.set_authorizer(_authorizer)
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as exc:
        raise IngestError("bad_sqlite", f"not a readable SQLite database: {exc}") from exc
    return conn


def _ingest_sqlite(
    src: Path, dest: Path, limits: IngestLimits
) -> tuple[list[TableMeta], CatalogDescriptions]:
    conn = _open_sqlite(src)
    try:
        raw_tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        if len(raw_tables) > limits.max_tables:
            raise IngestError("too_many_tables", f"more than {limits.max_tables} tables")
        used: set[str] = set()
        names = {t: ident(t, used, fallback="table") for t in raw_tables}
        metas: list[TableMeta] = []
        descs: dict[str, TableDesc] = {}
        fks: dict[str, list[tuple[list[str], str, list[str]]]] = {}
        colmaps: dict[str, dict[str, str]] = {}
        for raw in raw_tables:
            info = conn.execute(f"PRAGMA table_info({_qi(raw)})").fetchall()
            # cid, name, type, notnull, dflt, pk ; BLOB columns are not exported
            keep = [r for r in info if "BLOB" not in (r[2] or "").upper()]
            cols = _unique_columns((r[1] for r in keep), limits)
            colmaps[raw] = {r[1]: c for r, c in zip(keep, cols, strict=True)}
            select = ", ".join(_qi(r[1]) for r in keep)
            if not keep:
                continue
            cur = conn.execute(f"SELECT {select} FROM {_qi(raw)}")
            n = _write_table(dest / f"{names[raw]}.csv", cols, _iter(cur), limits, raw)
            metas.append(TableMeta(name=names[raw], rows=n, columns=cols))
            pk = [r[1] for r in sorted((r for r in keep if r[5]), key=lambda r: r[5])]
            descs[names[raw]] = TableDesc(
                primary_key=[colmaps[raw][c] for c in pk],
                columns={
                    c: ColumnDesc(type=(r[2] or "").lower())
                    for r, c in zip(keep, cols, strict=True)
                },
            )
            fk_rows = conn.execute(f"PRAGMA foreign_key_list({_qi(raw)})").fetchall()
            groups: dict[int, list[Any]] = {}
            for fk in fk_rows:  # id, seq, table, from, to, ...
                groups.setdefault(fk[0], []).append(fk)
            fks[raw] = [
                ([g[3] for g in grp], grp[0][2], [g[4] for g in grp]) for grp in groups.values()
            ]
        for raw, items in fks.items():
            out = []
            for frm, ref, to in items:
                if (
                    ref not in names
                    or names[ref] not in descs
                    or not all(c in colmaps[raw] for c in frm)
                ):
                    continue
                ref_cols = [colmaps[ref].get(c) for c in to if c]
                if len(ref_cols) != len(frm) or None in ref_cols:
                    pk = descs[names[ref]].primary_key  # FK without target columns: the PK
                    ref_cols = list(pk)
                if len(ref_cols) != len(frm):
                    continue
                out.append(
                    ForeignKeyDesc(
                        columns=[colmaps[raw][c] for c in frm],
                        ref_table=names[ref],
                        ref_columns=[c for c in ref_cols if c],
                    )
                )
            if names[raw] in descs:
                descs[names[raw]].foreign_keys = out
    finally:
        conn.close()
    return metas, CatalogDescriptions(dataset="uploaded sqlite database", tables=descs)


def _iter(cur: sqlite3.Cursor) -> Iterator[tuple[Any, ...]]:
    while batch := cur.fetchmany(5000):
        yield from batch


# --- CSV ---------------------------------------------------------------------------------------


def _ingest_csv(
    src: Path, stem: str, dest: Path, limits: IngestLimits
) -> tuple[list[TableMeta], CatalogDescriptions]:
    name = ident(stem, set(), fallback="table")
    with src.open("r", newline="", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(8192)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=_CSV_DELIMITERS)
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(fh, dialect)
        try:
            header = next(reader)
        except StopIteration:
            raise IngestError("empty_file", "the CSV file is empty") from None
        cols = _unique_columns(header, limits)
        rows = ([*r[: len(cols)], *[""] * (len(cols) - len(r))] for r in reader)
        n = _write_table(dest / f"{name}.csv", cols, rows, limits, name)
    desc = CatalogDescriptions(
        dataset="uploaded csv", tables={name: TableDesc(columns={c: ColumnDesc() for c in cols})}
    )
    return [TableMeta(name=name, rows=n, columns=cols)], desc


# --- Excel -------------------------------------------------------------------------------------


def _ingest_xlsx(
    src: Path, dest: Path, limits: IngestLimits
) -> tuple[list[TableMeta], CatalogDescriptions]:
    from openpyxl import load_workbook  # cached values only: formulas are never evaluated

    try:
        wb = load_workbook(src, read_only=True, data_only=True)
    except Exception as exc:
        raise IngestError("bad_xlsx", f"not a readable .xlsx workbook: {exc}") from exc
    used: set[str] = set()
    metas: list[TableMeta] = []
    descs: dict[str, TableDesc] = {}
    try:
        if len(wb.sheetnames) > limits.max_tables:
            raise IngestError("too_many_tables", f"more than {limits.max_tables} sheets")
        for sheet in wb.worksheets:
            rows = sheet.iter_rows(values_only=True)
            header = next(rows, None)
            if header is None or not any(c not in (None, "") for c in header):
                continue
            width = max((i for i, c in enumerate(header) if c not in (None, "")), default=-1) + 1
            cols = _unique_columns(header[:width], limits)
            name = ident(sheet.title, used, fallback="sheet")
            body = (
                tuple(r[:width]) + (None,) * (width - len(r[:width]))
                for r in rows
                if any(c not in (None, "") for c in r)
            )
            n = _write_table(dest / f"{name}.csv", cols, body, limits, sheet.title)
            metas.append(TableMeta(name=name, rows=n, columns=cols))
            descs[name] = TableDesc(columns={c: ColumnDesc() for c in cols})
    finally:
        wb.close()
    return metas, CatalogDescriptions(dataset="uploaded workbook", tables=descs)
