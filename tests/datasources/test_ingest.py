from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from openpyxl import Workbook

from dataworker.datasources import DataSourceRegistry, IngestError, IngestLimits
from dataworker.datasources.registry import DataSourceNotFound


def make_sqlite(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE Customers (CustomerId INTEGER PRIMARY KEY, "Full Name" TEXT);
        CREATE TABLE Orders (
            OrderId INTEGER PRIMARY KEY,
            CustomerId INTEGER REFERENCES Customers(CustomerId),
            Total REAL, Photo BLOB, Placed TEXT);
        CREATE VIEW big AS SELECT * FROM Orders WHERE Total > 5;
        INSERT INTO Customers VALUES (1, 'Ana'), (2, 'Bo');
        INSERT INTO Orders VALUES (10, 1, 9.5, x'00ff', '2024-01-02'), (11, 2, 3.0, NULL, NULL);
        CREATE TRIGGER t AFTER INSERT ON Orders BEGIN DELETE FROM Customers; END;
        """
    )
    conn.commit()
    conn.close()
    return path


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_sqlite_tables_keys_and_foreign_keys(tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(make_sqlite(tmp_path / "shop.db"), "shop.db")
    assert ds.kind == "sqlite"
    assert {t.name: t.rows for t in ds.tables} == {"customers": 2, "orders": 2}  # view not a table
    desc = reg.descriptions(ds.id)
    orders = desc.tables["orders"]
    assert orders.primary_key == ["orderid"]
    assert "photo" not in orders.columns  # BLOB dropped
    assert [(f.columns, f.ref_table, f.ref_columns) for f in orders.foreign_keys] == [
        (["customerid"], "customers", ["customerid"])
    ]
    assert "full_name" in desc.tables["customers"].columns
    src = {s.name: s for s in reg.file_sources(ds.id)}
    assert read(src["orders"].path).splitlines()[0] == "orderid,customerid,total,placed"
    assert "2024-01-02" in read(src["orders"].path)
    # the trigger never ran: the uploaded file is opened read-only and unmodified data is intact
    assert len(read(src["customers"].path).splitlines()) == 3


def test_csv_is_normalised_and_delimiter_detected(tmp_path: Path) -> None:
    f = tmp_path / "Sales 2024.csv"
    f.write_text("Order ID;Net Amount\n1;2.5\n2;3\n", encoding="utf-8-sig")
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(f, f.name)
    assert [t.name for t in ds.tables] == ["sales_2024"]
    assert ds.tables[0].columns == ["order_id", "net_amount"]
    assert read(reg.file_sources(ds.id)[0].path) == "order_id,net_amount\n1,2.5\n2,3\n"


def test_xlsx_one_table_per_sheet_uses_cached_values(tmp_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Q1 Sales"
    ws.append(["Region", "Units"])
    ws.append(["north", 3])
    ws.append(["south", 4.0])
    wb.create_sheet("Empty")
    path = tmp_path / "book.xlsx"
    wb.save(path)
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(path, "book.xlsx")
    assert [(t.name, t.rows) for t in ds.tables] == [("q1_sales", 2)]
    assert read(reg.file_sources(ds.id)[0].path) == "region,units\nnorth,3\nsouth,4\n"


def test_sql_scripts_are_rejected_without_running(tmp_path: Path) -> None:
    script = tmp_path / "dump.sql"
    script.write_text("DROP TABLE x; COPY y FROM PROGRAM 'id';")
    reg = DataSourceRegistry(tmp_path / "ds")
    with pytest.raises(IngestError) as e:
        reg.add(script, "dump.sql")
    assert e.value.code == "sql_script_rejected"
    assert reg.list() == []


def test_garbage_and_oversized_files_leave_nothing_behind(tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds", IngestLimits(max_rows_per_table=2))
    big = tmp_path / "big.csv"
    big.write_text("a\n1\n2\n3\n")
    with pytest.raises(IngestError) as e:
        reg.add(big, "big.csv")
    assert e.value.code == "too_many_rows"
    exe = tmp_path / "x.exe"
    exe.write_bytes(b"MZ\x00\x00")
    with pytest.raises(IngestError):
        reg.add(exe, "x.exe")
    assert reg.list() == []
    assert [p.name for p in (tmp_path / "ds").iterdir()] == []  # no staging dirs left


def test_registry_list_get_delete_and_id_validation(tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    a = reg.add(make_sqlite(tmp_path / "a.sqlite"), "a.sqlite")
    assert [s.id for s in reg.list()] == [a.id]
    reg.delete(a.id)
    assert reg.list() == []
    for bad in ("../x", "ds_zzzz", a.id):
        with pytest.raises(DataSourceNotFound):
            reg.get(bad)
