"""An uploaded SQLite file, queried through Spark with a join. Needs pyspark + Java."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from dataworker.datasources import DataSourceRegistry
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import SchemaIndex, SchemaLinker

pytestmark = pytest.mark.integration


def test_uploaded_sqlite_is_queryable_and_linkable(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    from dataworker.connectors.files import SparkFilesConnector

    db = tmp_path / "shop.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                             total REAL, placed TEXT);
        INSERT INTO customers VALUES (1,'Ana'),(2,'Bo');
        INSERT INTO orders VALUES (1,1,10.5,'2024-01-02'),(2,1,4.5,'2024-02-03'),
                                  (3,2,7,'2024-02-04');
        """
    )
    conn.commit()
    conn.close()

    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(db, "shop.db")
    connector = SparkFilesConnector(reg.file_sources(ds.id))
    try:
        res = connector.execute_query(
            "SELECT c.name, SUM(o.total) AS spent FROM orders o JOIN customers c "
            "ON o.customer_id = c.id GROUP BY c.name ORDER BY c.name"
        )
        assert [tuple(r) for r in res.rows] == [("Ana", 15.0), ("Bo", 7.0)]
        linker = SchemaLinker(
            SchemaIndex(reg.descriptions(ds.id), SchemaCatalog.from_connector(connector))
        )
        sl = linker.link("how much did each customer spend on orders?")
        assert {t.name.lower() for t in sl.tables} >= {"orders", "customers"}
    finally:
        connector.close()


def test_joins_are_inferred_when_no_foreign_keys_are_declared(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    from dataworker.connectors.files import SparkFilesConnector
    from dataworker.datasources.relations import infer, views

    samples = Path(__file__).resolve().parents[2] / "samples"
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(samples / "no_fk_demo.sqlite", "no_fk.sqlite")
    connector = SparkFilesConnector(reg.file_sources(ds.id))
    try:
        rel = infer(connector, reg.base_descriptions(ds.id))
    finally:
        connector.close()
    pairs = {(v.left.split(".")[0], v.right.split(".")[0]) for v in views(rel, {}) if v.used}
    assert ("ord", "cust") in pairs or ("cust", "ord") in pairs
    assert ("ord_line", "ord") in pairs or ("ord", "ord_line") in pairs
    assert ("ord_line", "prod") in pairs or ("prod", "ord_line") in pairs
