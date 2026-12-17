from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.datasources import DataSourceRegistry

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
EXPECTED = {
    "shop_demo.sqlite": {"customers", "products", "orders", "order_items"},
    "no_fk_demo.sqlite": {"cust", "prod", "ord", "ord_line"},
    "messy_demo.sqlite": {"tickets"},
    "sales_demo.csv": {"sales_demo"},
    "sales_demo.xlsx": {"sales", "targets"},
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_sample_ingests(tmp_path: Path, name: str) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    ds = reg.add(SAMPLES / name, name)
    assert {t.name for t in ds.tables} == EXPECTED[name]
    assert all((t.rows or 0) > 0 for t in ds.tables)


def test_declared_and_undeclared_foreign_keys(tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    declared = reg.descriptions(reg.add(SAMPLES / "shop_demo.sqlite", "a.sqlite").id)
    assert {fk.ref_table for fk in declared.tables["order_items"].foreign_keys} == {
        "orders",
        "products",
    }
    bare = reg.descriptions(reg.add(SAMPLES / "no_fk_demo.sqlite", "b.sqlite").id)
    assert all(not t.foreign_keys for t in bare.tables.values())
