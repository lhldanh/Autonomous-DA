from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.cli.datasets import connect, dataset_spec, validate
from dataworker.eval.nyc_taxi import _COLUMNS, TABLE
from dataworker.text2sql import CatalogDescriptions, SchemaIndex, SchemaLinker
from dataworker.text2sql.semantic import SemanticLayer, default_layer


def test_taxi_descriptions_document_every_prepared_column():
    d = CatalogDescriptions.nyc_taxi()
    assert d.dataset == "nyc_taxi"
    assert list(d.tables) == [TABLE]
    expected = [out for _raw, out, _t in _COLUMNS] + ["year", "month"]
    cols = d.tables[TABLE].columns
    assert list(cols) == expected
    assert all(c.description and c.type for c in cols.values())


def test_taxi_descriptions_carry_the_hints():
    t = CatalogDescriptions.nyc_taxi().tables[TABLE]
    assert "filter on year and month" in t.description.lower()
    for quirk in ("negative", "zero-distance", "outlier"):
        assert quirk in t.description.lower()
    assert "credit card" in t.columns["payment_type"].description
    assert "JFK" in t.columns["rate_code_id"].description
    assert "USD" in t.columns["fare_amount"].description
    assert "miles" in t.columns["trip_distance"].description


def test_taxi_schema_links_offline():
    index = SchemaIndex(CatalogDescriptions.nyc_taxi())
    schema = SchemaLinker(index).link("What is the average tip by payment type in June?")
    assert schema.table_names == [TABLE]


def test_taxi_semantic_layer():
    layer = SemanticLayer.nyc_taxi()
    assert layer.get("revenue").expression == "SUM(total_amount)"
    tip = layer.get("tip_rate")
    assert "payment_type = 1" in tip.filters
    assert "tip_amount" in tip.expression and "fare_amount" in tip.expression
    assert all(m.tables == [TABLE] for m in layer.metrics.values())
    assert not layer.ambiguous


def test_olist_is_unchanged():
    spec = dataset_spec("olist")
    assert spec.workspace_id == "olist"
    assert spec.scan_budget_bytes is None
    assert spec.semantic() is default_layer()
    assert spec.fewshot() is not None
    assert "Olist" in spec.describe
    assert set(spec.descriptions().tables) == set(CatalogDescriptions.olist().tables)
    assert "customers" in spec.descriptions().tables


def test_taxi_spec():
    spec = dataset_spec("nyc_taxi", Path("/x/trips"))
    assert spec.workspace_id == "nyc_taxi"
    assert "/x/trips" in spec.describe
    assert spec.scan_budget_bytes == 8 * 1024**3
    assert spec.fewshot() is None
    assert spec.descriptions().dataset == "nyc_taxi"


def test_unknown_dataset():
    with pytest.raises(ValueError, match="unknown dataset"):
        validate("nope")


def test_taxi_connect_needs_the_table(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="--data-root"):
        connect(dataset_spec("nyc_taxi", tmp_path), tmp_path)


def test_taxi_connect_builds_the_files_connector(tmp_path: Path, monkeypatch):
    import dataworker.eval.nyc_taxi as nt

    part = tmp_path / "year=2023" / "month=01"
    part.mkdir(parents=True)
    (part / "part-0.parquet").write_bytes(b"")
    seen: list[Path] = []
    monkeypatch.setattr(nt, "build_connector", lambda root: seen.append(root) or "conn")
    assert connect(dataset_spec("nyc_taxi", tmp_path), tmp_path) == "conn"
    assert seen == [tmp_path]
