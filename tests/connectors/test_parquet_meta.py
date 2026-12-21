"""Scale from Parquet footers (ADA-164) on small synthetic files; no Spark, no data scan."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataworker.connectors import ConnectorError, ErrorKind, ScaleStatsProvider
from dataworker.connectors.files import FileSource, SparkFilesConnector
from dataworker.connectors.parquet_meta import read_table_scale


def _write(path: Path, ids: range, *, row_group_size: int | None = None, stats: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": list(ids),
            "amount": [float(i) / 2 for i in ids],
            "day": [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in ids],
            "note": [None if i % 2 else f"n{i}" for i in ids],
            "tags": [[i] for i in ids],
        }
    )
    pq.write_table(table, path, row_group_size=row_group_size, write_statistics=stats)


def test_row_count_size_and_minmax_across_files_and_row_groups(tmp_path: Path) -> None:
    _write(tmp_path / "a.parquet", range(0, 10), row_group_size=4)
    _write(tmp_path / "b.parquet", range(10, 30))
    files = sorted(tmp_path.glob("*.parquet"))
    scale = read_table_scale("t", files)
    assert scale.row_count == 30 and scale.exact
    assert scale.file_count == 2
    assert scale.size_bytes == sum(f.stat().st_size for f in files)
    assert scale.row_group_count == 3 + 1
    cols = {c.name: c for c in scale.columns}
    assert (cols["id"].min, cols["id"].max) == (0, 29)
    assert (cols["amount"].min, cols["amount"].max) == (0.0, 14.5)
    assert (cols["day"].min, cols["day"].max) == ("2024-01-01", "2024-01-30")  # JSON-safe
    assert cols["id"].has_stats and cols["id"].null_count == 0
    assert cols["note"].null_count == 15
    assert "tags" not in cols and not any("." in n for n in cols)  # nested leaves are skipped


def test_missing_statistics_are_reported_not_invented(tmp_path: Path) -> None:
    _write(tmp_path / "a.parquet", range(5), stats=False)
    scale = read_table_scale("t", [tmp_path / "a.parquet"])
    col = {c.name: c for c in scale.columns}["id"]
    assert scale.row_count == 5  # the row count never depends on column statistics
    assert not col.has_stats and col.min is None and col.max is None


def test_many_files_are_extrapolated_from_a_prefix(tmp_path: Path) -> None:
    for i in range(6):
        _write(tmp_path / f"p{i}.parquet", range(10))
    scale = read_table_scale("t", sorted(tmp_path.glob("*.parquet")), max_files=2)
    assert not scale.exact and scale.file_count == 6
    assert scale.row_count == pytest.approx(60, abs=2)
    assert all(c.null_count is None for c in scale.columns)  # exact counts only when all read


def test_only_footers_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path / "a.parquet", range(10))
    called: list[str] = []
    monkeypatch.setattr(
        pq.ParquetFile, "read_row_group", lambda self, *a, **k: called.append("rg") or None
    )
    monkeypatch.setattr(pq.ParquetFile, "read", lambda self, *a, **k: called.append("read"))
    read_table_scale("t", [tmp_path / "a.parquet"])
    assert called == []


def _connector(path: Path, fmt: str = "parquet") -> SparkFilesConnector:
    # Constructing the connector never starts Spark; table_scale uses no Spark either.
    return SparkFilesConnector([FileSource(name="t", path=path, format=fmt)])  # type: ignore[arg-type]


def test_connector_table_scale_for_a_partitioned_root(tmp_path: Path) -> None:
    root = tmp_path / "t"
    _write(root / "year=2023" / "a.parquet", range(10))
    _write(root / "year=2024" / "b.parquet", range(20))
    conn = _connector(root)
    assert isinstance(conn, ScaleStatsProvider)
    scale = conn.table_scale("t")
    assert scale.row_count == 30 and scale.file_count == 2
    assert scale.partition_columns == ["year"]


def test_connector_csv_has_size_but_no_row_count(tmp_path: Path) -> None:
    csv = tmp_path / "t.csv"
    csv.write_text("a,b\n1,2\n3,4\n")
    scale = _connector(csv, "csv").table_scale("t")
    assert scale.row_count is None and scale.file_count == 1 and scale.size_bytes > 0
    assert scale.columns == []


def test_connector_errors_are_typed(tmp_path: Path) -> None:
    conn = _connector(tmp_path / "missing")
    with pytest.raises(ConnectorError) as e1:
        conn.table_scale("nope")
    assert e1.value.kind is ErrorKind.NOT_FOUND
    with pytest.raises(ConnectorError) as e2:
        conn.table_scale("t")
    assert e2.value.kind is ErrorKind.SOURCE_UNAVAILABLE
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not parquet")
    with pytest.raises(ConnectorError) as e3:
        _connector(bad).table_scale("t")
    assert e3.value.kind is ErrorKind.SOURCE_UNAVAILABLE


def test_data_fingerprint_changes_with_the_files(tmp_path: Path) -> None:
    root = tmp_path / "t"
    _write(root / "a.parquet", range(10))
    conn = _connector(root)
    first = conn.data_fingerprint()
    assert conn.data_fingerprint() == first  # stable while nothing changes
    _write(root / "b.parquet", range(5))  # a file is added
    added = conn.data_fingerprint()
    assert added != first
    _write(root / "a.parquet", range(11))  # a file is rewritten
    assert conn.data_fingerprint() != added
