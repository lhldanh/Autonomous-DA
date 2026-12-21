from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataworker.eval import nyc_taxi
from dataworker.eval.tasks import load_tasks


def _raw_month(path: Path, year: int, month: int, *, stray: bool, mixed_case: bool) -> None:
    ts = [dt.datetime(year, month, 3, 8, 0), dt.datetime(year, month, 9, 18, 30)]
    if stray:
        ts.append(dt.datetime(year - 1, 12, 31, 23, 0))  # the TLC files hold a few of these
    n = len(ts)
    names = ["VendorID", "tpep_pickup_datetime", "total_amount", "PULocationID"]
    if mixed_case:
        names[-1] = "pulocationid"
    table = pa.table(
        {
            names[0]: pa.array([1] * n, pa.int64()),  # int64 here, int32 in the output schema
            names[1]: pa.array(ts, pa.timestamp("us")),
            names[2]: pa.array([10.5] * n, pa.float64()),
            names[3]: pa.array([132] * n, pa.int64()),
        }
    )
    pq.write_table(table, path / f"yellow_tripdata_{year}-{month:02d}.parquet")


def test_prepare_partitions_and_normalises(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    _raw_month(raw, 2023, 1, stray=True, mixed_case=False)
    _raw_month(raw, 2023, 2, stray=False, mixed_case=True)
    (raw / "notes.txt").write_text("ignored")

    report = nyc_taxi.prepare(raw, out)

    assert (report.files, report.rows_kept, report.rows_dropped) == (2, 4, 1)
    assert sorted(p.parent.name for p in out.rglob("*.parquet")) == ["month=01", "month=02"]
    t = pq.read_table(out / "year=2023" / "month=01" / "part-0.parquet")
    assert t.schema.field("vendor_id").type == pa.int32()
    assert t.schema.field("pu_location_id").type == pa.int32()
    assert t.schema.field("airport_fee").type == pa.float64()  # absent in the raw file
    assert t.column("airport_fee").null_count == t.num_rows


def test_prepare_without_inputs_fails(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        nyc_taxi.prepare(tmp_path, tmp_path / "out")


def test_taxi_tasks_are_valid_and_answered() -> None:
    tasks = load_tasks(nyc_taxi.TASKS_DIR)
    assert len(tasks) == 7
    assert {t.dataset.name for t in tasks} == {"nyc_taxi"}
    assert all("trips" in t.reference_sql for t in tasks)


def test_decimal_answers_are_json_safe() -> None:
    from decimal import Decimal

    assert nyc_taxi._jsonable(Decimal("0.123456789")) == 0.123457


@pytest.mark.integration
def test_spark_prunes_partitions_and_measures_scan(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for m in (1, 2, 3):
        _raw_month(raw, 2023, m, stray=False, mixed_case=False)
    nyc_taxi.prepare(raw, out)

    report = nyc_taxi.pruning_report(out, month=2)
    assert report["pruned"] and "month" in report["partition_filters"]

    conn = nyc_taxi._connector(out)
    conn._ensure_ready()
    spark = conn.spark
    previous = spark.conf.get("spark.sql.adaptive.enabled")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        one = spark.sql("SELECT COUNT(*) FROM trips WHERE year = 2023 AND month = 2")
        one.collect()
        all_ = spark.sql("SELECT COUNT(*) FROM trips")
        all_.collect()
        assert nyc_taxi._scan_metrics(one)["files_read"] == 1
        assert nyc_taxi._scan_metrics(all_)["files_read"] == 3
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", previous)


@pytest.mark.integration
def test_scale_curve_reads_more_files_as_months_grow(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for m in (1, 2, 3):
        _raw_month(raw, 2023, m, stray=False, mixed_case=False)
    nyc_taxi.prepare(raw, out)

    rows = nyc_taxi.scale_curve(out, months=(1, 3))

    by_months = {m: [r for r in rows if r["months"] == m] for m in (1, 3)}
    assert {r["files_read"] for r in by_months[1]} == {1}
    assert {r["files_read"] for r in by_months[3]} == {3}
    assert by_months[3][0]["rows"] == 3 * by_months[1][0]["rows"]
