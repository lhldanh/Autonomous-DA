"""NYC Yellow Taxi as a big-data benchmark source (ADA-159..162, ADA-173).

  python -m dataworker.eval.nyc_taxi prepare --raw data/nyc_taxi/raw --out data/nyc_taxi/trips
  python -m dataworker.eval.nyc_taxi check   --root data/nyc_taxi/trips      # partition pruning
  python -m dataworker.eval.nyc_taxi fill    --root data/nyc_taxi/trips      # expected answers
  python -m dataworker.eval.nyc_taxi measure --root data/nyc_taxi/trips      # scan/latency/RAM

``prepare`` turns the monthly TLC files (``yellow_tripdata_YYYY-MM.parquet``) into one table laid
out as ``year=YYYY/month=MM/part-0.parquet`` with a fixed, snake_case schema (the raw files drift
between months). Rows whose pickup time falls outside the file's month are dropped (the TLC files
contain a few stray dates) and the count is reported. The raw data stays untouched; the output
lives under ``data/`` which is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dataworker.eval.tasks import REPO_ROOT

TASKS_DIR = REPO_ROOT / "benchmarks" / "nyc_taxi" / "tasks"
TABLE = "trips"
_RAW_NAME = re.compile(r"^yellow_tripdata_(\d{4})-(\d{2})\.parquet$")

# raw column (lower-cased) -> (output name, arrow type name)
_COLUMNS: list[tuple[str, str, str]] = [
    ("vendorid", "vendor_id", "int32"),
    ("tpep_pickup_datetime", "pickup_at", "timestamp[us]"),
    ("tpep_dropoff_datetime", "dropoff_at", "timestamp[us]"),
    ("passenger_count", "passenger_count", "int32"),
    ("trip_distance", "trip_distance", "float64"),
    ("ratecodeid", "rate_code_id", "int32"),
    ("store_and_fwd_flag", "store_and_fwd_flag", "string"),
    ("pulocationid", "pu_location_id", "int32"),
    ("dolocationid", "do_location_id", "int32"),
    ("payment_type", "payment_type", "int32"),
    ("fare_amount", "fare_amount", "float64"),
    ("extra", "extra", "float64"),
    ("mta_tax", "mta_tax", "float64"),
    ("tip_amount", "tip_amount", "float64"),
    ("tolls_amount", "tolls_amount", "float64"),
    ("improvement_surcharge", "improvement_surcharge", "float64"),
    ("total_amount", "total_amount", "float64"),
    ("congestion_surcharge", "congestion_surcharge", "float64"),
    ("airport_fee", "airport_fee", "float64"),
]


@dataclass(frozen=True)
class PrepareReport:
    files: int
    rows_kept: int
    rows_dropped: int
    bytes_raw: int
    bytes_out: int


def prepare(raw_dir: Path, out_dir: Path) -> PrepareReport:
    """Rewrite monthly TLC files as a year/month partitioned table with a stable schema."""
    import pyarrow as pa
    import pyarrow.compute as _pc
    import pyarrow.parquet as pq

    pc: Any = _pc  # compute kernels are registered dynamically; pyright cannot see them

    sources = sorted(p for p in raw_dir.iterdir() if _RAW_NAME.match(p.name))
    if not sources:
        raise SystemExit(f"no yellow_tripdata_YYYY-MM.parquet files in {raw_dir}")
    kept = dropped = raw_bytes = 0
    for src in sources:
        m = _RAW_NAME.match(src.name)
        assert m
        year, month = int(m.group(1)), int(m.group(2))
        table = pq.read_table(src)
        lower = {name.lower(): name for name in table.column_names}
        cols, names = [], []
        for raw, out, typ in _COLUMNS:
            if raw in lower:
                col = table.column(lower[raw])
                col = pc.cast(col, pa.type_for_alias(typ), safe=False)
            else:  # column absent in older months
                col = pa.nulls(table.num_rows, pa.type_for_alias(typ))
            cols.append(col)
            names.append(out)
        out_table = pa.table(cols, names=names)
        pickup = out_table.column("pickup_at")
        in_month = pc.and_(
            pc.equal(pc.year(pickup), year),
            pc.equal(pc.month(pickup), month),
        )
        filtered = out_table.filter(in_month)
        kept += filtered.num_rows
        dropped += out_table.num_rows - filtered.num_rows
        raw_bytes += src.stat().st_size
        part = out_dir / f"year={year}" / f"month={month:02d}"
        part.mkdir(parents=True, exist_ok=True)
        pq.write_table(filtered, part / "part-0.parquet", compression="snappy")
    size = sum(p.stat().st_size for p in out_dir.rglob("*.parquet"))
    return PrepareReport(len(sources), kept, dropped, raw_bytes, size)


def _spark(driver_memory: str = "4g") -> Any:
    from dataworker.connectors import spark_session

    if spark_session._session is not None:
        return spark_session._session
    return spark_session.get_spark_session(
        spark_session.SparkSettings(driver_memory=driver_memory, packages=None)
    )


def build_connector(root: Path) -> Any:
    """SparkFilesConnector over the prepared table (also used by the CLI runtime)."""
    from dataworker.connectors.files import FileSource, SparkFilesConnector

    return SparkFilesConnector([FileSource(name=TABLE, path=root)], spark=_spark())


_connector = build_connector

_PRUNED = re.compile(r"PartitionFilters:\s*\[(?P<f>[^\]]*)\]")


def pruning_report(root: Path, month: int, year: int = 2023) -> dict[str, Any]:
    """EXPLAIN a one-month query and report which partition filters Spark pushed into the scan."""
    conn = _connector(root)
    conn.list_tables()
    conn._ensure_ready()
    spark = conn.spark
    q = f"SELECT COUNT(*) FROM {TABLE} WHERE year = {year} AND month = {month}"
    plan = spark.sql(f"EXPLAIN FORMATTED {q}").collect()[0][0]
    m = _PRUNED.search(plan)
    files_total = len(list(root.rglob("*.parquet")))
    scan = spark.sql(q)
    scan.collect()
    return {
        "query": q,
        "partition_filters": m.group("f") if m else "",
        "pruned": bool(m and "month" in m.group("f")),
        "files_total": files_total,
    }


def load_tasks() -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(TASKS_DIR.glob("*.json"))]


def _jsonable(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, Decimal):
        return float(round(v, 6))
    if hasattr(v, "item"):
        return v.item()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return v


def run_sql(spark: Any, sql: str) -> tuple[list[str], list[list[Any]]]:
    df = spark.sql(sql)
    rows = df.collect()
    return list(df.columns), [[_jsonable(v) for v in r] for r in rows]


def fill(root: Path) -> int:
    """Run every reference SQL and store the answer in the task file."""
    conn = _connector(root)
    conn._ensure_ready()
    n = 0
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = json.loads(path.read_text())
        cols, rows = run_sql(conn.spark, task["reference_sql"])
        if len(cols) == 1 and len(rows) == 1:
            task["expected_answer"] = {"type": "scalar", "value": rows[0][0]}
        else:
            task["expected_answer"] = {"type": "table", "columns": cols, "rows": rows}
        path.write_text(json.dumps(task, indent=2) + "\n")
        n += 1
    return n


def _scan_metrics(df: Any) -> dict[str, int]:
    """Files and bytes the executed plan read, from Spark's own scan metrics (AQE off)."""
    plan = df._jdf.queryExecution().executedPlan()
    files = size = 0
    it = plan.collectLeaves().iterator()
    while it.hasNext():
        metrics = it.next().metrics()
        for key in ("numFiles", "filesSize"):
            opt = metrics.get(key)
            if opt.isDefined():
                value = int(opt.get().value())
                if key == "numFiles":
                    files += value
                else:
                    size += value
    return {"files_read": files, "bytes_read": size}


class _PeakRss:
    """Samples the resident size of the Spark JVM (local mode: the whole engine) in a thread."""

    def __init__(self, spark: Any) -> None:
        self._pid = int(spark._jvm.java.lang.ProcessHandle.current().pid())
        self.peak_kb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _rss_kb(self) -> int | None:
        try:  # Linux (also minimal containers without `ps`)
            with open(f"/proc/{self._pid}/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
        except OSError:
            pass
        try:
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(self._pid)], capture_output=True, text=True
            ).stdout.strip()
        except OSError:
            return None
        return int(out) if out.isdigit() else None

    def _run(self) -> None:
        while not self._stop.is_set():
            kb = self._rss_kb()
            if kb is not None:
                self.peak_kb = max(self.peak_kb, kb)
            self._stop.wait(0.2)

    def __enter__(self) -> _PeakRss:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def measure(root: Path) -> dict[str, Any]:
    """Latency and bytes scanned per task, plus the peak resident memory of the Spark JVM."""
    conn = _connector(root)
    conn._ensure_ready()
    spark = conn.spark
    previous = spark.conf.get("spark.sql.adaptive.enabled")
    spark.conf.set("spark.sql.adaptive.enabled", "false")  # keeps the scan node in the plan
    out = []
    try:
        with _PeakRss(spark) as rss:
            for task in load_tasks():
                t0 = time.perf_counter()
                df = spark.sql(task["reference_sql"])
                df.collect()
                wall = time.perf_counter() - t0
                out.append({"id": task["id"], "seconds": round(wall, 2), **_scan_metrics(df)})
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", previous)
    total = sum(p.stat().st_size for p in root.rglob("*.parquet"))
    return {"table_bytes": total, "tasks": out, "spark_jvm_peak_rss_mb": round(rss.peak_kb / 1024)}


def tune(root: Path) -> list[dict[str, Any]]:
    """Wall time of the group-by heavy tasks under different shuffle-partition and AQE settings."""
    conn = _connector(root)
    conn._ensure_ready()
    spark = conn.spark
    heavy = [t for t in load_tasks() if t["id"] in _TUNE_TASKS]
    keys = ("spark.sql.shuffle.partitions", "spark.sql.adaptive.enabled")
    saved = {k: spark.conf.get(k) for k in keys}
    rows = []
    try:
        for aqe in ("true", "false"):
            for parts in (8, 64, 200):
                spark.conf.set("spark.sql.adaptive.enabled", aqe)
                spark.conf.set("spark.sql.shuffle.partitions", str(parts))
                for task in heavy:
                    spark.sql(task["reference_sql"]).collect()  # warm the file cache
                    best = min(_timed(spark, task["reference_sql"]) for _ in range(3))
                    rows.append(
                        {
                            "aqe": aqe,
                            "shuffle_partitions": parts,
                            "task": task["id"],
                            "seconds": best,
                        }
                    )
    finally:
        for k, v in saved.items():
            spark.conf.set(k, v)
    return rows


_SCALE_SQL = {
    "group_by_zone": "SELECT pu_location_id, COUNT(*) c FROM trips WHERE month <= {m} GROUP BY 1",
    "revenue_by_hour": (
        "SELECT HOUR(pickup_at) h, SUM(total_amount) FROM trips WHERE month <= {m} GROUP BY 1"
    ),
    "distinct_days": "SELECT COUNT(DISTINCT CAST(pickup_at AS DATE)) FROM trips WHERE month <= {m}",
}


def scale_curve(root: Path, months: tuple[int, ...] = (1, 3, 6, 12)) -> list[dict[str, Any]]:
    """Latency, rows and bytes scanned for the same queries over 1..12 months of data (ADA-246)."""
    conn = _connector(root)
    conn._ensure_ready()
    spark = conn.spark
    previous = spark.conf.get("spark.sql.adaptive.enabled")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    rows: list[dict[str, Any]] = []
    try:
        with _PeakRss(spark) as rss:
            for m in months:
                n = spark.sql(f"SELECT COUNT(*) FROM trips WHERE month <= {m}").collect()[0][0]
                for name, tpl in _SCALE_SQL.items():
                    sql = tpl.format(m=m)
                    df = spark.sql(sql)
                    t0 = time.perf_counter()
                    df.collect()
                    wall = time.perf_counter() - t0
                    rows.append(
                        {
                            "months": m,
                            "rows": int(n),
                            "query": name,
                            "seconds": round(wall, 2),
                            **_scan_metrics(df),
                            "jvm_rss_mb_so_far": round(rss.peak_kb / 1024),
                        }
                    )
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", previous)
    return rows


_TUNE_TASKS = {"n01_trips_per_month", "n03_top_pickup_zones", "n07_busiest_day"}


def _timed(spark: Any, sql: str) -> float:
    t0 = time.perf_counter()
    spark.sql(sql).collect()
    return round(time.perf_counter() - t0, 2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dataworker.eval.nyc_taxi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for name in ("check", "fill", "measure", "tune", "scale"):
        sub.add_parser(name).add_argument("--root", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        print(json.dumps(asdict(prepare(args.raw, args.out)), indent=2))
    elif args.cmd == "check":
        print(json.dumps([pruning_report(args.root, m) for m in (1, 6)], indent=2))
    elif args.cmd == "scale":
        print(json.dumps(scale_curve(args.root), indent=2))
    elif args.cmd == "tune":
        print(json.dumps(tune(args.root), indent=2))
    elif args.cmd == "fill":
        print(f"filled {fill(args.root)} tasks")
    else:
        print(json.dumps(measure(args.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
