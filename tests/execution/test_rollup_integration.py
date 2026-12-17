"""materialize_rollup over real Parquet with Spark: source untouched, cache follows the data.

Needs pyspark + Java; run with ``pytest -m integration``.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataworker.connectors.files import FileSource, SparkFilesConnector
from dataworker.execution import ExecutionLimits, LocalArtifactStore, SafeExecutor, SqlResultCache
from dataworker.orchestrator.phases import Phase
from dataworker.sql import SchemaCatalog
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.rollup_tools import (
    MaterializeRollupArgs,
    MaterializeRollupResult,
    register_rollup_tools,
)
from dataworker.tools.spec import ToolCallContext

pytestmark = pytest.mark.integration

ROLLUP = "SELECT status, COUNT(*) AS n, SUM(amount) AS total FROM orders GROUP BY status"


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("pyspark")
    from dataworker.connectors.spark_session import SparkSettings, get_spark_session

    # Same settings as the other integration tests: the first call fixes the session's config.
    packages = SparkSettings().packages if os.environ.get("DW_TEST_JDBC_URL") else None
    return get_spark_session(SparkSettings(packages=packages, shuffle_partitions=2))


def _write(path: Path, rows: list[tuple[int, str, float]]) -> None:
    ids, status, amount = zip(*rows, strict=True)
    pq.write_table(pa.table({"id": ids, "status": status, "amount": amount}), path)


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def test_rollup_is_cached_until_the_source_changes_and_never_writes_to_it(
    spark, tmp_path: Path
) -> None:
    src = tmp_path / "orders"
    src.mkdir()
    _write(src / "a.parquet", [(1, "ok", 10.0), (2, "ok", 5.0), (3, "late", 1.0)])
    conn = SparkFilesConnector(
        [FileSource(name="orders", path=src, format="parquet")],
        spark=spark,  # type: ignore[arg-type]
    )
    store = LocalArtifactStore(tmp_path / "artifacts")
    executor = SafeExecutor(
        conn,
        SchemaCatalog.from_connector(conn),
        store,
        ExecutionLimits(),
        result_cache=SqlResultCache(run_id="r"),
    )
    registry = ToolRegistry()
    register_rollup_tools(registry, executor)
    spec = registry.get("materialize_rollup")
    args = MaterializeRollupArgs(sql=ROLLUP, name="orders by status")

    def call(n: int) -> MaterializeRollupResult:
        ctx = ToolCallContext("r", f"c{n}", "investigator", Phase.EXECUTE, 120.0)
        res = spec.handler(args, ctx)
        assert isinstance(res, MaterializeRollupResult)
        return res

    try:
        before = _tree_hash(src)
        first = call(1)
        assert not first.cached and first.row_count == 2 and first.complete
        assert store.read_table(first.artifact_id).sort("status").to_dicts() == [
            {"status": "late", "n": 1, "total": 1.0},
            {"status": "ok", "n": 2, "total": 15.0},
        ]
        assert _tree_hash(src) == before  # nothing was written to the source

        again = call(2)
        assert again.cached and again.artifact_id == first.artifact_id

        time.sleep(0.01)
        _write(src / "b.parquet", [(4, "ok", 100.0)])  # the source data changes
        changed = call(3)
        assert not changed.cached and changed.artifact_id != first.artifact_id
        assert changed.data_fingerprint != first.data_fingerprint
        rows = {r["status"]: r for r in store.read_table(changed.artifact_id).to_dicts()}
        assert rows["ok"]["n"] == 3 and rows["ok"]["total"] == 115.0
    finally:
        conn.close()


def test_table_scale_matches_spark_counts(spark, tmp_path: Path) -> None:
    src = tmp_path / "orders"
    src.mkdir()
    _write(src / "a.parquet", [(i, "ok", float(i)) for i in range(50)])
    _write(src / "b.parquet", [(i, "late", float(i)) for i in range(50, 80)])
    conn = SparkFilesConnector(
        [FileSource(name="orders", path=src, format="parquet")],
        spark=spark,  # type: ignore[arg-type]
    )
    try:
        scale = conn.table_scale("orders")
        counted = conn.execute_query("SELECT count(*) AS n FROM orders").rows[0][0]
        assert scale.row_count == counted == 80
        ids = {c.name: c for c in scale.columns}["id"]
        assert (ids.min, ids.max) == (0, 79)
    finally:
        conn.close()
