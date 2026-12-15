"""SafeExecutor against real connectors. Need pyspark + Java; JDBC also needs Postgres."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dataworker.connectors import Connector
from dataworker.execution import (
    ExecutionError,
    ExecutionErrorCode,
    ExecutionLimits,
    LocalArtifactStore,
    SafeExecutor,
)
from dataworker.sql import SchemaCatalog

pytestmark = pytest.mark.integration

ROWS = [(1, "delivered"), (2, "shipped"), (3, "delivered"), (4, None)]
JDBC_URL = os.environ.get("DW_TEST_JDBC_URL")


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("pyspark")
    from dataworker.connectors.spark_session import SparkSettings, get_spark_session

    # Same settings as tests/connectors: the first call fixes the shared session's config.
    packages = SparkSettings().packages if JDBC_URL else None
    return get_spark_session(SparkSettings(packages=packages, shuffle_partitions=2))


@pytest.fixture
def files_connector(spark, tmp_path: Path):
    from dataworker.connectors.files import FileSource, SparkFilesConnector

    path = tmp_path / "orders_parquet"
    spark.createDataFrame(ROWS, "order_id int, status string").write.parquet(str(path))
    c = SparkFilesConnector([FileSource(name="orders", path=path, format="parquet")], spark=spark)  # type: ignore[arg-type]
    yield c
    c.close()


def _executor(conn: Connector, tmp_path: Path, **limits: int) -> SafeExecutor:
    return SafeExecutor(
        conn,
        SchemaCatalog.from_connector(conn),
        LocalArtifactStore(tmp_path / "artifacts"),
        ExecutionLimits(**limits),
    )


def test_spark_parquet_end_to_end(files_connector: Connector, tmp_path: Path) -> None:
    ex = _executor(files_connector, tmp_path, head_rows=2)
    res = ex.execute("SELECT status, count(*) AS n FROM orders GROUP BY status ORDER BY status")
    assert res.summary.row_count == 3 and not res.summary.truncated
    assert len(res.head) == 2
    assert res.provenance.connector_kind == "files" and res.provenance.tables == ["orders"]
    table = LocalArtifactStore(tmp_path / "artifacts").read_table(res.artifact_id)
    assert table.height == 3 and table.columns == ["status", "n"]


def test_spark_row_cap_preview_and_repair_errors(
    files_connector: Connector, tmp_path: Path
) -> None:
    ex = _executor(files_connector, tmp_path, row_cap=2)
    res = ex.execute("SELECT order_id FROM orders ORDER BY order_id")
    assert res.summary.truncated and res.summary.row_count == 2
    prev = ex.execute("SELECT order_id FROM orders", preview=True)
    assert prev.provenance.normalized_sql.endswith("LIMIT 2")
    with pytest.raises(ExecutionError) as exc:
        ex.execute("SELECT statu FROM orders")
    assert exc.value.code == ExecutionErrorCode.VALIDATION_FAILED
    assert "status" in exc.value.info.message


@pytest.fixture
def slow_queries_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timeout test needs a query that runs for minutes, which the static cost check (SEC-05)
    rejects on purpose; the execution budget is what it exercises."""
    from dataclasses import replace
    from functools import partial

    from dataworker.connectors import spark_base
    from dataworker.sql import validator

    monkeypatch.setattr(
        spark_base,
        "validate_select_only",
        partial(spark_base.validate_select_only, cost_policy=None),
    )
    monkeypatch.setattr(
        validator,
        "DEFAULT_POLICY",
        replace(
            validator.DEFAULT_POLICY, max_generated_rows=10**15, max_limit=10**15, check_joins=False
        ),
    )


@pytest.mark.usefixtures("slow_queries_allowed")
def test_spark_timeout_is_typed(files_connector: Connector, tmp_path: Path) -> None:
    ex = _executor(files_connector, tmp_path, timeout_s=2)
    with pytest.raises(ExecutionError) as exc:
        ex.execute("SELECT count(*) FROM range(0, 100000000000) a CROSS JOIN range(0, 100000) b")
    assert exc.value.code == ExecutionErrorCode.TIMEOUT and exc.value.info.repairable


@pytest.mark.skipif(not JDBC_URL, reason="set DW_TEST_JDBC_URL/USER/PASSWORD (read-only Postgres)")
def test_jdbc_end_to_end(spark, tmp_path: Path) -> None:
    from pydantic import SecretStr

    from dataworker.connectors.jdbc import JdbcSource, SparkJdbcConnector

    c = SparkJdbcConnector(
        JdbcSource(
            url=JDBC_URL or "",
            schema_name=os.environ.get("DW_TEST_JDBC_SCHEMA", "public"),
            user=os.environ.get("DW_TEST_JDBC_USER", ""),
            password=SecretStr(os.environ.get("DW_TEST_JDBC_PASSWORD", "")),
            tables=["orders"],
        )
    )
    try:
        ex = _executor(c, tmp_path)
        res = ex.execute("SELECT order_id FROM orders ORDER BY order_id", preview=True)
        assert res.summary.row_count >= 3 and res.provenance.connector_kind == "jdbc"
        assert LocalArtifactStore(tmp_path / "artifacts").read_table(res.artifact_id).height >= 3
        with pytest.raises(ExecutionError):
            ex.execute("DROP TABLE orders")
    finally:
        c.close()
