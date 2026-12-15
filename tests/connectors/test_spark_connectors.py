"""Spark-backed connector tests. Need pyspark + Java; run with ``pytest -m integration``."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from dataworker.connectors import Connector, ConnectorError, ErrorKind
from tests.connectors.contract import ConnectorContract

pytestmark = pytest.mark.integration

ROWS = [
    (1, "delivered", 2024, 1),
    (2, "shipped", 2024, 1),
    (3, "delivered", 2024, 2),
    (4, "x", 2025, 1),
]


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("pyspark")
    from dataworker.connectors.spark_session import SparkSettings, get_spark_session

    # The first call fixes the session config, so keep the JDBC driver when JDBC tests will run.
    packages = SparkSettings().packages if os.environ.get("DW_TEST_JDBC_URL") else None
    return get_spark_session(SparkSettings(packages=packages, shuffle_partitions=2))


@pytest.fixture(scope="module")
def data_dir(spark, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    df = spark.createDataFrame(ROWS, ["order_id", "status", "year", "month"])
    df.write.partitionBy("year", "month").parquet(str(root / "orders_parquet"))
    (root / "orders.csv").write_text(
        "order_id,status\n" + "\n".join(f"{r[0]},{r[1]}" for r in ROWS) + "\n"
    )
    return root


def _files_connector(data_dir: Path, spark, fmt: str) -> Connector:
    from dataworker.connectors.files import FileSource, SparkFilesConnector

    path = data_dir / ("orders_parquet" if fmt == "parquet" else "orders.csv")
    return SparkFilesConnector([FileSource(name="orders", path=path, format=fmt)], spark=spark)  # type: ignore[arg-type]


class TestParquetFilesContract(ConnectorContract):
    @pytest.fixture
    def connector(self, data_dir: Path, spark):
        c = _files_connector(data_dir, spark, "parquet")
        yield c
        c.close()


class TestCsvFilesContract(ConnectorContract):
    @pytest.fixture
    def connector(self, data_dir: Path, spark):
        c = _files_connector(data_dir, spark, "csv")
        yield c
        c.close()


@pytest.fixture
def parquet(data_dir: Path, spark):
    c = _files_connector(data_dir, spark, "parquet")
    yield c
    c.close()


def test_hive_partitions_exposed(parquet: Connector) -> None:
    info = parquet.describe_table("orders")
    assert info.partition_columns == ["year", "month"]
    assert {"year", "month"} <= {c.name for c in info.columns}
    assert info.file_count and info.size_bytes
    res = parquet.execute_query("SELECT count(*) AS n FROM orders WHERE year = 2024")
    assert res.rows == [[3]]


def test_json_safe_values(parquet: Connector) -> None:
    res = parquet.execute_query(
        "SELECT order_id, CAST(order_id AS DECIMAL(10,2)) AS d, current_date() AS t FROM orders",
    )
    assert isinstance(res.rows[0][1], str)


@pytest.fixture
def slow_queries_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests need a query that runs for minutes, which the static cost check (SEC-05)
    rejects on purpose; the execution budget (timeout, cancel) is what they exercise."""
    from functools import partial

    from dataworker.connectors import spark_base

    monkeypatch.setattr(
        spark_base,
        "validate_select_only",
        partial(spark_base.validate_select_only, cost_policy=None),
    )


@pytest.mark.usefixtures("slow_queries_allowed")
def test_timeout_cancels_and_returns_typed_error(parquet: Connector) -> None:
    start = time.monotonic()
    with pytest.raises(ConnectorError) as exc:
        parquet.execute_query(
            "SELECT count(*) FROM range(0, 100000000000) a CROSS JOIN range(0, 100000) b",
            timeout_s=2,
        )
    assert exc.value.kind == ErrorKind.TIMEOUT
    assert time.monotonic() - start < 30
    # Session is still healthy after the cancel.
    assert parquet.execute_query("SELECT count(*) FROM orders").rows == [[4]]


@pytest.mark.usefixtures("slow_queries_allowed")
def test_cancel_query_from_another_thread(parquet: Connector) -> None:
    import threading

    errors: list[ConnectorError] = []

    def run() -> None:
        try:
            parquet.execute_query(
                "SELECT count(*) FROM range(0, 100000000000) a CROSS JOIN range(0, 100000) b",
                query_id="q-cancel",
                timeout_s=120,
            )
        except ConnectorError as exc:
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    deadline = time.monotonic() + 30
    while not parquet.cancel_query("q-cancel") and time.monotonic() < deadline:
        time.sleep(0.2)
    t.join(60)
    assert errors and errors[0].kind == ErrorKind.CANCELLED


@pytest.mark.usefixtures("slow_queries_allowed")
def test_cancel_right_after_registration_is_not_lost(parquet: Connector) -> None:
    """Regression: a cancel arriving before Spark submits the job used to be dropped."""
    import threading

    sql = "SELECT count(*) FROM range(0, 100000000000) a CROSS JOIN range(0, 100000) b"
    for i in range(3):
        qid = f"q-race-{i}"
        errors: list[ConnectorError] = []

        def run(qid: str = qid, errors: list[ConnectorError] = errors) -> None:
            try:
                parquet.execute_query(sql, query_id=qid, timeout_s=120)
            except ConnectorError as exc:
                errors.append(exc)

        t = threading.Thread(target=run)
        t.start()
        while not parquet.cancel_query(qid):  # spin: cancel the instant it is registered
            pass
        t.join(30)
        assert not t.is_alive(), "cancel was lost; query kept running"
        assert errors and errors[0].kind == ErrorKind.CANCELLED


def test_shared_session_is_reused(spark) -> None:
    from dataworker.connectors.spark_session import get_spark_session

    assert get_spark_session() is spark
    assert spark.conf.get("spark.scheduler.mode") == "FAIR"


JDBC_URL = os.environ.get("DW_TEST_JDBC_URL")


@pytest.mark.skipif(not JDBC_URL, reason="set DW_TEST_JDBC_URL/USER/PASSWORD (read-only Postgres)")
class TestJdbcContract(ConnectorContract):
    """Needs Postgres with an ``orders(order_id, status)`` table (3+ rows) readable by the role.

    Set DW_TEST_JDBC_SCHEMA if it is not in ``public``.
    """

    @pytest.fixture
    def connector(self):
        pytest.importorskip("pyspark")
        from pydantic import SecretStr

        from dataworker.connectors.jdbc import JdbcSource, SparkJdbcConnector
        from dataworker.connectors.spark_session import get_spark_session

        get_spark_session()  # reuse the module-wide session (it carries the JDBC driver)
        c = SparkJdbcConnector(
            JdbcSource(
                url=JDBC_URL or "",
                schema_name=os.environ.get("DW_TEST_JDBC_SCHEMA", "public"),
                user=os.environ.get("DW_TEST_JDBC_USER", ""),
                password=SecretStr(os.environ.get("DW_TEST_JDBC_PASSWORD", "")),
                tables=["orders"],
            )
        )
        yield c
        c.close()


def test_conflicting_session_config_raises(spark) -> None:
    from dataworker.connectors.spark_session import SparkSettings, get_spark_session

    with pytest.raises(RuntimeError, match="different config"):
        get_spark_session(SparkSettings(shuffle_partitions=7, packages="x:y:1"))


@pytest.mark.parametrize(
    ("sql", "kind"),
    [
        ("SELEC * FROM orders", ErrorKind.INVALID_QUERY),
        ("SELECT nope FROM orders", ErrorKind.INVALID_QUERY),
        ("SELECT order_id FROM orders GROUP BY status", ErrorKind.INVALID_QUERY),
        ("SELECT substring_nope(status) FROM orders", ErrorKind.INVALID_QUERY),
    ],
)
def test_real_spark_errors_map_to_invalid_query(parquet: Connector, sql: str, kind: ErrorKind):
    with pytest.raises(ConnectorError) as exc:
        parquet.execute_query(sql)
    assert exc.value.kind == kind


def test_missing_parquet_path_is_source_unavailable(spark, tmp_path: Path) -> None:
    from dataworker.connectors.files import FileSource, SparkFilesConnector

    c = SparkFilesConnector(
        [FileSource(name="t", path=tmp_path / "missing", format="parquet")],
        spark=spark,  # type: ignore[arg-type]
    )
    with pytest.raises(ConnectorError) as exc:
        c.list_tables()
        c.describe_table("t")
    assert exc.value.kind in {ErrorKind.SOURCE_UNAVAILABLE, ErrorKind.NOT_FOUND}
