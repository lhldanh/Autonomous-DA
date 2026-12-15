"""Gold answers against the real Olist database and the raw CSVs.

Skipped when Postgres (with Olist loaded) is unreachable; the CSV cross-checks also need the
dataset files (DW_OLIST_DATA_DIR or data/olist). The Spark-connector test also needs pyspark and
Java. Run with ``pytest -m integration tests/eval``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from dataworker.eval.compare import comparable_rows, compare_to_task
from dataworker.eval.gold import connect, run_reference
from dataworker.eval.tasks import EXPECTED_COUNTS_PATH, GoldTask, load_tasks
from tests.eval.crosschecks import ALT_CROSSCHECKS, CROSSCHECKS, Csv, data_dir

pytestmark = [pytest.mark.integration, pytest.mark.olist]

TASKS = load_tasks()
BY_ID = {t.id: t for t in TASKS}


@pytest.fixture(scope="module")
def pg() -> Iterator[psycopg.Connection]:
    try:
        conn = connect()
    except psycopg.Error as exc:
        pytest.skip(f"Postgres not reachable: {exc}")
    try:
        expected: dict[str, int] = json.loads(EXPECTED_COUNTS_PATH.read_text())
        for table, n in expected.items():
            try:
                got = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()  # pyright: ignore[reportArgumentType, reportCallIssue]
            except psycopg.Error:
                pytest.skip("Olist schema is not loaded in this database")
            assert got is not None and got[0] == n, f"{table}: dataset differs from pinned counts"
        yield conn
    finally:
        conn.close()


@pytest.fixture(scope="module")
def csv() -> Csv:
    root = data_dir()
    if root is None:
        pytest.skip("Olist CSVs not found (set DW_OLIST_DATA_DIR)")
    return Csv(root)


def test_every_task_has_a_crosscheck() -> None:
    assert set(CROSSCHECKS) == set(BY_ID)
    alt_keys = {(t.id, a.label) for t in TASKS for a in t.alternatives}
    assert set(ALT_CROSSCHECKS) == alt_keys


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_sql_reproduces_stored_answer(pg: psycopg.Connection, task: GoldTask) -> None:
    cols, rows = run_reference(pg, task.reference_sql)
    verdict = compare_to_task(task, cols, rows)
    assert verdict.correct and verdict.matched == "primary", verdict
    for alt in task.alternatives:
        acols, arows = run_reference(pg, alt.reference_sql)
        assert compare_to_task(task, acols, arows).matched == alt.label


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_independent_crosscheck_agrees(task: GoldTask, csv: Csv) -> None:
    cols, rows = CROSSCHECKS[task.id](csv)
    verdict = compare_to_task(task, cols, rows)
    assert verdict.correct and verdict.matched == "primary", (verdict, rows)
    for alt in task.alternatives:
        acols, arows = ALT_CROSSCHECKS[(task.id, alt.label)](csv)
        assert compare_to_task(task, acols, arows).matched == alt.label


def test_traps_really_trap(pg: psycopg.Connection) -> None:
    """The naive double-counting queries must be scored wrong by the comparator."""
    naive_voucher = (
        "SELECT SUM(oi.price) FROM order_items oi "
        "JOIN order_payments p ON p.order_id = oi.order_id WHERE p.payment_type = 'voucher'"
    )
    cols, rows = run_reference(pg, naive_voucher)
    assert not compare_to_task(BY_ID["t13_voucher_orders_item_revenue"], cols, rows).correct
    naive_reviews = (
        "SELECT COUNT(*) FROM orders o JOIN order_reviews r ON r.order_id = o.order_id "
        "WHERE o.order_status = 'delivered' AND r.review_score = 1"
    )
    cols, rows = run_reference(pg, naive_reviews)
    assert not compare_to_task(
        BY_ID["t14_delivered_orders_with_one_star_review"], cols, rows
    ).correct


def test_revenue_interpretations_really_differ(pg: psycopg.Connection) -> None:
    t = BY_ID["t12_total_revenue_2017"]
    answers: list[Any] = [a.value for _, a in t.accepted_answers if a.type == "scalar"]
    assert len({round(v) for v in answers}) == 3


@pytest.fixture(scope="module")
def spark_connector(pg: psycopg.Connection):
    """The connector path the baseline uses: Spark SQL over JDBC as the read-only role."""
    pytest.importorskip("pyspark")
    from dataworker.connectors import ConnectorError
    from dataworker.eval.cli import build_olist_connector

    try:
        connector, _ = build_olist_connector()
        connector.list_tables()
    except (ConnectorError, RuntimeError, OSError) as exc:
        pytest.skip(f"Spark JDBC path unavailable: {exc}")
    yield connector
    connector.close()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_sql_through_spark_connector(spark_connector: Any, task: GoldTask) -> None:
    """Reference SQL runs as Spark SQL over JDBC and still matches the stored answer."""
    res = spark_connector.execute_query(task.reference_sql, max_rows=100)
    verdict = compare_to_task(
        task,
        [c.name for c in res.columns],
        comparable_rows(res.columns, res.rows),
        truncated=res.truncated,
    )
    assert verdict.correct and verdict.matched == "primary", verdict
    for alt in task.alternatives:
        r = spark_connector.execute_query(alt.reference_sql, max_rows=100)
        got = compare_to_task(task, [c.name for c in r.columns], comparable_rows(r.columns, r.rows))
        assert got.matched == alt.label
