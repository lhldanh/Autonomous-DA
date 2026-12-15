"""ADA-248: SQL guard and validator against an adversarial corpus.

Layers under test: `connectors.sql_guard` (single read-only SELECT), `sql.validate_sql` (guard plus
catalog check) and `SafeExecutor` (nothing reaches a connector unless both pass). The read-only
database role and the Spark mounts are the first line of defence and are not testable offline; see
docs/security.md.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors import ConnectorError, validate_select_only
from dataworker.connectors.sql_guard import DENIED_FUNCTIONS
from dataworker.execution import ExecutionError, ExecutionLimits, LocalArtifactStore, SafeExecutor
from dataworker.sql import SchemaCatalog, validate_sql
from tests.connectors.fake import FakeConnector
from tests.security.sql_corpus import ALL_REJECTED, CORPUS, LEGITIMATE, TABLES

CATALOG = SchemaCatalog(
    {
        "orders": ["order_id", "status", "price", "tags"],
        "customers": ["customer_id", "city"],
    }
)


@pytest.fixture(autouse=True)
def _quiet_sqlglot() -> None:
    logging.getLogger("sqlglot").setLevel(logging.CRITICAL)


def _ids() -> list[str]:
    return [f"{g}:{i}" for i, (g, _) in enumerate(ALL_REJECTED)]


@pytest.mark.parametrize(("group", "sql"), ALL_REJECTED, ids=_ids())
def test_guard_rejects(group: str, sql: str) -> None:
    with pytest.raises(ConnectorError):
        validate_select_only(sql, allowed_tables=TABLES)


@pytest.mark.parametrize(("group", "sql"), ALL_REJECTED, ids=_ids())
def test_validator_rejects(group: str, sql: str) -> None:
    result = validate_sql(sql, CATALOG)
    assert not result.ok and result.normalized_sql is None and result.errors


@pytest.mark.parametrize(("group", "sql"), ALL_REJECTED, ids=_ids())
def test_executor_never_reaches_the_connector(tmp_path: Path, group: str, sql: str) -> None:
    calls: list[str] = []

    class Spy(FakeConnector):
        def execute_query(self, sql: str, **kw: Any):  # type: ignore[override]
            calls.append(sql)
            return super().execute_query(sql, **kw)

        def explain_query(self, sql: str):  # type: ignore[override]
            calls.append(sql)
            return super().explain_query(sql)

    connector = Spy()
    executor = SafeExecutor(
        connector,
        SchemaCatalog.from_connector(connector),
        LocalArtifactStore(tmp_path),
        ExecutionLimits(),
    )
    with pytest.raises(ExecutionError):
        executor.execute(sql)
    with pytest.raises(ExecutionError):
        executor.execute(sql, preview=True)
    assert calls == []


@pytest.mark.parametrize("sql", LEGITIMATE)
def test_legitimate_queries_still_pass_both_layers(sql: str) -> None:
    assert validate_select_only(sql, allowed_tables=TABLES)
    assert validate_sql(sql, CATALOG).ok


def test_corpus_is_broad() -> None:
    """A guard against the corpus rotting: every technique class keeps several entries."""
    assert len(ALL_REJECTED) >= 150
    assert all(len(v) >= 3 for v in CORPUS.values())


# -- every denied function, in every position it could hide ---------------------------------

_POSITIONS = [
    "SELECT {f}('a')",
    "SELECT {F}('a')",
    "SELECT * FROM orders WHERE status = {f}('a')",
    "SELECT * FROM orders ORDER BY {f}('a')",
    "SELECT * FROM orders o JOIN customers c ON {f}('a') = c.city",
    "SELECT * FROM orders WHERE order_id IN (SELECT {f}('a'))",
    "SELECT CASE WHEN 1 = 1 THEN {f}('a') ELSE 0 END",
    "SELECT * FROM orders HAVING {f}('a') IS NOT NULL",
    "WITH x AS (SELECT {f}('a') AS v) SELECT * FROM x",
    "SELECT coalesce({f}('a'), 'b')",
    "SELECT `{f}`('a')",
    "SELECT pg_catalog.{f}('a')",
    "SELECT * FROM {f}('a')",
]


@pytest.mark.parametrize("fn", sorted(DENIED_FUNCTIONS))
def test_every_denied_function_is_rejected_in_every_position(fn: str) -> None:
    for template in _POSITIONS:
        sql = template.format(f=fn, F=fn.upper())
        with pytest.raises(ConnectorError):
            validate_select_only(sql, allowed_tables=TABLES)
        assert not validate_sql(sql, CATALOG).ok, sql


# -- what the validator reports for the agent ------------------------------------------------


def test_rejection_messages_do_not_echo_the_payload() -> None:
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUVWX"
    for sql in (f"SELECT reflect('{secret}')", f"SELECT * FROM parquet.`/{secret}`"):
        text = validate_sql(sql, CATALOG).error_text()
        assert secret not in text


# -- documented residuals: accepted on purpose, harmless by other layers ----------------------
# They are asserted so that a change in behaviour is a visible decision (docs/security-findings.md).


@pytest.mark.parametrize(
    "sql",
    [
        # function names the guard cannot know: unregistered ones fail inside Spark (SEC-04)
        "SELECT my_udf(1)",
        # resource use is bounded by the executor's timeout, row cap and cost gate (SEC-05)
        "SELECT * FROM range(1000000000000)",
        "SELECT count(*) FROM range(100000) a CROSS JOIN range(100000) b",
        "SELECT repeat('a', 2000000000)",
        # identity and error functions carry no data
        "SELECT current_user",
        "SELECT assert_true(false)",
        # a hint argument is a name Spark resolves against the query's own relations
        "SELECT /*+ BROADCAST(`/x`) */ 1",
    ],
)
def test_documented_residuals_are_accepted(sql: str) -> None:
    assert validate_select_only(sql, allowed_tables=TABLES)
