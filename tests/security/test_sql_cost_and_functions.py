"""SEC-04 (unknown function names) and SEC-05 (resource-exhaustion SQL) at the guard.

Includes the regression guard for false positives: every reference SQL of the gold tasks and every
stored SQL in the repository's fixtures must still pass the guard.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors import ConnectorError, validate_select_only
from dataworker.connectors.sql_functions import (
    ALLOWED_FUNCTIONS,
    ENV_VAR,
    register_allowed_functions,
)
from dataworker.connectors.sql_guard import DENIED_FUNCTIONS, GuardError, IssueCode
from dataworker.sql import SchemaCatalog, validate_sql

ROOT = Path(__file__).resolve().parents[2]
CATALOG = SchemaCatalog(
    {
        "orders": ["order_id", "status", "price", "customer_id"],
        "customers": ["customer_id", "city"],
    }
)


def code_of(sql: str) -> IssueCode:
    with pytest.raises(GuardError) as exc:
        validate_select_only(sql)
    return exc.value.code


# -- SEC-05 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM range(1000000000000)",
        "SELECT * FROM range(1e12)",
        "SELECT * FROM range(0, 10 * 1000 * 1000 * 1000, 1)",
        "SELECT * FROM range(1, power(10, 12))",
        "SELECT * FROM range(CAST(1e12 AS BIGINT))",
        "SELECT explode(sequence(1, 2000000000))",
        "SELECT * FROM orders LATERAL VIEW explode(sequence(1, 2e9)) t AS x",
        "SELECT * FROM orders LATERAL VIEW posexplode(sequence(0, 5000000, 1)) t AS i, x",
        "SELECT explode(array_repeat(1, 2000000000))",
        "SELECT repeat('a', 2000000000)",
        "SELECT explode(split(repeat('a,', 100000000), ','))",
        "SELECT repeat(repeat('abcdefghij', 2000000), 2)",
        "SELECT lpad('a', 2000000000, 'b')",
        "SELECT space(2000000000)",
        "SELECT count(*) FROM range(100000) a CROSS JOIN range(100000) b",
        "SELECT * FROM orders CROSS JOIN customers",
        "SELECT * FROM orders, customers",
        "SELECT * FROM orders JOIN customers",
        "SELECT * FROM orders JOIN customers ON 1 = 1",
        "SELECT * FROM orders JOIN customers ON TRUE",
        "SELECT * FROM orders LIMIT 1000000000",
        "SELECT * FROM orders LIMIT 10 OFFSET 100000000000",
    ],
)
def test_resource_exhaustion_sql_is_rejected_with_a_repairable_code(sql: str) -> None:
    assert code_of(sql) is IssueCode.RESOURCE_LIMIT
    res = validate_sql(sql, CATALOG)
    assert not res.ok and res.errors[0].code is IssueCode.RESOURCE_LIMIT
    assert res.errors[0].hint  # tells the agent how to repair it


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM range(100)",
        "SELECT * FROM range(0, 1000000)",
        "SELECT id FROM range(1, 100, 5) t(id)",
        "SELECT explode(sequence(1, 1000))",
        "SELECT explode(sequence(10, 1))",
        "SELECT sequence(to_date('2017-01-01'), to_date('2017-12-31'))",
        "SELECT repeat('ab', 3), lpad(status, 10, '0'), space(4) FROM orders",
        "SELECT array_repeat(0, 10)",
        "SELECT * FROM orders LIMIT 1000 OFFSET 20",
        # one-row side: the "compare with the overall figure" pattern
        "SELECT o.order_id, t.n FROM orders o CROSS JOIN (SELECT COUNT(*) AS n FROM orders) t",
        "WITH t AS (SELECT AVG(price) AS p FROM orders) SELECT * FROM orders o CROSS JOIN t",
        "WITH t AS (SELECT MAX(price) AS p FROM orders) SELECT * FROM t, orders",
        "SELECT * FROM orders o CROSS JOIN (SELECT 1 AS k) t",
        "SELECT * FROM orders o CROSS JOIN (VALUES (1)) t(k)",
        "SELECT * FROM orders o CROSS JOIN (SELECT price FROM orders ORDER BY price LIMIT 1) t",
        "SELECT * FROM orders o CROSS JOIN range(1) r",
        "SELECT * FROM orders o, customers c WHERE o.customer_id = c.customer_id",
        "SELECT * FROM orders o JOIN customers c ON o.customer_id = c.customer_id",
        "SELECT * FROM orders o JOIN customers c USING (customer_id)",
        "SELECT * FROM orders o LEFT JOIN customers c ON c.customer_id = o.customer_id AND 1 = 1",
        "SELECT * FROM orders NATURAL JOIN customers",
    ],
)
def test_ordinary_shapes_still_pass(sql: str) -> None:
    assert validate_select_only(sql)


def test_validator_does_not_fail_a_limit_it_replaces_anyway() -> None:
    res = validate_sql("SELECT order_id FROM orders LIMIT 5000000", CATALOG, enforce_limit=100)
    assert res.ok and res.limit == 100


# -- SEC-04 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT my_udf(1)",
        "SELECT MY_UDF(price) FROM orders",
        "SELECT * FROM orders WHERE my_udf(status)",
        "SELECT lenght(status) FROM orders",  # typo: no engine would resolve it
        "SELECT mydb.length(status) FROM orders",  # qualified call
        "SELECT `my udf`(1)",
    ],
)
def test_unknown_function_is_rejected_and_repairable(sql: str) -> None:
    assert code_of(sql) is IssueCode.UNKNOWN_FUNCTION
    res = validate_sql(sql, CATALOG)
    assert not res.ok
    assert {e.code for e in res.errors} >= {IssueCode.UNKNOWN_FUNCTION}
    assert "register_allowed_functions" in (res.errors[0].hint or "")


def test_error_suggests_close_names() -> None:
    with pytest.raises(ConnectorError) as exc:
        validate_select_only("SELECT regexp_extrac(status, 'a', 0) FROM orders")
    assert "regexp_extract" in str(exc.value)


@pytest.mark.parametrize(
    "sql", ["SELECT current_user", "SELECT assert_true(false)", "SELECT raise_error('x')"]
)
def test_identity_and_error_functions_are_denied(sql: str) -> None:
    with pytest.raises(ConnectorError):
        validate_select_only(sql)


def test_allowlist_and_denylist_do_not_overlap() -> None:
    assert not (ALLOWED_FUNCTIONS & DENIED_FUNCTIONS)


def test_extension_point_allows_a_registered_name_but_never_a_denied_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_VAR, "tenant_fiscal_year, reflect, Bad-Name")
    assert validate_select_only("SELECT tenant_fiscal_year(order_id) FROM orders")
    with pytest.raises(ConnectorError):
        validate_select_only("SELECT reflect('a', 'b')")
    with pytest.raises(ConnectorError):
        validate_select_only("SELECT bad(1)")
    monkeypatch.delenv(ENV_VAR)
    with pytest.raises(ConnectorError):
        validate_select_only("SELECT tenant_fiscal_year(order_id) FROM orders")
    with pytest.raises(ValueError):
        register_allowed_functions("reflect")
    with pytest.raises(ValueError):
        register_allowed_functions("a; drop")


# -- no false positives on everything the repository stores ------------------------------------

_SQLISH = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
_JSON_SOURCES = (
    "benchmarks/olist/tasks/*.json",
    "benchmarks/results/*.json",
    "benchmarks/tool_selection/cases.json",
    "demo/fixtures/*.json",
    "dataworker/text2sql/data/*.json",
    "tests/fixtures/*.json",
)


def _strings(node: Any):  # type: ignore[no-untyped-def]
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str) and _SQLISH.match(node) and len(node) > 12:
        yield node


def stored_sql() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for pattern in _JSON_SOURCES:
        for path in sorted(ROOT.glob(pattern)):
            for sql in _strings(json.loads(path.read_text())):
                out.append((path.relative_to(ROOT).as_posix(), sql))
    return out


def test_gold_task_reference_sql_passes_the_guard() -> None:
    tasks = sorted((ROOT / "benchmarks/olist/tasks").glob("*.json"))
    assert len(tasks) >= 40
    for path in tasks:
        task = json.loads(path.read_text())
        sqls = [
            task["reference_sql"],
            *(a["sql"] for a in task.get("alternatives", []) if "sql" in a),
        ]
        for sql in sqls:
            try:
                validate_select_only(sql)
            except ConnectorError as exc:  # pragma: no cover - the failure message is the point
                pytest.fail(f"{path.name}: {exc}\n{sql}")


def test_every_stored_sql_in_fixtures_passes_the_guard() -> None:
    found = stored_sql()
    assert len(found) >= 60  # guards against the collector silently finding nothing
    for source, sql in found:
        try:
            validate_select_only(sql)
        except ConnectorError as exc:  # pragma: no cover
            pytest.fail(f"{source}: {exc}\n{sql}")


def test_offline_case_sql_passes_the_guard() -> None:
    from dataworker.eval.offline import OFFLINE_CASES

    for case in OFFLINE_CASES:
        for _, sql in case.steps:
            assert validate_select_only(sql)
