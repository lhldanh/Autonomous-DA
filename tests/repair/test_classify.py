from __future__ import annotations

from typing import Any

import pytest

from dataworker.connectors import ErrorKind
from dataworker.execution import ExecutionError, ExecutionErrorCode, ExecutionErrorInfo
from dataworker.repair import (
    ClassifierConfig,
    FailureClass,
    FailureClassifier,
    TaskContext,
    classify,
)
from tests.repair.conftest import connector_error


@pytest.mark.parametrize(
    ("sql", "expected", "repairable"),
    [
        ("SELEC order_id FROM", FailureClass.SYNTAX, True),
        ("SELECT 1; SELECT 2", FailureClass.SYNTAX, True),
        ("SELECT statu FROM orders", FailureClass.UNKNOWN_REFERENCE, True),
        ("SELECT * FROM ordres", FailureClass.UNKNOWN_REFERENCE, True),
        ("DELETE FROM orders", FailureClass.POLICY, False),
        ("DROP TABLE orders", FailureClass.POLICY, False),
        ("SELECT reflect('java.lang.System', 'exit', 1)", FailureClass.POLICY, False),
        ("SELECT * FROM parquet.`/data/x`", FailureClass.POLICY, False),
        # policy wins over a typo in the same statement
        ("SELECT reflect('a','b'), statu FROM orders", FailureClass.POLICY, False),
    ],
)
def test_validator_errors(error_for: Any, sql: str, expected: FailureClass, repairable: bool):
    c = classify(sql, error_for(sql))
    assert c.failure_class is expected
    assert c.repairable is repairable
    assert c.error_code == ExecutionErrorCode.VALIDATION_FAILED


def test_unknown_column_carries_suggestions(error_for: Any):
    c = classify("SELECT statu FROM orders", error_for("SELECT statu FROM orders"))
    assert "status" in c.suggestions
    c = classify("SELECT * FROM ordres", error_for("SELECT * FROM ordres"))
    assert "orders" in c.suggestions


def _err(code: ExecutionErrorCode, message: str, **kw: Any) -> ExecutionError:
    return ExecutionError(ExecutionErrorInfo(code=code, message=message, **kw))


@pytest.mark.parametrize(
    ("code", "message", "expected", "repairable"),
    [
        (
            ExecutionErrorCode.INVALID_QUERY,
            "ParseException: mismatched input 'FROM'",
            "syntax",
            True,
        ),
        (
            ExecutionErrorCode.INVALID_QUERY,
            "[UNRESOLVED_COLUMN] cannot resolve `x` given input columns",
            "unknown_reference",
            True,
        ),
        (ExecutionErrorCode.INVALID_QUERY, "Cannot cast 'abc' to INT", "semantic", True),
        (ExecutionErrorCode.INVALID_QUERY, "Division by zero", "semantic", True),
        (ExecutionErrorCode.INVALID_QUERY, "Reference 'id' is ambiguous", "semantic", True),
        (ExecutionErrorCode.INVALID_QUERY, "expression is neither in GROUP BY", "semantic", True),
        (
            ExecutionErrorCode.NOT_FOUND,
            "table not found. Did you mean: orders?",
            "unknown_reference",
            True,
        ),
        (ExecutionErrorCode.TIMEOUT, "timed out", "timeout_or_cost", True),
        (ExecutionErrorCode.COST_LIMIT_EXCEEDED, "too expensive", "timeout_or_cost", True),
        (ExecutionErrorCode.SOURCE_UNAVAILABLE, "down", "source_unavailable", False),
        (ExecutionErrorCode.INTERNAL, "boom", "source_unavailable", False),
        (ExecutionErrorCode.VALIDATION_FAILED, "Only a single read-only SELECT", "policy", False),
    ],
)
def test_runtime_errors(code: ExecutionErrorCode, message: str, expected: str, repairable: bool):
    c = classify("SELECT 1", _err(code, message))
    assert c.failure_class == expected and c.repairable is repairable


def test_connector_mapped_error_is_classified(make_executor: Any):
    ex, _ = make_executor(lambda _s: connector_error(ErrorKind.TIMEOUT, "slow"))
    with pytest.raises(ExecutionError) as info:
        ex.execute("SELECT order_id FROM orders")
    assert classify("SELECT order_id FROM orders", info.value).failure_class is (
        FailureClass.TIMEOUT_OR_COST
    )


def test_no_sql_is_a_repairable_syntax_failure():
    c = classify(None, None)
    assert c.failure_class is FailureClass.SYNTAX and c.repairable


def test_ok_result(execute: Any):
    sql = "SELECT order_id, status FROM orders"
    r = execute(sql, [[1, "a"], [2, "b"]])
    assert classify(sql, r).ok


# -- empty results ----------------------------------------------------------------------
def test_empty_without_evidence_is_not_repairable(execute: Any):
    sql = "SELECT order_id FROM orders WHERE order_id = 7"
    c = classify(sql, execute(sql, []))
    assert c.failure_class is FailureClass.EMPTY_RESULT and not c.repairable


def test_empty_wrong_enum_casing(execute: Any):
    sql = "SELECT order_id FROM orders WHERE status = 'Delivered'"
    ctx = TaskContext(enum_values={"status": ["delivered", "shipped"]})
    c = classify(sql, execute(sql, []), ctx)
    assert c.repairable and "wrong casing" in c.evidence and "'delivered'" in c.evidence


def test_empty_unknown_enum_value(execute: Any):
    sql = "SELECT order_id FROM orders WHERE status IN ('done')"
    ctx = TaskContext(enum_values={"status": ["delivered"]})
    c = classify(sql, execute(sql, []), ctx)
    assert c.repairable and "not a known value" in c.evidence


def test_empty_date_outside_data_range(execute: Any):
    sql = "SELECT order_id FROM orders WHERE created_at >= '2030-01-01'"
    ctx = TaskContext(data_ranges={"created_at": ("2016-09-04", "2018-10-17")})
    c = classify(sql, execute(sql, []), ctx)
    assert c.repairable and "outside the data range" in c.evidence
    inside = "SELECT order_id FROM orders WHERE created_at >= '2017-01-01'"
    assert not classify(inside, execute(inside, []), ctx).repairable


def test_empty_date_uses_fallback_range(execute: Any):
    sql = "SELECT order_id FROM orders WHERE created_at < '2010-01-01'"
    c = classify(sql, execute(sql, []), TaskContext(date_range=("2016-01-01", "2018-12-31")))
    assert c.repairable


class FakeProbe:
    def __init__(self, answers: dict[str, bool | None]) -> None:
        self.answers = answers
        self.asked: list[tuple[str, str]] = []

    def value_exists(self, column: str, value: str) -> bool | None:
        self.asked.append((column, value))
        return self.answers.get(value)


def test_empty_uses_injected_probe(execute: Any):
    sql = (
        "SELECT order_id FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE c.city = 'Atlantis'"
    )
    probe = FakeProbe({"Atlantis": False})
    c = classify(sql, execute(sql, []), TaskContext(probe=probe))
    assert c.repairable and "does not occur in city" in c.evidence
    assert probe.asked == [("city", "Atlantis")]


def test_probe_unknown_is_not_evidence_and_is_capped(execute: Any):
    sql = (
        "SELECT order_id FROM orders WHERE status = 'a' AND customer_id = 'b' "
        "AND amount = 'c' AND order_id = 'd'"
    )
    probe = FakeProbe({})
    c = classify(sql, execute(sql, []), TaskContext(probe=probe))
    assert not c.repairable
    assert len(probe.asked) == ClassifierConfig().max_probes


def test_empty_many_inner_joins(execute: Any):
    sql = (
        "SELECT o.order_id FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "JOIN customers c2 ON c2.customer_id = c.customer_id "
        "JOIN customers c3 ON c3.customer_id = c2.customer_id"
    )
    c = classify(sql, execute(sql, []))
    assert c.repairable and "inner joins" in c.evidence
    left = sql.replace("JOIN", "LEFT JOIN")
    assert not classify(left, execute(left, [])).repairable


# -- suspicious results -----------------------------------------------------------------
def test_all_null_result(execute: Any):
    sql = "SELECT c.city FROM orders o LEFT JOIN customers c ON o.customer_id = c.customer_id"
    r = execute(sql, [[None], [None]], [("city", "string")])
    c = classify(sql, r)
    assert c.failure_class is FailureClass.SUSPICIOUS_RESULT and "NULL" in c.evidence


def test_single_zero_sum(execute: Any):
    sql = "SELECT SUM(amount) AS total FROM orders WHERE status = 'x'"
    r = execute(sql, [[0.0]], [("total", "double")])
    c = classify(sql, r)
    assert c.failure_class is FailureClass.SUSPICIOUS_RESULT and "exactly 0" in c.evidence
    nonzero = execute(sql, [[5.0]], [("total", "double")])
    assert classify(sql, nonzero).ok
    count = "SELECT COUNT(*) AS n FROM orders"
    assert classify(count, execute(count, [[0]], [("n", "bigint")])).ok


FAN_SQL = "SELECT o.order_id, c.city FROM orders o JOIN customers c ON o.customer_id = c.city"
FAN_COLS = [("order_id", "int"), ("city", "string")]


def test_join_fan_out_against_left_key_count(execute: Any):
    rows = [[i % 5, "x"] for i in range(100)]
    r = execute(FAN_SQL, rows, FAN_COLS)
    c = classify(FAN_SQL, r, TaskContext(left_key_distinct=10))
    assert c.failure_class is FailureClass.SUSPICIOUS_RESULT and "fan-out" in c.evidence
    # at or under the threshold (1.5x) it is fine
    assert classify(FAN_SQL, r, TaskContext(left_key_distinct=80)).ok


def test_join_fan_out_by_duplicate_key_column(execute: Any):
    r = execute(FAN_SQL, [[i % 4, "x"] for i in range(40)], FAN_COLS)
    c = classify(FAN_SQL, r, TaskContext(key_column="order_id"))
    assert c.failure_class is FailureClass.SUSPICIOUS_RESULT and "duplicates keys" in c.evidence


def test_fan_out_ignored_for_aggregates_small_results_and_no_join(execute: Any):
    ctx = TaskContext(left_key_distinct=1)
    rows = [[i, "x"] for i in range(100)]
    agg = (
        "SELECT o.order_id, COUNT(*) FROM orders o JOIN customers c "
        "ON o.customer_id = c.customer_id GROUP BY o.order_id"
    )
    assert classify(agg, execute(agg, rows, FAN_COLS), ctx).ok
    assert classify(FAN_SQL, execute(FAN_SQL, rows[:5], FAN_COLS), ctx).ok
    nojoin = "SELECT order_id, status FROM orders"
    assert classify(nojoin, execute(nojoin, rows, FAN_COLS), ctx).ok


def test_custom_thresholds(execute: Any):
    r = execute(FAN_SQL, [[i, "x"] for i in range(30)], FAN_COLS)
    strict = FailureClassifier(ClassifierConfig(fan_out_ratio=1.1, min_fan_out_rows=10))
    assert strict.classify(FAN_SQL, r, TaskContext(left_key_distinct=20)).repairable
    assert FailureClassifier().classify(FAN_SQL, r, TaskContext(left_key_distinct=20)).ok
