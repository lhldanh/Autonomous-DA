"""Error mapping unit tests: no Spark needed (fabricated exceptions)."""

from __future__ import annotations

import pytest

from dataworker.connectors import ErrorKind
from dataworker.connectors import spark_session as ss
from dataworker.connectors.spark_base import map_spark_error


class _SparkErr(Exception):
    def __init__(self, msg: str, condition: str = "") -> None:
        super().__init__(msg)
        self._c = condition

    def getCondition(self) -> str:
        return self._c


@pytest.mark.parametrize(
    ("exc", "kind", "retryable"),
    [
        (_SparkErr("x", "UNRESOLVED_COLUMN.WITH_SUGGESTION"), ErrorKind.INVALID_QUERY, False),
        (_SparkErr("x", "PARSE_SYNTAX_ERROR"), ErrorKind.INVALID_QUERY, False),
        (_SparkErr("x", "DIVIDE_BY_ZERO"), ErrorKind.INVALID_QUERY, False),
        (_SparkErr("x", "CAST_INVALID_INPUT"), ErrorKind.INVALID_QUERY, False),
        (_SparkErr("x", "TABLE_OR_VIEW_NOT_FOUND"), ErrorKind.NOT_FOUND, False),
        (
            _SparkErr(
                'ERROR: relation "public.t" does not exist', "JDBC_EXTERNAL_ENGINE_SYNTAX_ERROR"
            ),
            ErrorKind.NOT_FOUND,
            False,
        ),
        (
            _SparkErr("ERROR: permission denied for table t", "JDBC_EXTERNAL_ENGINE_SYNTAX_ERROR"),
            ErrorKind.READ_ONLY_VIOLATION,
            False,
        ),
        (
            _SparkErr("ERROR: cannot execute DELETE in a read-only transaction"),
            ErrorKind.READ_ONLY_VIOLATION,
            False,
        ),
        (
            _SparkErr("The connection attempt failed. Connection refused"),
            ErrorKind.SOURCE_UNAVAILABLE,
            True,
        ),
        (_SparkErr("java.net.UnknownHostException: db"), ErrorKind.SOURCE_UNAVAILABLE, True),
        (
            _SparkErr('FATAL: password authentication failed for user "x"'),
            ErrorKind.SOURCE_UNAVAILABLE,
            False,
        ),
        (
            _SparkErr("[PATH_NOT_FOUND] Path does not exist: /x"),
            ErrorKind.SOURCE_UNAVAILABLE,
            False,
        ),
        (_SparkErr("java.lang.OutOfMemoryError: Java heap space"), ErrorKind.INTERNAL, False),
        (
            _SparkErr("java.lang.ClassNotFoundException: org.postgresql.Driver"),
            ErrorKind.INTERNAL,
            False,
        ),
        (_SparkErr("something unexpected"), ErrorKind.INTERNAL, False),
    ],
)
def test_map_spark_error(exc: Exception, kind: ErrorKind, retryable: bool) -> None:
    mapped = map_spark_error(exc)
    assert mapped.kind == kind
    assert mapped.info.retryable == retryable


def test_driver_missing_message_points_to_init() -> None:
    mapped = map_spark_error(_SparkErr("ClassNotFoundException: org.postgresql.Driver"))
    assert "init_spark_session" in str(mapped)


def test_class_name_fallback() -> None:
    class AnalysisException(Exception):
        pass

    assert map_spark_error(AnalysisException("bad")).kind == ErrorKind.INVALID_QUERY


def test_password_is_redacted() -> None:
    mapped = map_spark_error(_SparkErr("boom password=hunter2 end"))
    assert "hunter2" not in str(mapped)


def test_conflicting_explicit_config_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ss, "_session", object())
    monkeypatch.setattr(ss, "_session_config", ss.SparkSettings().model_dump())
    # Same config (or none) returns the existing session.
    assert ss.get_spark_session() is ss._session
    assert ss.get_spark_session(ss.SparkSettings()) is ss._session
    with pytest.raises(RuntimeError, match="different config"):
        ss.get_spark_session(ss.SparkSettings(packages=None))
