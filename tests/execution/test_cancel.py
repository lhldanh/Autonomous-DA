"""Per-investigator cancel token: unit behaviour, the executor and the sandbox honour it."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors import ColumnInfo, ConnectorCapabilities, ConnectorError, QueryResult
from dataworker.connectors import ErrorKind as ConnectorErrorKind
from dataworker.execution import LocalArtifactStore, SafeExecutor
from dataworker.execution.cancel import (
    Cancelled,
    CancelReason,
    CancelToken,
    cancel_scope,
    checkpoint,
    current_token,
)
from dataworker.sandbox import ENV_FLAG, ErrorKind, LocalSubprocessSandbox
from dataworker.sql import SchemaCatalog
from tests.sandbox.contract import limits

CATALOG = SchemaCatalog({"orders": ["order_id", "status"]})
SQL = "SELECT order_id FROM orders"
JOIN_S = 5.0


class SlowConnector:
    """execute_query blocks until `cancel_query` is called for its query id (or `release`)."""

    capabilities = ConnectorCapabilities(kind="other", max_rows=50)

    def __init__(self) -> None:
        self.started = threading.Event()
        self.cancel_calls: list[str] = []
        self._cancelled = threading.Event()
        self.release = threading.Event()

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        self.started.set()
        deadline = time.monotonic() + 10  # safety net: a bug fails, never hangs
        while time.monotonic() < deadline:
            if self._cancelled.is_set():
                raise ConnectorError(ConnectorErrorKind.CANCELLED, "query cancelled")
            if self.release.wait(0.01):
                return QueryResult(
                    columns=[ColumnInfo(name="order_id", data_type="int")],
                    rows=[[1]],
                    row_count=1,
                    truncated=False,
                    elapsed_ms=1,
                    query_id=kw.get("query_id", "q"),
                )
        raise AssertionError("slow connector was never cancelled")

    def cancel_query(self, query_id: str) -> bool:
        self.cancel_calls.append(query_id)
        self._cancelled.set()
        return True


def make_executor(conn: Any, store_dir: Path) -> SafeExecutor:
    return SafeExecutor(conn, CATALOG, LocalArtifactStore(store_dir))


# -- token ------------------------------------------------------------------------------------
def test_first_reason_wins_and_checkpoint_raises() -> None:
    token = CancelToken()
    token.checkpoint()
    assert token.cancel(CancelReason.TIMEOUT, "after 5s") is True
    assert token.cancel(CancelReason.USER) is False
    assert token.reason is CancelReason.TIMEOUT
    with pytest.raises(Cancelled) as exc:
        token.checkpoint()
    assert exc.value.reason is CancelReason.TIMEOUT


def test_plain_event_set_reads_as_a_user_cancel() -> None:
    event = threading.Event()
    token = CancelToken(event)
    event.set()
    assert token.cancelled and token.reason is CancelReason.USER


def test_cancel_interrupts_only_operations_in_flight() -> None:
    token = CancelToken()
    calls: list[str] = []
    with token.track("sql", "done", lambda: calls.append("done")):
        pass  # finished before the cancel: must not be interrupted
    with token.track("sql", "q1", lambda: calls.append("q1")):
        token.cancel(CancelReason.USER)
    assert calls == ["q1"]
    assert [(i.kind, i.target, i.ok) for i in token.interrupted] == [("sql", "q1", True)]
    with pytest.raises(Cancelled), token.track("sql", "late"):
        pass


def test_a_failing_interrupter_is_recorded_not_raised() -> None:
    token = CancelToken()

    def boom() -> None:
        raise RuntimeError("cannot cancel")

    with token.track("sql", "q", boom):
        token.cancel(CancelReason.BUDGET)
    assert [i.ok for i in token.interrupted] == [False]


def test_on_cancel_runs_once_per_key_and_at_once_when_already_cancelled() -> None:
    token = CancelToken()
    calls: list[str] = []
    token.on_cancel("k", lambda: calls.append("a"))
    token.on_cancel("k", lambda: calls.append("b"))  # same key: ignored
    token.cancel(CancelReason.REPLAN)
    token.on_cancel("late", lambda: calls.append("late"))
    assert calls == ["a", "late"]


def test_ambient_token_and_checkpoint_helper() -> None:
    checkpoint()  # no scope: no-op
    token = CancelToken()
    with cancel_scope(token):
        assert current_token() is token
        checkpoint()
        token.cancel(CancelReason.USER)
        with pytest.raises(Cancelled):
            checkpoint()
    assert current_token() is None


# -- executor ---------------------------------------------------------------------------------
def run_in_thread(fn: Any) -> tuple[threading.Thread, list[Any]]:
    out: list[Any] = []

    def target() -> None:
        try:
            out.append(fn())
        except BaseException as exc:
            out.append(exc)

    th = threading.Thread(target=target)
    th.start()
    return th, out


@pytest.mark.parametrize("reason", [CancelReason.USER, CancelReason.TIMEOUT])
def test_executor_cancels_the_running_query_when_the_token_is_set(
    tmp_path: Path, reason: CancelReason
) -> None:
    conn = SlowConnector()
    ex = make_executor(conn, tmp_path / "a")
    token = CancelToken()

    def work() -> Any:
        with cancel_scope(token):
            return ex.execute(SQL, query_id="run-call1")

    th, out = run_in_thread(work)
    assert conn.started.wait(JOIN_S)
    token.cancel(reason)
    th.join(JOIN_S)
    assert not th.is_alive()
    assert conn.cancel_calls == ["run-call1"]  # cancelled at the connector, not abandoned
    assert isinstance(out[0], Cancelled) and out[0].reason is reason
    assert [(i.kind, i.target) for i in token.interrupted] == [("sql", "run-call1")]


def test_executor_without_a_token_is_unchanged(tmp_path: Path) -> None:
    conn = SlowConnector()
    conn.release.set()
    ex = make_executor(conn, tmp_path / "a")
    assert ex.execute(SQL).summary.row_count == 1
    assert conn.cancel_calls == []


def test_executor_refuses_to_start_a_query_for_a_cancelled_token(tmp_path: Path) -> None:
    conn = SlowConnector()
    ex = make_executor(conn, tmp_path / "a")
    token = CancelToken()
    token.cancel(CancelReason.USER)
    with cancel_scope(token), pytest.raises(Cancelled):
        ex.execute(SQL)
    assert not conn.started.is_set()


# -- sandbox ----------------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="no process groups")
def test_local_sandbox_kills_the_running_process_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_FLAG, "1")
    sb = LocalSubprocessSandbox(LocalArtifactStore(tmp_path / "a"))
    token = CancelToken()

    def work() -> Any:
        with cancel_scope(token):
            return sb.run("import time\ntime.sleep(60)\n", {}, limits(timeout_s=60.0))

    t0 = time.monotonic()
    th, out = run_in_thread(work)
    deadline = time.monotonic() + JOIN_S
    while not token._ops and time.monotonic() < deadline:  # the run registered itself
        time.sleep(0.01)
    token.cancel(CancelReason.USER)
    th.join(JOIN_S * 2)
    assert not th.is_alive()
    with out[0] as res:
        assert res.error_kind is ErrorKind.CANCELLED
    assert time.monotonic() - t0 < 20
    assert [i.kind for i in token.interrupted] == ["python"]
