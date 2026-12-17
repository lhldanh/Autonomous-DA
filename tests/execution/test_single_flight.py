"""Single flight of the shared result cache: concurrent identical queries run once, with
waiter / leader failure, cancel and timeout rules. Fake connector, threads, events (no sleeps as
synchronisation; the only waits are on events with a generous deadline)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest

from dataworker.connectors import ConnectorError, ErrorKind, QueryResult
from dataworker.db.models import EventType
from dataworker.eval.offline import SimConnector
from dataworker.events import InMemoryEventSink
from dataworker.execution import ExecutionResult, SafeExecutor, SqlResultCache
from dataworker.execution.cancel import Cancelled, CancelReason, CancelToken, cancel_scope
from dataworker.execution.executor import EVENT_SQL_CACHE_HIT
from dataworker.sql import SchemaCatalog
from dataworker.tools.memory_store import InMemoryArtifactStore

COUNT = "SELECT COUNT(*) AS n FROM orders"
DEADLINE = 10.0


class GatedConnector(SimConnector):
    """The first `gated` statements block on `release` until it is set (or the statement is
    cancelled), after announcing themselves on `entered`; later ones run straight through.
    `fail_first` makes the gated statement raise a transient error once released."""

    def __init__(self, *, gated: int = 1, fail_first: bool = False) -> None:
        super().__init__()
        self.gated = gated
        self.fail_first = fail_first
        self.release = threading.Event()
        self.entered = threading.Event()
        self.version = "v1"
        self._n = 0
        self._cancelled: set[str] = set()

    def data_fingerprint(self) -> str:
        return self.version

    def cancel_query(self, query_id: str) -> bool:
        self._cancelled.add(query_id)
        self.release.set()
        return True

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        with self._lock:
            self._n += 1
            n = self._n
        if n <= self.gated:
            self.entered.set()
            assert self.release.wait(DEADLINE), "the test never released the query"
            if kw.get("query_id") in self._cancelled:
                with self._lock:
                    self.sqls.append(sql)
                raise ConnectorError(ErrorKind.CANCELLED, "cancelled")
            if self.fail_first and n == 1:
                with self._lock:
                    self.sqls.append(sql)
                raise ConnectorError(ErrorKind.SOURCE_UNAVAILABLE, "transient")
        return super().execute_query(sql, **kw)


class Rig:
    def __init__(
        self, conn: SimConnector, *, wait_timeout_s: float | None = 30.0, sink: bool = True
    ) -> None:
        self.conn: Any = conn
        self.sink = InMemoryEventSink()
        self.cache = SqlResultCache(run_id="run-sf", wait_timeout_s=wait_timeout_s)
        self.ex = SafeExecutor(
            conn,
            SchemaCatalog.from_connector(conn),
            InMemoryArtifactStore(),
            result_cache=self.cache,
            event_sink=self.sink if sink else None,
        )
        self.results: dict[str, ExecutionResult] = {}
        self.errors: dict[str, BaseException] = {}
        self.threads: list[threading.Thread] = []

    def start(
        self, name: str, sql: str = COUNT, token: CancelToken | None = None, **kw: Any
    ) -> threading.Thread:
        def work() -> None:
            try:
                with cancel_scope(token):
                    self.results[name] = self.ex.execute(sql, **kw)
            except BaseException as exc:
                self.errors[name] = exc

        t = threading.Thread(target=work, name=f"sf-{name}")
        self.threads.append(t)
        t.start()
        return t

    def join(self) -> None:
        for t in self.threads:
            t.join(DEADLINE)
            assert not t.is_alive()

    def hits(self) -> list[dict[str, Any]]:
        return [
            e.payload
            for e in self.sink.list_events("run-sf")
            if e.payload.get("kind") == EVENT_SQL_CACHE_HIT
        ]


def until(cond: Callable[[], bool]) -> None:
    """Block until `cond` holds (checked on a short event wait, bounded by DEADLINE)."""
    gate = threading.Event()
    for _ in range(int(DEADLINE / 0.002)):
        if cond():
            return
        gate.wait(0.002)
    raise AssertionError("condition never held")


@pytest.mark.parametrize("n", [2, 8])
def test_concurrent_identical_queries_run_the_connector_once(n: int) -> None:
    rig = Rig(GatedConnector())
    rig.start("leader")
    assert rig.conn.entered.wait(DEADLINE)
    for i in range(n - 1):
        rig.start(f"w{i}")
    until(lambda: rig.cache.waiting() == n - 1)  # everyone is on the one flight
    assert rig.cache.in_flight() == 1
    rig.conn.release.set()
    rig.join()

    assert not rig.errors
    assert len(rig.conn.sqls) == 1
    assert len({r.artifact_id for r in rig.results.values()}) == 1 and len(rig.results) == n
    hits = rig.hits()
    assert len(hits) == n - 1 and all(h["coalesced"] is True for h in hits)
    assert {h["artifact_id"] for h in hits} == {rig.results["leader"].artifact_id}
    assert rig.cache.stats.shared == n - 1 and rig.cache.stats.misses == 1
    assert rig.cache.in_flight() == 0 and rig.cache.waiting() == 0  # nothing left per key

    rig.start("late")  # a finished entry is a plain hit: same artifact, coalesced false
    rig.join()
    assert rig.results["late"].artifact_id == rig.results["leader"].artifact_id
    assert rig.hits()[-1]["coalesced"] is False and len(rig.conn.sqls) == 1


def test_different_queries_run_in_parallel() -> None:
    class Overlap(SimConnector):
        """Each statement waits until all three are inside the connector at once."""

        def __init__(self) -> None:
            super().__init__()
            self.barrier = threading.Barrier(3, timeout=DEADLINE)

        def execute_query(self, sql: str, **kw: Any) -> QueryResult:
            self.barrier.wait()  # raises BrokenBarrierError if they were serialised
            return super().execute_query(sql, **kw)

    rig = Rig(Overlap())
    for i, sql in enumerate([COUNT, "SELECT status FROM orders", "SELECT customer_id FROM orders"]):
        rig.start(f"q{i}", sql)
    rig.join()
    assert not rig.errors and len(rig.conn.sqls) == 3
    assert len({r.artifact_id for r in rig.results.values()}) == 3
    assert rig.hits() == [] and rig.cache.in_flight() == 0


def test_leader_failure_is_not_shared_and_a_waiter_becomes_the_leader() -> None:
    rig = Rig(GatedConnector(fail_first=True))
    rig.start("leader")
    assert rig.conn.entered.wait(DEADLINE)
    rig.start("w1")
    rig.start("w2")
    until(lambda: rig.cache.waiting() == 2)
    rig.conn.release.set()
    rig.join()

    assert set(rig.errors) == {"leader"}  # the leader alone sees its error
    assert set(rig.results) == {"w1", "w2"}
    assert rig.results["w1"].artifact_id == rig.results["w2"].artifact_id
    assert len(rig.conn.sqls) == 2  # the failed run plus the new leader's run
    assert len(rig.cache) == 1  # the error was not cached
    assert rig.cache.stats.failures == 1
    # one waiter led, the other coalesced onto the new leader
    assert [h["coalesced"] for h in rig.hits()] == [True]
    assert rig.cache.in_flight() == 0


def test_a_cancelled_waiter_stops_waiting_and_the_leader_carries_on() -> None:
    rig = Rig(GatedConnector())
    leader_token, waiter_token = CancelToken(), CancelToken()
    rig.start("leader", token=leader_token)
    assert rig.conn.entered.wait(DEADLINE)
    rig.start("waiter", token=waiter_token)
    rig.start("other")
    until(lambda: rig.cache.waiting() == 2)

    waiter_token.cancel(CancelReason.REPLAN, "not needed")
    until(lambda: "waiter" in rig.errors)  # it left while the leader is still running
    assert isinstance(rig.errors["waiter"], Cancelled)
    assert rig.errors["waiter"].reason is CancelReason.REPLAN
    assert not leader_token.cancelled and rig.conn.sqls == []  # the leader was not touched
    assert rig.cache.in_flight() == 1 and rig.cache.stats.wait_cancelled == 1

    rig.conn.release.set()
    rig.join()
    assert set(rig.errors) == {"waiter"}
    assert rig.results["leader"].artifact_id == rig.results["other"].artifact_id
    assert len(rig.conn.sqls) == 1
    assert rig.cache.in_flight() == 0 and rig.cache.waiting() == 0


def test_a_cancelled_leader_hands_the_flight_to_a_waiter() -> None:
    rig = Rig(GatedConnector())
    leader_token = CancelToken()
    rig.start("leader", token=leader_token)
    assert rig.conn.entered.wait(DEADLINE)
    rig.start("w1")
    rig.start("w2")
    until(lambda: rig.cache.waiting() == 2)

    leader_token.cancel(CancelReason.TIMEOUT)  # cancels its query at the connector
    rig.join()
    assert set(rig.errors) == {"leader"} and isinstance(rig.errors["leader"], Cancelled)
    assert set(rig.results) == {"w1", "w2"}  # neither waiter inherited the cancel
    assert rig.results["w1"].artifact_id == rig.results["w2"].artifact_id
    assert len(rig.conn.sqls) == 2  # the cancelled statement and the new leader's
    assert len(rig.cache) == 1 and rig.cache.in_flight() == 0
    assert [h["coalesced"] for h in rig.hits()] == [True]


def test_a_waiter_that_times_out_runs_its_own_copy() -> None:
    rig = Rig(GatedConnector(), wait_timeout_s=0.05)
    leader_token = CancelToken()
    rig.start("leader", token=leader_token)
    assert rig.conn.entered.wait(DEADLINE)
    rig.start("waiter").join(DEADLINE)  # gives up after 50 ms and runs the query itself

    assert "waiter" in rig.results and not rig.errors
    assert rig.cache.stats.wait_timeouts == 1 and len(rig.conn.sqls) == 1
    assert not leader_token.cancelled and rig.cache.in_flight() == 1  # leader still running
    assert rig.hits() == []  # not a coalesced answer

    rig.conn.release.set()
    rig.join()
    assert not rig.errors and len(rig.conn.sqls) == 2
    assert rig.cache.in_flight() == 0 and rig.cache.waiting() == 0 and len(rig.cache) == 1


def test_a_changed_data_fingerprint_never_joins_a_flight_on_the_old_data() -> None:
    conn = GatedConnector()
    rig = Rig(conn)
    rig.start("old")
    assert conn.entered.wait(DEADLINE)
    conn.version = "v2"  # the source files changed while the first query is running
    rig.start("new").join(DEADLINE)  # runs on its own; the first one is still held
    assert "new" in rig.results and len(conn.sqls) == 1
    assert rig.cache.in_flight() == 1 and rig.cache.waiting() == 0
    conn.release.set()
    rig.join()
    assert rig.results["old"].artifact_id != rig.results["new"].artifact_id
    assert len(conn.sqls) == 2 and rig.hits() == [] and rig.cache.in_flight() == 0


def test_get_or_compute_cleans_up_when_compute_raises_and_validates_timeout() -> None:
    cache = SqlResultCache(run_id="r")

    def boom() -> int:
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        cache.get_or_compute(cache.key("f", "q"), boom)
    assert cache.in_flight() == 0 and len(cache) == 0
    assert cache.get_or_compute(cache.key("f", "q"), lambda: 3) == 3
    with pytest.raises(ValueError):
        SqlResultCache(run_id="r", wait_timeout_s=0)
    assert SqlResultCache(run_id="r").for_scope(run_id="r2").wait_timeout_s == 60.0


def test_cache_hits_are_events_tagged_to_the_asking_agent() -> None:
    from dataworker.events import agent_scope

    rig = Rig(SimConnector())
    rig.ex.execute(COUNT)
    with agent_scope("agent-7"):
        rig.ex.execute(COUNT)
    [event] = [e for e in rig.sink.list_events("run-sf") if e.event_type is EventType.TOOL_RESULT]
    assert event.agent_run_id == "agent-7" and event.payload["coalesced"] is False
