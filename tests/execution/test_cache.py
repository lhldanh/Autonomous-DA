"""Run-scoped SQL result cache (ADA-191): hits, single flight under threads, isolation."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from dataworker.connectors import ConnectorError, ErrorKind, QueryResult
from dataworker.eval.offline import SimConnector
from dataworker.execution import (
    ExecutionError,
    ExecutionLimits,
    ExecutionResult,
    SafeExecutor,
    SqlResultCache,
    connector_fingerprint,
)
from dataworker.execution.artifacts import ArtifactRef, Provenance
from dataworker.sql import SchemaCatalog
from dataworker.tools.memory_store import InMemoryArtifactStore

COUNT = "SELECT COUNT(*) AS n FROM orders"


class CountingStore(InMemoryArtifactStore):
    def __init__(self) -> None:
        super().__init__()
        self.puts = 0

    def put(self, table: Any, provenance: Provenance) -> ArtifactRef:
        self.puts += 1
        return super().put(table, provenance)


class FlakyConnector(SimConnector):
    """Fails the first `fail_first` statements (after the latency, so waiters pile up)."""

    def __init__(self, fail_first: int, **kw: Any) -> None:
        super().__init__(**kw)
        self.fail_first = fail_first
        self._n = 0

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        with self._lock:
            self._n += 1
            n = self._n
        if n <= self.fail_first:
            time.sleep(self.query_latency_s)
            with self._lock:
                self.sqls.append(sql)
            raise ConnectorError(ErrorKind.SOURCE_UNAVAILABLE, "transient")
        return super().execute_query(sql, **kw)


def make(
    conn: SimConnector | None = None,
    cache: SqlResultCache | None = None,
    store: CountingStore | None = None,
    limits: ExecutionLimits | None = None,
) -> tuple[SafeExecutor, SimConnector, CountingStore]:
    conn = conn or SimConnector()
    store = store or CountingStore()
    ex = SafeExecutor(
        conn,
        SchemaCatalog.from_connector(conn),
        store,
        limits,
        result_cache=cache if cache is not None else SqlResultCache(run_id="run-a"),
    )
    return ex, conn, store


def test_identical_query_runs_and_is_stored_once() -> None:
    ex, conn, store = make()
    a = ex.execute(COUNT)
    b = ex.execute("select   count(*)  as n\nfrom orders")  # same query, other spelling
    assert a.artifact_id == b.artifact_id
    assert len(conn.sqls) == 1 and store.puts == 1
    assert ex.result_cache is not None and ex.result_cache.stats.hits == 1


def test_without_a_cache_every_call_runs() -> None:
    conn, store = SimConnector(), CountingStore()
    ex = SafeExecutor(conn, SchemaCatalog.from_connector(conn), store)
    assert ex.result_cache is None
    assert ex.execute(COUNT).artifact_id != ex.execute(COUNT).artifact_id
    assert len(conn.sqls) == 2 and store.puts == 2


def test_different_sql_row_cap_and_preview_are_separate_entries() -> None:
    cache = SqlResultCache(run_id="run-a")
    ex, conn, _ = make(cache=cache)
    ids = {
        ex.execute(COUNT).artifact_id,
        ex.execute("SELECT status FROM orders").artifact_id,
        ex.execute("SELECT status FROM orders", preview=True).artifact_id,  # LIMIT enforced
    }
    assert len(ids) == 3
    ex2 = SafeExecutor(
        conn,
        ex.catalog,
        ex.store,
        ExecutionLimits(row_cap=2),
        result_cache=cache,
    )
    capped = ex2.execute("SELECT status FROM orders")
    assert capped.artifact_id not in ids and capped.summary.row_count == 2


@pytest.mark.parametrize("threads", [2, 16])
def test_concurrent_identical_queries_hit_connector_and_store_once(threads: int) -> None:
    ex, conn, store = make(SimConnector(query_latency_s=0.15))
    start = threading.Barrier(threads)
    out: list[ExecutionResult] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            start.wait()
            out.append(ex.execute(COUNT))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    pool = [threading.Thread(target=work) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    assert not errors
    assert len({r.artifact_id for r in out}) == 1 and len(out) == threads
    assert len(conn.sqls) == 1 and store.puts == 1
    stats = ex.result_cache.stats  # type: ignore[union-attr]
    assert stats.misses == 1 and stats.hits == threads - 1 and stats.shared >= 1


def test_concurrent_distinct_queries_run_in_parallel_each_once() -> None:
    ex, conn, store = make(SimConnector(query_latency_s=0.2))
    sqls = [COUNT, "SELECT status FROM orders", "SELECT customer_id FROM orders"]
    t0 = time.monotonic()
    results: dict[str, list[str]] = {s: [] for s in sqls}

    def work(sql: str) -> None:
        results[sql].append(ex.execute(sql).artifact_id)

    pool = [threading.Thread(target=work, args=(s,)) for s in sqls for _ in range(4)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    elapsed = time.monotonic() - t0
    assert len(conn.sqls) == 3
    assert store.puts == 3
    assert all(len(set(ids)) == 1 and len(ids) == 4 for ids in results.values())
    assert elapsed < 0.2 * 3  # the three different queries overlapped (not 3 x 0.2 s in a row)


def test_a_failed_query_is_not_cached_and_a_waiter_retries_as_the_new_leader() -> None:
    conn = FlakyConnector(fail_first=1, query_latency_s=0.15)
    ex, _, store = make(conn)
    start = threading.Barrier(4)
    ok: list[str] = []
    failed: list[ExecutionError] = []

    def work() -> None:
        start.wait()
        try:
            ok.append(ex.execute(COUNT).artifact_id)
        except ExecutionError as exc:
            failed.append(exc)

    pool = [threading.Thread(target=work) for _ in range(4)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    assert len(failed) == 1  # only the leader saw its own error
    assert len(ok) == 3 and len(set(ok)) == 1
    assert len(conn.sqls) == 2 and store.puts == 1  # one failed run, one good run
    assert len(ex.result_cache) == 1  # type: ignore[arg-type]
    assert ex.execute(COUNT).artifact_id == ok[0]  # now a plain hit


def test_never_crosses_runs_or_workspaces() -> None:
    conn, store = SimConnector(), CountingStore()
    catalog = SchemaCatalog.from_connector(conn)
    a = SqlResultCache(run_id="run-a", workspace_id="ws1")
    b = a.for_scope(run_id="run-b")  # same workspace, other run
    c = SqlResultCache(run_id="run-a", workspace_id="ws2")  # same run id, other workspace
    ids = [
        SafeExecutor(conn, catalog, store, result_cache=cache).execute(COUNT).artifact_id
        for cache in (a, b, c)
    ]
    assert len(set(ids)) == 3 and len(conn.sqls) == 3
    assert {a.scope, b.scope, c.scope} == {"ws1/run-a", "ws1/run-b", "ws2/run-a"}
    # a key built for another scope is refused, even on a shared instance
    foreign = b.key("fp", "SELECT 1")
    with pytest.raises(ValueError, match="another scope"):
        a.get_or_compute(foreign, lambda: 1)
    assert len(a) == 1 and len(b) == 1 and len(c) == 1


def test_connector_fingerprint_separates_different_sources() -> None:
    class Other(SimConnector):
        fingerprint = "other-warehouse"

    same_a, same_b, other = SimConnector(), SimConnector(), Other()
    assert connector_fingerprint(same_a) == connector_fingerprint(same_b)
    assert connector_fingerprint(other) == "other-warehouse"
    cache = SqlResultCache(run_id="r")
    store = CountingStore()
    r1 = SafeExecutor(
        same_a, SchemaCatalog.from_connector(same_a), store, result_cache=cache
    ).execute(COUNT)
    r2 = SafeExecutor(
        other, SchemaCatalog.from_connector(other), store, result_cache=cache
    ).execute(COUNT)
    assert r1.artifact_id != r2.artifact_id  # same SQL, different connector: no sharing


def test_least_recently_used_entry_is_evicted() -> None:
    cache = SqlResultCache(run_id="r", max_entries=2)
    calls: list[str] = []

    def get(name: str) -> str:
        return cache.get_or_compute(cache.key("fp", name), lambda: calls.append(name) or name)

    for name in ("a", "b", "a", "c"):  # c evicts b (a was used more recently)
        get(name)
    assert len(cache) == 2 and cache.stats.evictions == 1
    get("a")  # still cached
    get("b")  # recomputed
    assert calls == ["a", "b", "c", "b"]
    with pytest.raises(ValueError):
        SqlResultCache(run_id="r", max_entries=0)


def test_get_or_compute_single_flight_without_an_executor() -> None:
    cache = SqlResultCache(run_id="r")
    gate = threading.Event()
    runs = 0
    lock = threading.Lock()

    def compute() -> int:
        nonlocal runs
        with lock:
            runs += 1
        gate.wait(2)
        return 7

    got: list[int] = []
    pool = [
        threading.Thread(
            target=lambda: got.append(cache.get_or_compute(cache.key("f", "q"), compute))
        )
        for _ in range(8)
    ]
    for t in pool:
        t.start()
    time.sleep(0.1)  # all eight are waiting on the one flight
    gate.set()
    for t in pool:
        t.join()
    assert got == [7] * 8 and runs == 1
