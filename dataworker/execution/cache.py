"""Run-scoped cache of SQL results (ADA-191).

Parallel investigators of one run often ask the same question of the data (the schema probes, the
"count orders" query every hypothesis needs). `SqlResultCache` makes the second and later identical
query a lookup: the connector runs it and the artifact store writes it once, every asker gets the
same `ExecutionResult` (same artifact id).

* Key: scope (workspace + run) + connector fingerprint (which includes a data fingerprint when
  the connector has one, so changed source files invalidate entries) + the validated, normalized
  SQL + the effective row cap and head size (they change what the artifact holds). Two spellings of
  one query (case, whitespace, aliases the normalizer canonicalises) share an entry.
* Scope: one cache instance belongs to exactly one run of one workspace and its scope is part of
  every key, so a result can never be served to another run or workspace even if an instance is
  shared by mistake (`for_scope` makes a sibling that shares nothing).
* Single flight: concurrent identical requests run the query once; the others wait for the leader
  and take its result (same artifact id; the hit is reported as `coalesced`). The key carries the
  data fingerprint, so a request made after the source files changed never joins a flight that
  started on the old data. Rules of the wait:
  - a waiter never waits longer than `wait_timeout_s`: then it runs its own copy (the leader is
    neither cancelled nor told) and keeps the result if nothing is cached yet;
  - a waiter whose cancel token is set stops waiting (`Cancelled`); the leader is not affected;
  - if the leader fails or is cancelled, nothing is cached and no error is shared: the first
    waiter back becomes the new leader (a transient error or a cancel is not replayed to
    everybody);
  - a flight is removed when it ends, however it ends, so no per-key state outlives its query.
* Only successful results are cached. Bounded (`max_entries`, least recently used out).
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dataworker.connectors.base import Connector
from dataworker.execution.cancel import Cancelled, CancelReason, CancelToken, current_token

DEFAULT_MAX_ENTRIES = 256
DEFAULT_WAIT_TIMEOUT_S = 60.0  # the executor's own query timeout: waiting longer is pointless
_POLL_S = 0.05  # how often a waiter looks at its cancel token while it waits


def _data_fingerprint(connector: Connector) -> str:
    """The connector's `data_fingerprint()` (ADA-172) or "" if it has none or it fails."""
    fn = getattr(connector, "data_fingerprint", None)
    if not callable(fn):
        return ""
    try:
        return str(fn())
    except Exception:  # an unreadable source must not break execution
        return ""


def connector_fingerprint(connector: Connector) -> str:
    """Stable id of *what* the connector reads: a connector may expose `fingerprint` (a string or
    a callable returning one); otherwise it is derived from its class, kind, dialect and tables.
    Connectors with the same fingerprint are assumed to return the same rows for the same SQL."""
    custom = getattr(connector, "fingerprint", None)
    if callable(custom):
        custom = custom()
    if isinstance(custom, str) and custom:
        return custom
    caps = connector.capabilities
    try:
        tables = sorted(connector.list_tables())
    except Exception:  # an unreadable catalog must not break execution: key on the type only
        tables = []
    raw = "|".join(
        [
            f"{type(connector).__module__}.{type(connector).__qualname__}",
            caps.kind,
            caps.dialect,
            ",".join(tables),
            _data_fingerprint(connector),
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    waiters: int = 0  # callers currently waiting for this flight
    value: Any = None
    error: BaseException | None = None


@dataclass
class CacheStats:
    hits: int = 0  # answered from a finished entry
    shared: int = 0  # answered by waiting for a concurrent identical query (also counted in hits)
    misses: int = 0  # the query really ran
    failures: int = 0  # leaders that failed or were cancelled (nothing cached)
    wait_timeouts: int = 0  # waiters that gave up waiting and ran their own copy
    wait_cancelled: int = 0  # waiters that stopped waiting because their token was set
    evictions: int = 0


class SqlResultCache:
    """Thread-safe single-flight cache for one run of one workspace."""

    def __init__(
        self,
        *,
        run_id: str,
        workspace_id: str = "default",
        max_entries: int = DEFAULT_MAX_ENTRIES,
        wait_timeout_s: float | None = DEFAULT_WAIT_TIMEOUT_S,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if wait_timeout_s is not None and wait_timeout_s <= 0:
            raise ValueError("wait_timeout_s must be positive (or None to wait for the leader)")
        self.run_id = run_id
        self.workspace_id = workspace_id
        self.max_entries = max_entries
        self.wait_timeout_s = wait_timeout_s
        self._lock = threading.Lock()
        self._done: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._flights: dict[tuple[Any, ...], _Flight] = {}
        self.stats = CacheStats()
        self._fingerprints: dict[int, tuple[Connector, str]] = {}

    def fingerprint_of(self, connector: Connector) -> str:
        """`connector_fingerprint`, computed once per connector object for this cache. A connector
        that reports a `data_fingerprint` is re-checked on every call (stat-cheap) so a cached
        result never outlives a change of its source files."""
        if callable(getattr(connector, "data_fingerprint", None)):
            return connector_fingerprint(connector)
        with self._lock:
            known = self._fingerprints.get(id(connector))
        if known is not None and known[0] is connector:
            return known[1]
        fp = connector_fingerprint(connector)
        with self._lock:
            self._fingerprints[id(connector)] = (connector, fp)
        return fp

    @property
    def scope(self) -> str:
        return f"{self.workspace_id}/{self.run_id}"

    def for_scope(self, *, run_id: str, workspace_id: str | None = None) -> SqlResultCache:
        """A new, empty cache for another run (nothing is shared with this one)."""
        return SqlResultCache(
            run_id=run_id,
            workspace_id=workspace_id if workspace_id is not None else self.workspace_id,
            max_entries=self.max_entries,
            wait_timeout_s=self.wait_timeout_s,
        )

    def key(self, fingerprint: str, normalized_sql: str, *shape: Any) -> tuple[Any, ...]:
        return (self.scope, fingerprint, normalized_sql, *shape)

    def __len__(self) -> int:
        with self._lock:
            return len(self._done)

    def peek(self, key: tuple[Any, ...]) -> Any | None:
        with self._lock:
            return self._done.get(key)

    def waiting(self) -> int:
        """Callers waiting right now for a flight of someone else."""
        with self._lock:
            return sum(f.waiters for f in self._flights.values())

    def in_flight(self) -> int:
        """Queries running right now (a flight exists only while its leader computes)."""
        with self._lock:
            return len(self._flights)

    def get_or_compute[T](
        self,
        key: tuple[Any, ...],
        compute: Callable[[], T],
        *,
        token: CancelToken | None = None,
        on_hit: Callable[[T, bool], None] | None = None,
    ) -> T:
        """The cached value for `key`, computing it (once, even under concurrency) if absent.

        `token` (default: the ambient `current_token()`) ends a wait for another caller's flight
        with `Cancelled`. `on_hit(value, coalesced)` is called for every answer that did not run
        `compute` here; `coalesced` is True when it came from waiting for a concurrent identical
        query (a finished entry: False).
        """
        if key and key[0] != self.scope:  # a key built for another run/workspace
            raise ValueError("cache key belongs to another scope")
        token = token if token is not None else current_token()
        while True:
            if token is not None:
                token.checkpoint()
            hit: tuple[Any, bool] | None = None
            leader = False
            with self._lock:
                if key in self._done:
                    self._done.move_to_end(key)
                    self.stats.hits += 1
                    hit = (self._done[key], False)
                    flight = _Flight()  # unused: the entry exists
                elif (known := self._flights.get(key)) is not None:
                    flight = known
                else:
                    leader = True
                    flight = self._flights[key] = _Flight()
                    self.stats.misses += 1
            if hit is not None:
                if on_hit is not None:
                    on_hit(hit[0], False)
                return hit[0]  # type: ignore[no-any-return]
            if leader:
                return self._lead(key, flight, compute)
            with self._lock:
                flight.waiters += 1
            try:
                outcome = self._wait(flight, token)
            finally:
                with self._lock:
                    flight.waiters -= 1
            if outcome == "timeout":
                return self._compute_alone(key, compute)
            if flight.error is None:
                with self._lock:
                    self.stats.hits += 1
                    self.stats.shared += 1
                if on_hit is not None:
                    on_hit(flight.value, True)
                return flight.value  # type: ignore[no-any-return]
            # the leader failed or was cancelled: loop; the first waiter back becomes the leader

    def _wait(self, flight: _Flight, token: CancelToken | None) -> str:
        """Wait for the flight: "done", "timeout", or raise `Cancelled` (this caller's token)."""
        timeout = self.wait_timeout_s
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if token is None and deadline is None:
                flight.done.wait()
                return "done"
            step = _POLL_S if token is not None else None
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                step = left if step is None else min(step, left)
            if flight.done.wait(step):
                return "done"
            if token is not None and token.cancelled:
                with self._lock:
                    self.stats.wait_cancelled += 1
                raise Cancelled(token.reason or CancelReason.USER, "stopped waiting for a query")
        if flight.done.is_set():
            return "done"
        with self._lock:
            self.stats.wait_timeouts += 1
        return "timeout"

    def _compute_alone[T](self, key: tuple[Any, ...], compute: Callable[[], T]) -> T:
        """A waiter that timed out: run its own copy; the result is kept if none is cached yet.
        It registers no flight (the original leader still owns it), so it leaves nothing behind."""
        with self._lock:
            self.stats.misses += 1
        value = compute()
        with self._lock:
            if key not in self._done:
                self._store(key, value)
        return value

    def _store(self, key: tuple[Any, ...], value: Any) -> None:
        self._done[key] = value
        self._done.move_to_end(key)
        while len(self._done) > self.max_entries:
            self._done.popitem(last=False)
            self.stats.evictions += 1

    def _lead[T](self, key: tuple[Any, ...], flight: _Flight, compute: Callable[[], T]) -> T:
        try:
            value = compute()
        except BaseException as exc:
            with self._lock:
                self.stats.failures += 1
                if self._flights.get(key) is flight:
                    del self._flights[key]
            flight.error = exc
            flight.done.set()
            raise
        with self._lock:
            self._store(key, value)
            if self._flights.get(key) is flight:
                del self._flights[key]
        flight.value = value
        flight.done.set()
        return value


__all__ = ["CacheStats", "SqlResultCache", "connector_fingerprint"]
