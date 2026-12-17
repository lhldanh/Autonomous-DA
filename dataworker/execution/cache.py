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
  and take its result. If the leader fails, nothing is cached and a waiter retries as the new
  leader (a transient error is not replayed to everybody).
* Only successful results are cached. Bounded (`max_entries`, least recently used out).
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dataworker.connectors.base import Connector

DEFAULT_MAX_ENTRIES = 256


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
    value: Any = None
    error: BaseException | None = None


@dataclass
class CacheStats:
    hits: int = 0  # answered from a finished entry
    shared: int = 0  # answered by waiting for a concurrent identical query (also counted in hits)
    misses: int = 0  # the query really ran
    failures: int = 0  # leaders that failed (nothing cached)
    evictions: int = 0


class SqlResultCache:
    """Thread-safe single-flight cache for one run of one workspace."""

    def __init__(
        self,
        *,
        run_id: str,
        workspace_id: str = "default",
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.run_id = run_id
        self.workspace_id = workspace_id
        self.max_entries = max_entries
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
        )

    def key(self, fingerprint: str, normalized_sql: str, *shape: Any) -> tuple[Any, ...]:
        return (self.scope, fingerprint, normalized_sql, *shape)

    def __len__(self) -> int:
        with self._lock:
            return len(self._done)

    def peek(self, key: tuple[Any, ...]) -> Any | None:
        with self._lock:
            return self._done.get(key)

    def get_or_compute[T](self, key: tuple[Any, ...], compute: Callable[[], T]) -> T:
        """The cached value for `key`, computing it (once, even under concurrency) if absent."""
        if key and key[0] != self.scope:  # a key built for another run/workspace
            raise ValueError("cache key belongs to another scope")
        while True:
            with self._lock:
                if key in self._done:
                    self._done.move_to_end(key)
                    self.stats.hits += 1
                    return self._done[key]  # type: ignore[no-any-return]
                flight = self._flights.get(key)
                leader = flight is None
                if flight is None:
                    flight = self._flights[key] = _Flight()
                    self.stats.misses += 1
            if leader:
                return self._lead(key, flight, compute)
            flight.done.wait()
            if flight.error is None:
                with self._lock:
                    self.stats.hits += 1
                    self.stats.shared += 1
                return flight.value  # type: ignore[no-any-return]
            # the leader failed: loop; the first waiter back becomes the new leader

    def _lead[T](self, key: tuple[Any, ...], flight: _Flight, compute: Callable[[], T]) -> T:
        try:
            value = compute()
        except BaseException as exc:
            with self._lock:
                self.stats.failures += 1
                self._flights.pop(key, None)
            flight.error = exc
            flight.done.set()
            raise
        with self._lock:
            self._done[key] = value
            self._done.move_to_end(key)
            while len(self._done) > self.max_entries:
                self._done.popitem(last=False)
                self.stats.evictions += 1
            self._flights.pop(key, None)
        flight.value = value
        flight.done.set()
        return value


__all__ = ["CacheStats", "SqlResultCache", "connector_fingerprint"]
