"""Replay sessions: ids, a global and a per-client cap on unfinished sessions, and a TTL.

A session is only a `ReplayEngine` over an already loaded fixture: creating one touches no model,
database or data source, and costs a few kilobytes. The caps bound how many *unfinished* replays
(running or waiting for an answer) exist at once; finished sessions stay readable (report,
artifacts) until their TTL, with a hard bound on how many are kept.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from dataworker.replay.engine import SPEEDS, Clock, ReplayEngine
from dataworker.replay.store import ReplayFixture

SESSION_PREFIX = "rp_"


class SessionRefused(Exception):
    """Creating a session was refused. `code` is stable; `retry_after` is in seconds."""

    def __init__(self, code: str, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class UnknownSpeed(ValueError):
    pass


@dataclass(frozen=True)
class SessionLimits:
    max_active: int = 50  # unfinished sessions, all clients
    max_active_per_client: int = 3
    ttl_s: float = 1800.0  # from creation
    max_stored: int = 500  # sessions kept at all (finished ones are evicted oldest first)


@dataclass
class ReplaySession:
    id: str
    fixture: ReplayFixture
    engine: ReplayEngine
    client: str
    speed: str
    created: float
    expires: float


def _new_id() -> str:
    return SESSION_PREFIX + secrets.token_hex(12)


class ReplaySessions:
    def __init__(
        self,
        limits: SessionLimits | None = None,
        *,
        clock: Clock = time.monotonic,
        id_factory: Callable[[], str] = _new_id,
    ) -> None:
        self.limits = limits or SessionLimits()
        self.clock = clock
        self._new_id = id_factory
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, ReplaySession] = OrderedDict()

    @staticmethod
    def is_session_id(run_id: str) -> bool:
        return run_id.startswith(SESSION_PREFIX)

    def _purge(self, now: float) -> None:
        for sid in [s.id for s in self._sessions.values() if s.expires <= now]:
            del self._sessions[sid]

    def _unfinished(self, s: ReplaySession) -> bool:
        return s.engine.snapshot().status in ("running", "paused")

    def create(self, fixture: ReplayFixture, speed: str, client: str) -> ReplaySession:
        if speed not in SPEEDS:
            raise UnknownSpeed(f"speed must be one of {sorted(SPEEDS)}")
        lim = self.limits
        with self._lock:
            now = self.clock()
            self._purge(now)
            live = [s for s in self._sessions.values() if self._unfinished(s)]
            if len(live) >= lim.max_active:
                raise SessionRefused(
                    "replay_busy", "too many replays are running; try again shortly", 5.0
                )
            if sum(1 for s in live if s.client == client) >= lim.max_active_per_client:
                raise SessionRefused(
                    "too_many_sessions",
                    "you already have the maximum number of running replays; let one finish",
                    10.0,
                )
            while len(self._sessions) >= lim.max_stored:
                victim = next(
                    (s.id for s in self._sessions.values() if not self._unfinished(s)), None
                )
                if victim is None:
                    raise SessionRefused("replay_busy", "the replay server is full", 30.0)
                del self._sessions[victim]
            sid = self._new_id()
            session = ReplaySession(
                id=sid,
                fixture=fixture,
                engine=ReplayEngine(fixture.script, speed=SPEEDS[speed], clock=self.clock),
                client=client,
                speed=speed,
                created=now,
                expires=now + lim.ttl_s,
            )
            self._sessions[sid] = session
            return session

    def get(self, session_id: str) -> ReplaySession | None:
        with self._lock:
            self._purge(self.clock())
            return self._sessions.get(session_id)

    def remaining_s(self, session: ReplaySession) -> float:
        return max(session.expires - self.clock(), 0.0)

    def __len__(self) -> int:
        with self._lock:
            self._purge(self.clock())
            return len(self._sessions)
