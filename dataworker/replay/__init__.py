"""Replay of recorded runs for the public demo: no model, database or data source involved.

`FixtureStore` (curated, validated fixtures) -> `Script` -> `ReplayEngine` (timed event stream) ->
`ReplaySessions` (ids, caps, TTL). The HTTP side is `dataworker/api/replay.py`. See docs/replay.md.
"""

from dataworker.replay.engine import (
    SPEEDS,
    NotWaitingForAnswer,
    ReplayEngine,
    Snapshot,
    match_option,
)
from dataworker.replay.guard import BodyLimitMiddleware, SecurityHeadersMiddleware, console_csp
from dataworker.replay.sessions import (
    ReplaySession,
    ReplaySessions,
    SessionLimits,
    SessionRefused,
    UnknownSpeed,
)
from dataworker.replay.store import (
    CatalogEntry,
    FixtureError,
    FixtureStore,
    Pause,
    ReplayFixture,
    Script,
    Step,
    build_script,
)

__all__ = [
    "SPEEDS",
    "BodyLimitMiddleware",
    "CatalogEntry",
    "FixtureError",
    "FixtureStore",
    "NotWaitingForAnswer",
    "Pause",
    "ReplayEngine",
    "ReplayFixture",
    "ReplaySession",
    "ReplaySessions",
    "Script",
    "SecurityHeadersMiddleware",
    "SessionLimits",
    "SessionRefused",
    "Snapshot",
    "Step",
    "UnknownSpeed",
    "build_script",
    "console_csp",
    "match_option",
]
