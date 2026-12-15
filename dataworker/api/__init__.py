"""HTTP API: runs, SSE events, cancel, answer, artifacts. See docs/api.md.

``uvicorn dataworker.api:app`` serves the real runtime (Postgres + Spark + model). The app and
its dependencies are built on first access and no connection is opened at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dataworker.api.memory import InMemoryRunManager
from dataworker.api.models import RunOptions
from dataworker.api.ratelimit import InMemoryRateLimiter, RateLimiter
from dataworker.api.server import create_app
from dataworker.api.service import ApiDeps, ThreadRunner
from dataworker.api.settings import ApiSettings

__all__ = [
    "ApiDeps",
    "ApiSettings",
    "InMemoryRateLimiter",
    "InMemoryRunManager",
    "RateLimiter",
    "RunOptions",
    "ThreadRunner",
    "create_app",
]

if TYPE_CHECKING:
    from fastapi import FastAPI

    app: FastAPI

_app: Any = None


def __getattr__(name: str) -> Any:
    global _app
    if name == "app":
        if _app is None:
            from dataworker.api.runtime import create_default_app

            _app = create_default_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
