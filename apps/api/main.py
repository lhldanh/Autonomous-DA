"""Container entrypoint (``uvicorn apps.api.main:app``): the app lives in `dataworker.api`."""

from dataworker.api import app

__all__ = ["app"]
