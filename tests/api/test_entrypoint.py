from __future__ import annotations

import importlib
import sys

from fastapi.testclient import TestClient


def test_default_app_imports_and_serves_health_without_postgres(monkeypatch):
    # No database is reachable here: the import and /healthz must not need one.
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://nobody:x@127.0.0.1:1/none")
    for name in [m for m in sys.modules if m.startswith("dataworker.api")]:
        del sys.modules[name]
    api = importlib.import_module("dataworker.api")
    client = TestClient(api.app)
    assert client.get("/healthz").json()["status"] == "ok"
    assert api.app is api.app
    assert {r.path for r in api.app.routes if hasattr(r, "path")} >= {  # type: ignore[attr-defined]
        "/runs",
        "/runs/{run_id}",
        "/runs/{run_id}/events",
    }
