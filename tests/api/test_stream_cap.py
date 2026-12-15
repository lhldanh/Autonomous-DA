"""SEC-10: concurrent SSE streams are capped globally and per client, and slots never leak.

The test client buffers a whole response, so open-ended streams are driven through the raw ASGI
interface: each one is a task that stays open until the test sends `http.disconnect`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from dataworker.api import ApiSettings
from tests.api.conftest import OBJECTIVE, Env


class Stream:
    def __init__(self, app: Any, path: str, ip: str) -> None:
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = b""
        self._started = asyncio.Event()
        self._disconnect = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"host", b"t")],
            "client": (ip, 1234),
            "server": ("t", 80),
        }

        async def receive() -> dict[str, Any]:
            await self._disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                self.status = msg["status"]
                self.headers = {k.decode().lower(): v.decode() for k, v in msg["headers"]}
                self._started.set()
            elif msg["type"] == "http.response.body":
                self.body += msg.get("body", b"")

        self.task = asyncio.ensure_future(app(scope, receive, send))

    async def opened(self) -> int | None:
        await asyncio.wait_for(self._started.wait(), 5)
        return self.status

    async def close(self) -> None:
        self._disconnect.set()
        await asyncio.wait_for(self.task, 5)


def waiting_run(env: Env, c: Any) -> str:
    env.deferred = True  # the run never finishes: its streams stay open
    return c.post("/runs", json={"objective": OBJECTIVE}).json()["run_id"]


def slots(app: Any):  # type: ignore[no-untyped-def]
    return app.state.stream_slots


def test_defaults_are_sane() -> None:
    cfg = ApiSettings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert (cfg.sse_max_streams, cfg.sse_max_streams_per_client) == (32, 4)


def test_per_client_cap_then_429_with_the_standard_body(env: Env) -> None:
    c = env.client(sse_max_streams=10, sse_max_streams_per_client=2)
    run_id = waiting_run(env, c)
    path = f"/runs/{run_id}/events"

    async def go() -> None:
        open_ = [Stream(c.app, path, "10.0.0.1") for _ in range(2)]
        assert [await s.opened() for s in open_] == [200, 200]
        refused = Stream(c.app, path, "10.0.0.1")
        assert await refused.opened() == 429
        await asyncio.wait_for(refused.task, 5)
        assert refused.headers["retry-after"] == "5"
        assert json.loads(refused.body)["error"]["code"] == "too_many_streams"
        other = Stream(c.app, path, "10.0.0.2")  # another client is not affected
        assert await other.opened() == 200
        assert slots(c.app).active == 3
        for s in (*open_, other):
            await s.close()
        assert slots(c.app).active == 0
        # a freed slot is usable again
        again = Stream(c.app, path, "10.0.0.1")
        assert await again.opened() == 200
        await again.close()

    asyncio.run(go())
    assert slots(c.app).active == 0 and slots(c.app).active_for("10.0.0.1") == 0


def test_global_cap_applies_across_clients(env: Env) -> None:
    c = env.client(sse_max_streams=2, sse_max_streams_per_client=2)
    run_id = waiting_run(env, c)
    path = f"/runs/{run_id}/events"

    async def go() -> None:
        a = Stream(c.app, path, "10.0.0.1")
        b = Stream(c.app, path, "10.0.0.2")
        assert [await a.opened(), await b.opened()] == [200, 200]
        third = Stream(c.app, path, "10.0.0.3")
        assert await third.opened() == 429
        await asyncio.wait_for(third.task, 5)
        await a.close()
        await b.close()

    asyncio.run(go())
    assert slots(c.app).active == 0


def test_a_finished_run_releases_its_slot(env: Env) -> None:
    c = env.client(sse_max_streams=1, sse_max_streams_per_client=1)
    run_id = c.post("/runs", json={"objective": OBJECTIVE}).json()["run_id"]  # runs inline
    for _ in range(3):  # each stream ends on its own with `end`; the single slot is reused
        with c.stream("GET", f"/runs/{run_id}/events") as r:
            assert r.status_code == 200
            assert "event: end" in "".join(r.iter_text())
        assert slots(c.app).active == 0


def test_a_refused_request_does_not_consume_a_slot(env: Env) -> None:
    c = env.client(sse_max_streams=1, sse_max_streams_per_client=1)
    assert c.get("/runs/nope/events").status_code == 404
    assert c.get("/runs/x/events", headers={"Last-Event-ID": "z"}).status_code in (400, 404)
    assert slots(c.app).active == 0


@pytest.mark.parametrize("closes", [1, 5])
def test_repeated_open_and_disconnect_leaks_nothing(env: Env, closes: int) -> None:
    c = env.client(sse_max_streams=2, sse_max_streams_per_client=1)
    run_id = waiting_run(env, c)
    path = f"/runs/{run_id}/events"

    async def go() -> None:
        for _ in range(closes):
            s = Stream(c.app, path, "10.0.0.1")
            assert await s.opened() == 200
            await s.close()

    asyncio.run(go())
    assert slots(c.app).active == 0
