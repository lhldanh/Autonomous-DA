from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dataworker.api import ApiDeps, create_app
from dataworker.api.replay import ReplayHub
from dataworker.api.runtime import ReplayOnlyError, build_replay_only_deps
from dataworker.replay import FixtureStore, ReplaySessions, SessionLimits
from tests.api.conftest import make_settings
from tests.replay.conftest import FakeClock

# --- a replay server whose live dependencies explode when touched ---------------------------


class Exploding:
    """Any attribute access or call is a test failure: replay mode must not reach these."""

    def __init__(self, name: str, calls: list[str]) -> None:
        self._name, self._calls = name, calls

    def __getattr__(self, attr: str) -> Any:
        self._calls.append(f"{self._name}.{attr}")
        raise AssertionError(f"replay mode touched {self._name}.{attr}")


@dataclass
class Server:
    store: FixtureStore
    clock: FakeClock
    calls: list[str] = field(default_factory=list)

    def client(
        self, limits: SessionLimits | None = None, heartbeat: float = 15.0, **settings: Any
    ) -> TestClient:
        async def sleep(seconds: float) -> None:  # the stream's only wait: advance the clock
            self.clock.advance(seconds)

        hub = ReplayHub(
            self.store,
            ReplaySessions(limits or SessionLimits(), clock=self.clock),
            sse_heartbeat_s=heartbeat,
            sleep=sleep,
        )

        def pipeline_factory(*_a: Any) -> Any:
            self.calls.append("pipeline_factory")
            raise AssertionError("replay mode built a pipeline")

        deps = ApiDeps(
            pipeline_factory=pipeline_factory,
            runs=Exploding("runs", self.calls),  # type: ignore[arg-type]
            sink=Exploding("sink", self.calls),  # type: ignore[arg-type]
            artifacts=Exploding("artifacts", self.calls),  # type: ignore[arg-type]
            runner=lambda job: self.calls.append("runner"),
            replay=hub,
        )
        cfg = make_settings(demo_replay_only=True, **settings)
        return TestClient(create_app(deps, cfg))


@pytest.fixture
def server(demo_store: FixtureStore, clock: FakeClock) -> Server:
    return Server(demo_store, clock)


def start(client: TestClient, fixture_id: str = "orders-by-status", speed: str = "1x") -> str:
    r = client.post("/demo/runs", json={"fixture_id": fixture_id, "speed": speed})
    assert r.status_code == 202, r.text
    return r.json()["run_id"]


def frames(text: str) -> list[dict[str, Any]]:
    out = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        f: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith(":"):
                f["comment"] = line[1:].strip()
            else:
                k, _, v = line.partition(": ")
                f[k] = json.loads(v) if k == "data" else v
        out.append(f)
    return out


def run_events(fr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [f["data"] for f in fr if f.get("event") == "run_event"]


def end_of(fr: list[dict[str, Any]]) -> dict[str, Any]:
    return next(f["data"] for f in fr if f.get("event") == "end")


# --- catalog and sessions -------------------------------------------------------------------


def test_catalog_lists_curated_fixtures(server: Server):
    r = server.client().get("/demo/runs")
    assert r.status_code == 200
    items = r.json()["fixtures"]
    assert [i["id"] for i in items] == ["orders-by-status", "revenue-2017"]
    assert items[1]["has_clarification"] is True
    assert {"title", "objective", "description", "tags", "note", "outcome"} <= set(items[0])
    assert server.calls == []


def test_create_returns_a_session_with_links(server: Server):
    r = server.client().post("/demo/runs", json={"fixture_id": "revenue-2017", "speed": "4x"})
    body = r.json()
    assert r.status_code == 202
    assert body["run_id"].startswith("rp_") and body["created"] is True
    assert body["fixture_id"] == "revenue-2017" and body["speed"] == "4x"
    assert body["expires_in_s"] == 1800 and body["status"] == "running"
    assert body["links"]["events"] == f"/runs/{body['run_id']}/events"


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"fixture_id": "nope"}, 404, "fixture_not_found"),
        ({"fixture_id": "../catalog"}, 404, "fixture_not_found"),
        ({"fixture_id": "orders-by-status", "speed": "100x"}, 422, "validation_error"),
        ({"fixture_id": "orders-by-status", "speed": 4}, 422, "validation_error"),
        ({"fixture_id": ""}, 422, "validation_error"),
        ({"fixture_id": "x" * 65}, 422, "validation_error"),
        ({}, 422, "validation_error"),
        ({"fixture_id": "orders-by-status", "objective": "drop table"}, 422, "validation_error"),
    ],
)
def test_create_validation(server: Server, body: dict[str, Any], status: int, code: str):
    r = server.client().post("/demo/runs", json=body)
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_speed_defaults_to_1x(server: Server):
    r = server.client().post("/demo/runs", json={"fixture_id": "orders-by-status"})
    assert r.json()["speed"] == "1x"


# --- the same shapes as live runs -----------------------------------------------------------


def test_run_view_event_page_and_artifact_shapes_match_live_runs(server: Server, tmp_path):
    from tests.api.conftest import Env

    live_env = Env(tmp_path)
    live = live_env.client()
    live_id = live.post("/runs", json={"objective": "Which order statuses?"}).json()["run_id"]
    live_view = live.get(f"/runs/{live_id}").json()
    live_page = live.get(f"/runs/{live_id}/events", params={"after": 0}).json()
    live_art = live.get(f"/runs/{live_id}/artifacts").json()
    live_aid = live_art["artifacts"][0]["artifact_id"]
    live_detail = live.get(f"/runs/{live_id}/artifacts/{live_aid}").json()

    c = server.client()
    rid = start(c, speed="instant")
    view = c.get(f"/runs/{rid}").json()
    page = c.get(f"/runs/{rid}/events", params={"after": 0}).json()
    arts = c.get(f"/runs/{rid}/artifacts").json()
    detail = c.get(f"/runs/{rid}/artifacts/{arts['artifacts'][0]['artifact_id']}").json()

    assert set(view) == set(live_view)
    assert set(page) == set(live_page)
    assert set(page["events"][0]) == set(live_page["events"][0])
    assert set(arts) == set(live_art) and set(arts["artifacts"][0]) == set(live_art["artifacts"][0])
    assert set(detail) == set(live_detail) and set(detail["preview"]) == set(live_detail["preview"])
    assert view["status"] == "succeeded" and view["report_kind"] == "full"
    assert view["report"].startswith("# Report: Which order statuses")
    assert view["artifact_count"] == 2 and view["last_seq"] == 31
    assert page["done"] is True and page["next_after"] == 31 and len(page["events"]) == 31
    assert detail["sql"].startswith("SELECT status, COUNT(*)") and detail["tables"] == ["orders"]
    assert detail["preview"]["rows"][0] == ["delivered", 3]
    assert server.calls == []


def test_view_follows_the_recording_in_real_time(server: Server):
    c = server.client()
    rid = start(c)
    first = c.get(f"/runs/{rid}").json()
    assert first["status"] == "running" and first["report"] is None and first["last_seq"] == 1
    server.clock.advance(5)
    mid = c.get(f"/runs/{rid}").json()
    assert 1 < mid["last_seq"] < 31 and mid["phase"] in {"understand", "explore", "plan"}
    server.clock.advance(60)
    done = c.get(f"/runs/{rid}").json()
    assert done["status"] == "succeeded" and done["finished_at"] is not None


def test_events_polling_is_resumable(server: Server):
    c = server.client()
    rid = start(c, speed="instant")
    p1 = c.get(f"/runs/{rid}/events", params={"after": 0, "limit": 10}).json()
    assert [e["seq"] for e in p1["events"]] == list(range(1, 11)) and p1["done"] is False
    p2 = c.get(f"/runs/{rid}/events", params={"after": p1["next_after"], "limit": 100}).json()
    assert p2["events"][0]["seq"] == 11 and p2["done"] is True


def test_artifacts_appear_only_once_recorded_and_are_scoped(server: Server):
    c = server.client()
    rid = start(c)
    assert c.get(f"/runs/{rid}/artifacts").json()["artifacts"] == []
    assert c.get(f"/runs/{rid}/artifacts/art-os-1").status_code == 404  # not produced yet
    server.clock.advance(120)
    ids = [a["artifact_id"] for a in c.get(f"/runs/{rid}/artifacts").json()["artifacts"]]
    assert ids == ["art-os-1", "art-os-2"]
    other = start(c, "revenue-2017", "instant")
    r = c.get(f"/runs/{other}/artifacts/art-os-1")  # another fixture's artifact
    assert r.status_code == 404 and r.json()["error"]["code"] == "artifact_not_found"
    for bad in ["..%2Fx", "ART-OS-1", "a" * 100]:
        assert c.get(f"/runs/{rid}/artifacts/{bad}").status_code == 404


def test_artifact_preview_limit(server: Server):
    c = server.client()
    rid = start(c, speed="instant")
    full = c.get(f"/runs/{rid}/artifacts/art-os-1").json()["preview"]
    assert full["preview_rows"] == 3 and full["preview_truncated"] is False
    one = c.get(f"/runs/{rid}/artifacts/art-os-1", params={"limit": 1}).json()["preview"]
    assert one["preview_rows"] == 1 and one["preview_truncated"] is True


def test_unknown_and_malformed_ids(server: Server):
    c = server.client()
    for rid in ["rp_" + "0" * 24, "rp_x", "rp_" + "a" * 200]:
        for path in ["", "/events", "/artifacts"]:
            r = c.get(f"/runs/{rid}{path}")
            assert r.status_code == 404 and r.json()["error"]["code"] == "run_not_found", path
    assert server.calls == []


# --- SSE ------------------------------------------------------------------------------------


def test_sse_streams_the_whole_run_with_ids_and_an_end_frame(server: Server):
    c = server.client()
    rid = start(c)
    r = c.get(f"/runs/{rid}/events")
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    fr = frames(r.text)
    ev = run_events(fr)
    assert [e["seq"] for e in ev] == list(range(1, 32))
    assert [f["id"] for f in fr if "id" in f] == [str(i) for i in range(1, 32)]
    assert end_of(fr) == {"status": "succeeded", "reason": "succeeded", "last_seq": 31}
    assert r.text.startswith("retry: 3000\n\n")
    assert server.clock.t - 1000 >= 17  # it really took the recording's time
    assert server.calls == []


def test_sse_resumes_after_last_event_id(server: Server):
    c = server.client()
    rid = start(c, speed="instant")
    fr = frames(c.get(f"/runs/{rid}/events", headers={"Last-Event-ID": "20"}).text)
    assert [e["seq"] for e in run_events(fr)] == list(range(21, 32))
    assert frames(c.get(f"/runs/{rid}/events", headers={"Last-Event-ID": "31"}).text)[-1][
        "data"
    ] == {"status": "succeeded", "reason": "succeeded", "last_seq": 31}
    bad = c.get(f"/runs/{rid}/events", headers={"Last-Event-ID": "abc"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_last_event_id"


def test_sse_matches_polling_and_is_deterministic(server: Server):
    c = server.client()
    a, b = start(c, speed="instant"), start(c, speed="instant")
    via_sse = run_events(frames(c.get(f"/runs/{a}/events").text))
    via_poll = c.get(f"/runs/{b}/events", params={"after": 0, "limit": 1000}).json()["events"]
    assert via_sse == via_poll


def test_sse_heartbeat_during_long_gaps(server: Server):
    c = server.client(heartbeat=1.0)
    rid = start(c)
    text = c.get(f"/runs/{rid}/events").text
    assert ": heartbeat" in text  # the planner call is a 4 s gap


def test_clarification_pause_ends_the_stream_then_answer_and_reconnect(server: Server):
    c = server.client()
    rid = start(c, "revenue-2017", "4x")
    fr = frames(c.get(f"/runs/{rid}/events").text)
    assert [e["seq"] for e in run_events(fr)] == [1, 2, 3, 4, 5, 6]
    assert end_of(fr) == {"status": "paused", "reason": "paused", "last_seq": 6}
    view = c.get(f"/runs/{rid}").json()
    assert view["status"] == "paused" and "Which revenue" in view["question"]

    r = c.post(f"/runs/{rid}/answer", json={"answer": "b"})
    assert r.status_code == 202 and r.json() == {"run_id": rid, "status": "running"}
    fr2 = frames(c.get(f"/runs/{rid}/events", headers={"Last-Event-ID": "6"}).text)
    assert [e["seq"] for e in run_events(fr2)] == list(range(7, 32))
    assert end_of(fr2)["status"] == "succeeded"
    view = c.get(f"/runs/{rid}").json()
    assert view["status"] == "succeeded" and view["question"] is None
    assert "revenue_incl_freight" in view["report"] or "b" in view["report"]


def test_the_chosen_option_selects_the_recorded_branch(server: Server):
    c = server.client()
    sqls = {}
    for option in ["a", "b", "c", "gibberish"]:
        rid = start(c, "revenue-2017", "instant")
        c.post(f"/runs/{rid}/answer", json={"answer": option})
        aid = c.get(f"/runs/{rid}/artifacts").json()["artifacts"][0]["artifact_id"]
        sqls[option] = c.get(f"/runs/{rid}/artifacts/{aid}").json()["sql"]
    assert len(set(sqls.values())) == 3
    assert sqls["gibberish"] == sqls["a"]  # unmatched text: the main continuation
    assert "COUNT(*)" in sqls["a"] and "'delivered'" in sqls["c"] and "SUM(amount)" in sqls["b"]


def test_answer_errors(server: Server):
    c = server.client()
    rid = start(c, "orders-by-status", "instant")
    r = c.post(f"/runs/{rid}/answer", json={"answer": "a"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_waiting_for_answer"
    q = start(c, "revenue-2017", "instant")
    assert c.post(f"/runs/{q}/answer", json={"answer": ""}).status_code == 422
    assert c.post(f"/runs/{q}/answer", json={"answer": "a"}).status_code == 202
    assert c.post(f"/runs/{q}/answer", json={"answer": "a"}).status_code == 409
    fresh = start(c, "revenue-2017", "1x")  # question not shown yet
    assert c.post(f"/runs/{fresh}/answer", json={"answer": "a"}).status_code == 409
    assert c.post("/runs/rp_nope/answer", json={"answer": "a"}).status_code == 404


def test_viewer_pause_resume_and_cancel(server: Server):
    c = server.client()
    rid = start(c)
    server.clock.advance(2)
    assert c.post(f"/demo/runs/{rid}/pause").json() == {"run_id": rid, "viewer_paused": True}
    seen = c.get(f"/runs/{rid}").json()["last_seq"]
    server.clock.advance(60)
    assert c.get(f"/runs/{rid}").json()["last_seq"] == seen
    assert c.post(f"/demo/runs/{rid}/resume").json()["viewer_paused"] is False
    server.clock.advance(5)
    assert c.get(f"/runs/{rid}").json()["last_seq"] > seen
    r = c.post(f"/runs/{rid}/cancel")
    assert r.status_code == 200 and r.json() == {"run_id": rid, "status": "cancelled"}
    assert c.get(f"/runs/{rid}").json()["status"] == "cancelled"
    assert c.post("/demo/runs/rp_nope/pause").status_code == 404


# --- guardrails -----------------------------------------------------------------------------


def test_live_write_endpoints_stay_forbidden(server: Server):
    c = server.client()
    rid = start(c, speed="instant")
    for method, url, body in [
        ("post", "/runs", {"objective": "Which order statuses are most common?"}),
        ("post", f"/runs/{rid}/resume", None),
        ("post", "/runs/run_live/cancel", None),
        ("post", "/runs/run_live/answer", {"answer": "a"}),
        ("post", "/runs/run_live/resume", None),
    ]:
        r = getattr(c, method)(url, json=body)
        assert r.status_code == 403 and r.json()["error"]["code"] == "demo_replay_only", url
    assert server.calls == []


def test_no_connector_llm_or_database_is_ever_touched(server: Server, monkeypatch):
    """Every replay endpoint, with exploding fakes behind the live dependencies."""
    import dataworker.api.runtime as runtime_mod
    import dataworker.db.engine as engine_mod
    import dataworker.llm as llm_mod
    import dataworker.pipeline as pipeline_mod

    def boom(*_a: Any, **_k: Any) -> Any:
        server.calls.append("factory")
        raise AssertionError("a live factory was called in replay mode")

    for mod, name in [
        (engine_mod, "make_engine"),
        (engine_mod, "make_session_factory"),
        (llm_mod, "get_chat_model"),
        (pipeline_mod, "build_pipeline"),
        (runtime_mod, "build_default_deps"),
    ]:
        monkeypatch.setattr(mod, name, boom)
    c = server.client()
    c.get("/healthz")
    c.get("/demo/runs")
    for fid in ["orders-by-status", "revenue-2017"]:
        rid = start(c, fid, "instant")
        c.get(f"/runs/{rid}")
        c.get(f"/runs/{rid}/events")
        c.get(f"/runs/{rid}/events", params={"after": 0})
        for a in c.get(f"/runs/{rid}/artifacts").json()["artifacts"]:
            c.get(f"/runs/{rid}/artifacts/{a['artifact_id']}")
        c.post(f"/runs/{rid}/answer", json={"answer": "a"})
        c.post(f"/runs/{rid}/cancel")
    assert server.calls == []


def test_inert_default_dependencies_fail_loudly_and_find_nothing():
    deps = build_replay_only_deps()
    with pytest.raises(LookupError):
        deps.runs.get_run("run_x")
    for use in (
        lambda: deps.runs.start_run,
        lambda: deps.sink.list_events,
        lambda: deps.artifacts.read_table,
        lambda: deps.pipeline_factory("r", None),  # type: ignore[arg-type]
    ):
        with pytest.raises(ReplayOnlyError):
            use()


def test_default_app_in_replay_mode_never_builds_live_deps(monkeypatch, demo_store):
    import dataworker.api.runtime as runtime_mod
    from tests.replay.conftest import DEMO_DIR

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("live dependencies were built")

    monkeypatch.setattr(runtime_mod, "build_default_deps", boom)
    monkeypatch.setenv("DEMO_REPLAY_ONLY", "1")
    monkeypatch.setenv("REPLAY_FIXTURES_DIR", str(DEMO_DIR))
    c = TestClient(runtime_mod.create_default_app())
    assert c.get("/healthz").json() == {"status": "ok", "demo_replay_only": True}
    assert len(c.get("/demo/runs").json()["fixtures"]) == 2
    rid = start(c, speed="instant")
    assert c.get(f"/runs/{rid}").json()["status"] == "succeeded"
    r = c.get("/runs/run_abc")  # a live id: nothing to find, nothing touched
    assert r.status_code == 404 and r.json()["error"]["code"] == "run_not_found"
    assert c.post("/runs", json={"objective": "x"}).status_code == 403


def test_demo_routes_do_not_exist_without_replay_only(tmp_path):
    from tests.api.conftest import Env

    c = Env(tmp_path).client()
    assert c.get("/demo/runs").status_code == 404
    # the console mount at `/` answers a POST to an unknown path with 405, an API-only app with 404
    assert c.post("/demo/runs", json={"fixture_id": "x"}).status_code in (404, 405)
    assert c.get("/healthz").headers["x-content-type-options"] == "nosniff"  # live mode too


def test_bad_fixtures_stop_the_server_at_startup(tmp_path):
    (tmp_path / "catalog.json").write_text("{}")
    with pytest.raises(Exception, match="catalog"):
        create_app(
            ApiDeps(
                pipeline_factory=lambda *_: None,  # type: ignore[arg-type,return-value]
                runs=None,  # type: ignore[arg-type]
                sink=None,  # type: ignore[arg-type]
                artifacts=None,  # type: ignore[arg-type]
            ),
            make_settings(demo_replay_only=True, replay_fixtures_dir=tmp_path),
        )


def test_per_ip_rate_limit(server: Server):
    c = server.client(rate_limit_per_minute=2)
    assert c.get("/demo/runs").status_code == 200  # reading the catalog is not limited
    start(c, speed="instant")
    start(c, speed="instant")
    r = c.post("/demo/runs", json={"fixture_id": "orders-by-status"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
    assert int(r.headers["retry-after"]) >= 1
    assert c.get("/demo/runs").status_code == 200


def test_rate_limit_is_per_client_ip(server: Server):
    c = server.client(rate_limit_per_minute=1, trust_forwarded_for=True)

    def ok(ip: str) -> int:
        r = c.post(
            "/demo/runs",
            json={"fixture_id": "orders-by-status", "speed": "instant"},
            headers={"X-Forwarded-For": ip},
        )
        return r.status_code

    assert ok("1.1.1.1") == 202 and ok("1.1.1.1") == 429 and ok("2.2.2.2") == 202


def test_concurrent_session_cap_is_global(server: Server):
    c = server.client(
        SessionLimits(max_active=2, max_active_per_client=5), rate_limit_per_minute=99
    )
    start(c)
    start(c)
    r = c.post("/demo/runs", json={"fixture_id": "orders-by-status"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "replay_busy"
    assert int(r.headers["retry-after"]) >= 1
    server.clock.advance(60)  # both recordings finished: slots are free again
    start(c)


def test_concurrent_session_cap_per_ip(server: Server):
    c = server.client(
        SessionLimits(max_active=9, max_active_per_client=1), rate_limit_per_minute=99
    )
    first = start(c)
    r = c.post("/demo/runs", json={"fixture_id": "orders-by-status"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "too_many_sessions"
    c.post(f"/runs/{first}/cancel")
    start(c)


def test_session_ttl_expiry(server: Server):
    c = server.client(SessionLimits(ttl_s=30))
    rid = start(c, speed="instant")
    assert c.get(f"/runs/{rid}").status_code == 200
    server.clock.advance(31)
    for path in ["", "/events", "/artifacts"]:
        assert c.get(f"/runs/{rid}{path}").status_code == 404
    assert c.post(f"/runs/{rid}/cancel").status_code == 404


def test_stream_ends_when_the_session_expires(server: Server):
    c = server.client(SessionLimits(ttl_s=3))
    rid = start(c)
    end = end_of(frames(c.get(f"/runs/{rid}/events").text))
    assert end["reason"] == "expired"


def test_request_size_limits(server: Server):
    c = server.client(max_request_bytes=256)
    big = {"fixture_id": "orders-by-status", "pad": "x" * 1000}
    r = c.post("/demo/runs", json=big)
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
    assert r.headers["x-content-type-options"] == "nosniff"

    def chunks():
        yield b'{"fixture_id": "orders-by-status", "pad": "'
        for _ in range(10):
            yield b"x" * 100
        yield b'"}'

    r = c.post("/demo/runs", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413  # no Content-Length: counted while streaming
    assert c.post("/demo/runs", json={"fixture_id": "orders-by-status"}).status_code == 202
    assert c.post("/runs/rp_x/answer", json={"answer": "x" * 1000}).status_code == 413


def test_answer_length_is_bounded_by_the_model(server: Server):
    c = server.client(max_request_bytes=100_000)
    rid = start(c, "revenue-2017", "instant")
    assert c.post(f"/runs/{rid}/answer", json={"answer": "x" * 2001}).status_code == 422


def test_response_headers(server: Server):
    c = server.client(cors_origins="https://demo.example")
    rid = start(c, speed="instant")
    for r in [c.get("/demo/runs"), c.get(f"/runs/{rid}"), c.get("/runs/rp_nope"), c.get("/nope")]:
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["cache-control"] == "no-store"
    sse = c.get(f"/runs/{rid}/events")
    assert sse.headers["cache-control"] == "no-cache"  # the stream keeps its own policy
    assert sse.headers["x-content-type-options"] == "nosniff"


def test_cors_is_limited_to_configured_origins_without_credentials(server: Server):
    c = server.client(cors_origins="https://demo.example")
    ok = c.get("/demo/runs", headers={"Origin": "https://demo.example"})
    assert ok.headers["access-control-allow-origin"] == "https://demo.example"
    assert "access-control-allow-credentials" not in ok.headers
    other = c.get("/demo/runs", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    pre = c.options(
        "/demo/runs",
        headers={
            "Origin": "https://demo.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert pre.status_code == 200
    assert set(pre.headers["access-control-allow-methods"].split(", ")) == {
        "GET",
        "POST",
        "OPTIONS",
    }
    assert pre.headers["x-content-type-options"] == "nosniff"
    off = server.client()
    assert (
        "access-control-allow-origin"
        not in off.get("/demo/runs", headers={"Origin": "https://demo.example"}).headers
    )


def test_payloads_are_redacted_again_on_the_way_out(clock: FakeClock):
    """Even a payload that slipped a secret past the load-time check is masked in responses."""
    from tests.replay.conftest import DEMO_DIR

    store = FixtureStore(DEMO_DIR)  # a private copy: this test corrupts it on purpose
    fx = store.get("orders-by-status")
    assert fx is not None
    fx.script.head[1].event.payload["note"] = "key sk-abcdefghijklmnop1234"
    fx.script.head[1].event.payload["api_key"] = "hunter2"
    fx.artifacts["art-os-1"]["sql"] = "SELECT 'sk-abcdefghijklmnop1234'"
    c = Server(store, clock).client()
    rid = start(c, speed="instant")
    texts = [
        c.get(f"/runs/{rid}/events").text,
        c.get(f"/runs/{rid}/events", params={"after": 0}).text,
        c.get(f"/runs/{rid}/artifacts/art-os-1").text,
    ]
    for t in texts:
        assert "sk-abcdefghijklmnop1234" not in t and "hunter2" not in t
    assert "[REDACTED]" in texts[0]


def test_committed_sample_fixtures_are_up_to_date():
    from tests.replay.sample_fixtures import OUT, build_all, render

    for name, data in build_all().items():
        assert (OUT / name).read_text(encoding="utf-8") == render(data), (
            f"{name} is stale: run `uv run python -m tests.replay.sample_fixtures`"
        )
