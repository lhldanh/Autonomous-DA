from __future__ import annotations

import json
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from dataworker.api import ApiDeps, InMemoryRateLimiter, create_app
from tests.api.conftest import (
    AMBIGUOUS,
    AMOUNT_SQL,
    COUNT_SQL,
    OBJECTIVE,
    ONE_STEP,
    Env,
    make_settings,
)
from tests.pipeline.fakes import new_model, sql_reply


def post_run(client: TestClient, objective: str = OBJECTIVE, **body: Any):
    return client.post("/runs", json={"objective": objective, **body})


def sse_frames(client: TestClient, url: str, headers: dict[str, str] | None = None):
    """Parse an SSE response into (events, end_payload, saw_heartbeat_comment)."""
    events: list[dict[str, Any]] = []
    end: dict[str, Any] | None = None
    ids: list[str] = []
    name = None
    with client.stream("GET", url, headers=headers or {}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        eid = None
        for line in r.iter_lines():
            if line.startswith("id:"):
                eid = line[3:].strip()
            elif line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if name == "end":
                    end = data
                else:
                    events.append(data)
                    ids.append(eid or "")
    return events, end, ids


def test_budgets_used_survives_restart(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    before = client.get(f"/runs/{run_id}").json()["budgets_used"]
    cast(Any, client.app).state.service._pipelines.clear()  # a restart: no cached pipeline
    after = client.get(f"/runs/{run_id}").json()["budgets_used"]
    assert after is not None and after["steps"] >= before["steps"] > 0
    assert after["tokens"] >= before["tokens"]


# --- happy path -----------------------------------------------------------------------------
def test_run_events_report(env: Env):
    client = env.client()
    r = post_run(client)
    assert r.status_code == 202
    body = r.json()
    run_id = body["run_id"]
    assert body["created"] is True and body["links"]["events"] == f"/runs/{run_id}/events"

    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "succeeded" and view["report_kind"] == "full"
    assert COUNT_SQL in view["report"] and "## Caveats" in view["report"]
    assert view["phase"] == "reflect" and view["artifact_count"] == 2
    assert (view["budgets_used"] or {})["steps"] > 0 and view["last_seq"] > 0

    events, end, ids = sse_frames(client, f"/runs/{run_id}/events")
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and seqs[0] == 1 and ids == [str(s) for s in seqs]
    assert {"node_start", "tool_call", "llm_call"} <= {e["event_type"] for e in events}
    assert end == {"status": "succeeded", "reason": "succeeded", "last_seq": seqs[-1]}


def test_options_reach_the_pipeline_and_are_validated(env: Env):
    client = env.client()
    assert post_run(client, options={"max_steps": 30}).status_code == 202
    assert env.options_seen[-1].max_steps == 30
    assert post_run(client, options={"max_steps": 0}).status_code == 422
    assert post_run(client, options={"bogus": 1}).status_code == 422


def test_idempotency_key_does_not_start_twice(env: Env):
    client = env.client()
    a = post_run(client, idempotency_key="k1").json()
    b = post_run(client, idempotency_key="k1").json()
    assert a["run_id"] == b["run_id"] and (a["created"], b["created"]) == (True, False)
    assert len(env.options_seen) == 1


# --- SSE resume / polling -------------------------------------------------------------------
def test_sse_resumes_from_last_event_id(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    all_events, _, _ = sse_frames(client, f"/runs/{run_id}/events")
    cut = all_events[3]["seq"]
    rest, end, _ = sse_frames(client, f"/runs/{run_id}/events", {"Last-Event-ID": str(cut)})
    assert [e["seq"] for e in rest] == [e["seq"] for e in all_events if e["seq"] > cut]
    assert end is not None and end["last_seq"] == all_events[-1]["seq"]
    # nothing newer than the last seq: only the end frame
    none, end2, _ = sse_frames(
        client, f"/runs/{run_id}/events", {"Last-Event-ID": str(all_events[-1]["seq"])}
    )
    assert none == [] and end2 is not None


def test_sse_bad_last_event_id(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    r = client.get(f"/runs/{run_id}/events", headers={"Last-Event-ID": "abc"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_last_event_id"


def test_sse_heartbeat_while_run_is_waiting(env: Env):
    env.deferred = True  # the job never runs: the run stays pending, the stream stays open
    client = env.client(sse_max_s=0.3)
    run_id = post_run(client).json()["run_id"]
    with client.stream("GET", f"/runs/{run_id}/events") as r:
        text = "".join(r.iter_text())
    assert ": heartbeat" in text and '"reason": "timeout"' in text


def test_polling_variant(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    page = client.get(f"/runs/{run_id}/events", params={"after": 0, "limit": 3}).json()
    assert [e["seq"] for e in page["events"]] == [1, 2, 3]
    assert page["next_after"] == 3 and page["done"] is False
    seen = 3
    while True:
        page = client.get(f"/runs/{run_id}/events", params={"after": seen, "limit": 50}).json()
        seen = page["next_after"]
        if page["done"]:
            break
    assert page["status"] == "succeeded"
    assert client.get(f"/runs/{run_id}/events", params={"after": seen}).json()["events"] == []
    assert client.get(f"/runs/{run_id}/events", params={"after": -1}).status_code == 422


# --- cancel ---------------------------------------------------------------------------------
def test_cancel_before_start(env: Env):
    env.deferred = True
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    assert client.get(f"/runs/{run_id}").json()["status"] == "pending"
    r = client.post(f"/runs/{run_id}/cancel")
    assert r.status_code == 200 and r.json() == {"run_id": run_id, "status": "cancelled"}
    env.jobs.pop()()  # the queued job finds a cancelled run and does nothing
    assert client.get(f"/runs/{run_id}").json()["status"] == "cancelled"
    assert env.connector.sqls == []
    events, end, _ = sse_frames(client, f"/runs/{run_id}/events")
    kinds = [e["event_type"] for e in events]
    assert kinds[0] == "cancel_requested" and "node_start" not in kinds
    assert end is not None and end["status"] == "cancelled"


def test_cancel_finished_run_is_a_noop(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    assert client.post(f"/runs/{run_id}/cancel").json()["status"] == "succeeded"


# --- clarification --------------------------------------------------------------------------
def clarifying_env(env: Env) -> Env:
    env.clarify = True
    env.model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    return env


def test_clarification_pause_then_answer(env: Env):
    client = clarifying_env(env).client()
    run_id = post_run(client, AMBIGUOUS).json()["run_id"]
    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "paused" and view["report"] is None
    assert "revenue" in view["question"].lower()

    events, end, _ = sse_frames(client, f"/runs/{run_id}/events")  # closes while paused
    assert end is not None and end["status"] == "paused"
    assert any(e["payload"].get("kind") == "clarification_asked" for e in events)
    last = end["last_seq"]

    r = client.post(f"/runs/{run_id}/answer", json={"answer": "a"})
    assert r.status_code == 202
    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "succeeded" and view["report"] and view["question"] is None
    rest, end, _ = sse_frames(client, f"/runs/{run_id}/events", {"Last-Event-ID": str(last)})
    assert rest and rest[0]["seq"] == last + 1 and end is not None and end["status"] == "succeeded"

    again = client.post(f"/runs/{run_id}/answer", json={"answer": "a"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "not_waiting_for_answer"


def test_answer_validation_and_unpaused(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    assert client.post(f"/runs/{run_id}/answer", json={"answer": "  "}).status_code == 422
    assert client.post(f"/runs/{run_id}/answer", json={}).status_code == 422
    assert client.post(f"/runs/{run_id}/answer", json={"answer": "x"}).status_code == 409


def test_cancel_a_paused_run(env: Env):
    client = clarifying_env(env).client()
    run_id = post_run(client, AMBIGUOUS).json()["run_id"]
    assert client.post(f"/runs/{run_id}/cancel").json()["status"] == "cancelled"
    assert client.get(f"/runs/{run_id}").json()["status"] == "cancelled"
    _, end, _ = sse_frames(client, f"/runs/{run_id}/events")
    assert end is not None and end["status"] == "cancelled"


def test_resume_refuses_finished_runs(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    r = client.post(f"/runs/{run_id}/resume")
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_resumable"


# --- failure --------------------------------------------------------------------------------
def test_failed_run_reports_a_redacted_error(env: Env):
    env.model = new_model(plan=[])  # the scripted model raises on the first call
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "failed" and "script for route" in view["error"]
    _, end, _ = sse_frames(client, f"/runs/{run_id}/events")
    assert end is not None and end["status"] == "failed"


def test_factory_error_marks_run_failed(env: Env):
    def boom(run_id: str, options: Any):
        raise RuntimeError("no model key sk-abcdefghijklmnopqrstuvwxyz")

    env.factory = boom  # type: ignore[method-assign]
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    view = client.get(f"/runs/{run_id}").json()
    assert view["status"] == "failed" and "sk-abcdefgh" not in view["error"]
    assert "[REDACTED]" in view["error"]


# --- artifacts ------------------------------------------------------------------------------
def artifact_ids(client: TestClient, run_id: str) -> list[str]:
    body = client.get(f"/runs/{run_id}/artifacts").json()
    return [a["artifact_id"] for a in body["artifacts"]]


def test_artifact_list_and_preview(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    listing = client.get(f"/runs/{run_id}/artifacts").json()
    assert len(listing["artifacts"]) == 2
    assert listing["artifacts"][0]["tables"] == ["orders"]
    aid = listing["artifacts"][0]["artifact_id"]

    d = client.get(f"/runs/{run_id}/artifacts/{aid}").json()
    assert d["run_id"] == run_id and d["row_count"] == 3 and d["sql"].startswith("SELECT")
    assert d["preview"]["columns"] == ["status", "n"]
    assert d["preview"]["rows"][0] == ["delivered", 3]
    assert d["preview"]["preview_truncated"] is False

    small = client.get(f"/runs/{run_id}/artifacts/{aid}", params={"limit": 1}).json()
    assert small["preview"]["preview_rows"] == 1 and small["preview"]["preview_truncated"]


def test_artifact_preview_is_capped_and_redacted(env: Env):
    import polars as pl

    from dataworker.db.models import EventType
    from dataworker.execution import Provenance

    client = env.client(artifact_preview_max_rows=5)
    run_id = post_run(client).json()["run_id"]
    frame = pl.DataFrame(
        {
            "id": list(range(50)),
            "api_key": ["hunter2"] * 50,
            "note": ["Bearer abcdefghijklmnopqrstuvwxyz0123456789"] * 49 + ["x" * 1000],
        }
    )
    prov = Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="other",
        dialect="spark",
        tables=["t"],
        columns=frame.columns,
        started_at="2026-01-01T00:00:00Z",
        elapsed_ms=1,
        row_count=50,
        row_cap=1000,
        truncated=False,
        limit_enforced=None,
        executor_version="t",
        query_id="q-big",
    )
    ref = env.artifacts.put(frame, prov)
    env.sink.emit(
        run_id,
        EventType.TOOL_RESULT,
        payload={"status": "ok", "artifact_id": ref.artifact_id},
    )
    d = client.get(f"/runs/{run_id}/artifacts/{ref.artifact_id}", params={"limit": 1000}).json()
    assert d["preview"]["preview_rows"] == 5 and d["preview"]["preview_truncated"]
    assert {row[1] for row in d["preview"]["rows"]} == {"[REDACTED]"}
    assert all("abcdefghijklmnop" not in str(row[2]) for row in d["preview"]["rows"])
    last = client.get(f"/runs/{run_id}/artifacts/{ref.artifact_id}", params={"limit": 1}).json()
    assert last["preview"]["rows"][0][0] == 0


def test_artifacts_are_scoped_to_their_run(env: Env):
    client = env.client()
    run_a = post_run(client).json()["run_id"]
    env.model = new_model(plan=[ONE_STEP], generate=[sql_reply("SELECT COUNT(*) AS c FROM orders")])
    run_b = post_run(client, "How many orders are there in total?").json()["run_id"]
    a_ids, b_ids = artifact_ids(client, run_a), artifact_ids(client, run_b)
    assert a_ids and b_ids and not set(a_ids) & set(b_ids)
    for other in b_ids:  # a real artifact of another run
        r = client.get(f"/runs/{run_a}/artifacts/{other}")
        assert r.status_code == 404 and r.json()["error"]["code"] == "artifact_not_found"
    assert client.get(f"/runs/{run_b}/artifacts/{b_ids[0]}").status_code == 200


@pytest.mark.parametrize(
    "aid",
    [
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e%2f%2e%2e%2fpyproject",
        "art-0123456789abcdef0123.parquet",
        "ART-UPPER",
        "../x",
        "a" * 200,
    ],
)
def test_artifact_path_traversal(env: Env, aid: str):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    r = client.get(f"/runs/{run_id}/artifacts/{aid}")
    assert r.status_code == 404
    assert r.json()["error"]["code"] in {"artifact_not_found", "not_found"}


def test_artifact_file_outside_the_store_is_unreachable(env: Env, tmp_path):
    (env.artifacts.root.parent / "secret.json").write_text("{}")
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    assert client.get(f"/runs/{run_id}/artifacts/secret").status_code == 404


# --- demo mode, validation, errors, limits, cors --------------------------------------------
def test_demo_mode_blocks_writes_but_not_reads(env: Env):
    writer = env.client()
    run_id = post_run(writer).json()["run_id"]
    client = env.client(demo_replay_only=True)
    for method, url, body in [
        ("post", "/runs", {"objective": OBJECTIVE}),
        ("post", f"/runs/{run_id}/cancel", None),
        ("post", f"/runs/{run_id}/answer", {"answer": "a"}),
        ("post", f"/runs/{run_id}/resume", None),
    ]:
        r = getattr(client, method)(url, json=body)
        assert r.status_code == 403, url
        assert r.json() == {
            "error": {
                "code": "demo_replay_only",
                "message": "this server is read-only (replay demo)",
            }
        }
    assert client.get(f"/runs/{run_id}").status_code == 200
    assert client.get(f"/runs/{run_id}/events", params={"after": 0}).status_code == 200
    assert client.get(f"/runs/{run_id}/artifacts").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok", "demo_replay_only": True}


@pytest.mark.parametrize(
    "body",
    [{}, {"objective": ""}, {"objective": "   \n "}, {"objective": 5}, {"objective": "x", "z": 1}],
)
def test_validation_errors_use_the_error_body(env: Env, body: dict[str, Any]):
    r = env.client().post("/runs", json=body)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error" and set(r.json()) == {"error"}


def test_validation_error_does_not_echo_input(env: Env):
    r = env.client().post(
        "/runs", json={"objective": "ok", "options": {"max_steps": "sk-secretsecretsecretsecret"}}
    )
    assert r.status_code == 422 and "sk-secret" not in r.text


def test_objective_length_cap(env: Env):
    client = env.client(max_objective_chars=50)
    assert post_run(client, "x" * 50).status_code == 202
    r = post_run(client, "x" * 51)
    assert r.status_code == 422 and r.json()["error"]["code"] == "objective_too_long"
    assert post_run(client, "x" * 20_000).status_code in (413, 422)  # body cap / model cap


def test_unknown_and_malformed_ids(env: Env):
    client = env.client()
    for path in ["/runs/nope", "/runs/nope/events", "/runs/nope/artifacts", "/runs/a%20b"]:
        r = client.get(path)
        assert r.status_code == 404, path
        assert r.json()["error"]["code"] in {"run_not_found", "not_found"}
    assert client.post("/runs/nope/cancel").status_code == 404
    assert client.get("/nothing").json()["error"]["code"] == "not_found"
    assert client.delete("/runs").json()["error"]["code"] == "method_not_allowed"


def test_rate_limit_hook(env: Env):
    clock = [0.0]
    limiter = InMemoryRateLimiter(2, window_s=60, clock=lambda: clock[0])
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
        rate_limiter=limiter,
    )
    client = TestClient(create_app(deps, make_settings()))
    assert post_run(client).status_code == 202
    assert post_run(client).status_code == 202
    r = post_run(client)
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
    assert int(r.headers["retry-after"]) >= 1
    assert client.get("/healthz").status_code == 200  # reads are not limited
    clock[0] = 61.0
    assert post_run(client).status_code == 202


def test_rate_limit_is_per_client_ip(env: Env):
    class Spy:
        keys: list[str] = []  # noqa: RUF012

        def hit(self, key: str) -> float | None:
            self.keys.append(key)
            return None

    spy = Spy()
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
        rate_limiter=spy,
    )
    client = TestClient(create_app(deps, make_settings(trust_forwarded_for=True)))
    client.post(
        "/runs", json={"objective": OBJECTIVE}, headers={"X-Forwarded-For": "9.9.9.9, 1.1.1.1"}
    )
    assert spy.keys == ["9.9.9.9"]


def test_cors_from_env(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://demo.example, https://b.example")
    cfg = make_settings()
    assert cfg.cors_origin_list == ["https://demo.example", "https://b.example"]
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
    )
    client = TestClient(create_app(deps, cfg))
    ok = client.get("/healthz", headers={"Origin": "https://demo.example"})
    assert ok.headers["access-control-allow-origin"] == "https://demo.example"
    bad = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers
    monkeypatch.delenv("CORS_ORIGINS")
    plain = TestClient(create_app(deps, make_settings()))
    assert (
        "access-control-allow-origin"
        not in plain.get("/healthz", headers={"Origin": "https://demo.example"}).headers
    )


def test_event_payloads_are_redacted_on_output(env: Env):
    from dataworker.db.models import EventType

    client = env.client()
    run_id = post_run(client).json()["run_id"]
    # a custom (permissive) sink redactor must not leak through the API
    env.sink.emit(run_id, EventType.TOOL_RESULT, payload={"note": "ok"})
    env.sink._events[run_id].append(  # type: ignore[attr-defined]
        type(env.sink._events[run_id][0])(  # type: ignore[attr-defined]
            run_id=run_id,
            seq=10_000,
            ts=env.sink._events[run_id][0].ts,  # type: ignore[attr-defined]
            event_type=EventType.ERROR,
            payload={"api_key": "abc", "msg": "Bearer abcdefghijklmnopqrstuvwxyz"},
        )
    )
    page = client.get(f"/runs/{run_id}/events", params={"after": 9_999}).json()
    assert page["events"][0]["payload"] == {"api_key": "[REDACTED]", "msg": "[REDACTED]"}


def test_healthz_and_legacy_health(env: Env):
    client = env.client()
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/health").json()["status"] == "ok"
    assert AMOUNT_SQL  # keep the shared constant referenced


def test_background_thread_run_streams_live(env: Env):
    """The default runner: POST returns at once, the SSE stream follows the run to its end."""
    from dataworker.api import ThreadRunner

    runner = ThreadRunner(1)
    env.runner = runner  # type: ignore[method-assign]
    try:
        client = env.client()
        run_id = post_run(client).json()["run_id"]
        events, end, _ = sse_frames(client, f"/runs/{run_id}/events")
        assert end is not None and end["status"] == "succeeded"
        assert events[0]["seq"] == 1 and events[-1]["seq"] == end["last_seq"]
        assert client.get(f"/runs/{run_id}").json()["status"] == "succeeded"
    finally:
        runner.shutdown()


def test_a_client_cannot_raise_the_operator_dollar_budget() -> None:
    from dataworker.api.models import RunOptions

    assert RunOptions(max_cost_usd=9_000).budget_kwargs(2.5)["max_cost_usd"] == 2.5
    assert RunOptions(max_cost_usd=1.0).budget_kwargs(2.5)["max_cost_usd"] == 1.0
    assert RunOptions().budget_kwargs(2.5)["max_cost_usd"] == 2.5
    assert "max_cost_usd" not in RunOptions().budget_kwargs(None)
    assert RunOptions(max_cost_usd=9_000).budget_kwargs(None)["max_cost_usd"] == 9_000
    assert "datasource_id" not in RunOptions(datasource_id="ds_0123456789ab").budget_kwargs()


def test_artifacts_listed_from_gateway_artifact_ids(env: Env):
    """The tool gateway records `artifact_ids` (a list) with no `status` key."""
    import polars as pl

    from dataworker.db.models import EventType
    from dataworker.execution import Provenance

    client = env.client()
    run_id = post_run(client).json()["run_id"]
    frame = pl.DataFrame({"x": [1, 2]})
    prov = Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="other",
        dialect="spark",
        tables=["t"],
        columns=frame.columns,
        started_at="2026-01-01T00:00:00Z",
        elapsed_ms=1,
        row_count=2,
        row_cap=1000,
        truncated=False,
        limit_enforced=None,
        executor_version="t",
        query_id="q-gw",
    )
    ref = env.artifacts.put(frame, prov)
    env.sink.emit(run_id, EventType.TOOL_RESULT, payload={"artifact_ids": [ref.artifact_id]})
    env.sink.emit(
        run_id, EventType.TOOL_RESULT, payload={"status": "error", "artifact_ids": ["art-nope"]}
    )
    ids = artifact_ids(client, run_id)
    assert ref.artifact_id in ids and "art-nope" not in ids
    assert client.get(f"/runs/{run_id}").json()["artifact_count"] == len(ids)


def test_run_view_trace_url_only_when_langfuse_is_configured(env: Env) -> None:
    from dataworker.observability import trace_id_for_run

    plain = env.client()
    run_id = post_run(plain).json()["run_id"]
    assert plain.get(f"/runs/{run_id}").json()["trace_url"] is None
    half = env.client(langfuse_base_url="http://localhost:3000")
    assert half.get(f"/runs/{run_id}").json()["trace_url"] is None
    on = env.client(langfuse_base_url="http://localhost:3000/", langfuse_project_id="proj-1")
    assert on.get(f"/runs/{run_id}").json()["trace_url"] == (
        f"http://localhost:3000/project/proj-1/traces/{trace_id_for_run(run_id)}"
    )
    for bad in ("javascript:alert(1)", "ftp://x", 'http://x/"><b>'):
        off = env.client(langfuse_base_url=bad, langfuse_project_id="proj-1")
        assert off.get(f"/runs/{run_id}").json()["trace_url"] is None
