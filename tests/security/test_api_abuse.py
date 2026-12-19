"""ADA-248: API abuse. Offline, through the ASGI test client. Covers body size, rate limit,
read-only demo mode, artifact scoping, CORS, header/cursor parsing, static mount traversal and the
response security headers. Known gaps are strict xfails that point at docs/security-findings.md;
fixing one flips the test and forces the marker to be removed."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dataworker.api import ApiDeps, ApiSettings, InMemoryRateLimiter, create_app
from dataworker.db.models import EventType
from tests.api.conftest import OBJECTIVE, Env, make_settings
from tests.replay.test_api import Server

__all__ = ["Server"]

STATUS_OK = 202


def post_run(c: TestClient, objective: str = OBJECTIVE, **kw: Any):
    return c.post("/runs", json={"objective": objective}, **kw)


# -- body size ---------------------------------------------------------------------------------


def test_live_mode_rejects_oversized_bodies_before_parsing(env: Env) -> None:
    c = env.client()
    r = c.post("/runs", json={"objective": "x" * 5_000_000})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
    assert r.headers["x-content-type-options"] == "nosniff"

    def chunks():  # no Content-Length: counted while streaming
        yield b'{"objective": "'
        for _ in range(600):
            yield b"x" * 10_000
        yield b'"}'

    r = c.post("/runs", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_replay_mode_body_limit_applies_to_every_write(server) -> None:  # type: ignore[no-untyped-def]
    c = server.client(max_request_bytes=256)
    for path in ("/demo/runs", "/runs/rp_x/answer", "/runs"):
        assert c.post(path, json={"pad": "x" * 2000}).status_code == 413


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b"[]",
        b"null",
        b'{"objective": 5}',
        b'{"objective": ["a"]}',
        b"\xff\xfe",
        b"{" * 5000,
    ],
)
def test_malformed_bodies_are_422_or_400_never_500(env: Env, body: bytes) -> None:
    r = env.client().post("/runs", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)
    assert "Traceback" not in r.text


def test_objective_with_control_and_bidi_characters_is_accepted_as_text_only(env: Env) -> None:
    c = env.client()
    r = post_run(c, OBJECTIVE + "‮\x00<script>alert(1)</script>")
    assert r.status_code in (STATUS_OK, 422)
    assert r.headers["content-type"].startswith("application/json")


# -- rate limit -------------------------------------------------------------------------------


def make_limited(env: Env, limit: int, **cfg: Any) -> tuple[TestClient, list[float]]:
    now = [0.0]
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
        rate_limiter=InMemoryRateLimiter(limit, window_s=60, clock=lambda: now[0]),
    )
    return TestClient(create_app(deps, make_settings(**cfg))), now


def test_rate_limit_ignores_a_spoofed_forwarded_for_header(env: Env) -> None:
    c, _ = make_limited(env, 2)
    for i in range(2):
        assert post_run(c, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code == STATUS_OK
    r = post_run(c, headers={"X-Forwarded-For": "10.0.0.99"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_malformed_forwarded_for_does_not_crash_when_trusted(env: Env) -> None:
    c, _ = make_limited(env, 50, trust_forwarded_for=True)
    for value in ("", ",", " , ", "\x7f", "a" * 5000, "[::1]:99999"):
        assert post_run(c, headers={"X-Forwarded-For": value}).status_code in (STATUS_OK, 429, 400)


# -- read-only demo mode ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/runs", {"objective": OBJECTIVE}),
        ("POST", f"/runs/run_{'a' * 32}/cancel", None),
        ("POST", f"/runs/run_{'a' * 32}/answer", {"answer": "x"}),
        ("POST", f"/runs/run_{'a' * 32}/resume", None),
        ("POST", "/runs/../runs", {"objective": OBJECTIVE}),
        ("POST", "/RUNS", {"objective": OBJECTIVE}),
        ("POST", "/runs/", {"objective": OBJECTIVE}),
    ],
)
def test_replay_only_server_never_starts_or_steers_real_runs(server, method, path, body) -> None:  # type: ignore[no-untyped-def]
    c = server.client()
    r = c.request(method, path, json=body)
    assert r.status_code in (403, 404, 405, 307, 308)
    assert server.calls == []  # no pipeline, run manager, sink or artifact store was touched
    assert r.status_code != STATUS_OK


@pytest.mark.parametrize("verb", ["PUT", "PATCH", "DELETE"])
def test_other_verbs_are_not_routed(env: Env, verb: str) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    for path in ("/runs", f"/runs/{run_id}", f"/runs/{run_id}/artifacts"):
        assert c.request(verb, path).status_code in (404, 405)


# -- artifact scoping ---------------------------------------------------------------------------


def test_artifact_of_another_run_is_never_served_even_by_guessing(env: Env) -> None:
    c = env.client()
    a = post_run(c).json()["run_id"]
    b = post_run(c, "How many orders are there in total?").json()["run_id"]
    ids = [x["artifact_id"] for x in c.get(f"/runs/{a}/artifacts").json()["artifacts"]]
    assert ids
    for aid in ids:
        assert c.get(f"/runs/{b}/artifacts/{aid}").status_code == 404
        assert c.get(f"/runs/{b}/artifacts/{aid}/download").status_code == 404


@pytest.mark.parametrize(
    "aid",
    [
        "%2e%2e",
        "..%2f..%2f",
        "%252e%252e%252f",
        "a/../../b",
        "a%00b",
        "a\\..\\b",
        "a;b",
        "*",
    ],
)
def test_artifact_ids_that_are_not_ids_are_404(env: Env, aid: str) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    r = c.get(f"/runs/{run_id}/artifacts/{aid}")
    assert r.status_code in (404, 405) and "Traceback" not in r.text


@pytest.mark.parametrize(
    "run_id", ["%2e%2e", "run_" + "z" * 32, "run_" + "A" * 32, "a" * 500, "run_%00"]
)
def test_run_ids_that_are_not_ids_are_404(env: Env, run_id: str) -> None:
    c = env.client()
    for suffix in ("", "/events", "/artifacts", "/report"):
        assert c.get(f"/runs/{run_id}{suffix}").status_code in (404, 405)


# -- CORS ---------------------------------------------------------------------------------------


def cors_client(env: Env, origins: str) -> TestClient:
    return env.client(cors_origins=origins)


def test_cors_allows_only_listed_origins_and_never_credentials(env: Env) -> None:
    c = cors_client(env, "https://ok.example")
    ok = c.get("/healthz", headers={"Origin": "https://ok.example"})
    assert ok.headers["access-control-allow-origin"] == "https://ok.example"
    assert "access-control-allow-credentials" not in ok.headers
    for origin in (
        "https://evil.example",
        "https://ok.example.evil.example",
        "http://ok.example",
        "https://OK.example.",
        "null",
        "https://ok.example:444",
    ):
        r = c.get("/healthz", headers={"Origin": origin})
        assert "access-control-allow-origin" not in r.headers, origin


def test_cors_preflight_rejects_writes_methods_and_headers_outside_the_list(env: Env) -> None:
    c = cors_client(env, "https://ok.example")
    base = {"Origin": "https://ok.example"}
    bad_method = c.options("/runs", headers={**base, "Access-Control-Request-Method": "DELETE"})
    assert bad_method.status_code == 400
    bad_header = c.options(
        "/runs",
        headers={
            **base,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-Admin",
        },
    )
    assert bad_header.status_code == 400
    evil = c.options(
        "/runs",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert evil.status_code == 400 and "access-control-allow-origin" not in evil.headers


def test_wildcard_is_not_the_default(env: Env) -> None:
    c = env.client()
    r = c.get("/healthz", headers={"Origin": "https://anywhere.example"})
    assert "access-control-allow-origin" not in r.headers


# -- Last-Event-ID and event cursors -----------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["9" * 5000, "²", "٣", "-1", "1.5", "1e3", "0x10", " 1 ", "1;2", "abc", "9" * 19],
)
def test_last_event_id_garbage_is_a_400_not_a_500(env: Env, value: str) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    r = c.get(f"/runs/{run_id}/events", headers={"Last-Event-ID": value.encode()})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_last_event_id"


def test_last_event_id_with_crlf_cannot_split_a_response(env: Env) -> None:
    """The header is validated as digits before it is used; nothing of it is echoed. h11 already
    refuses raw CR/LF in header values, so also drive the ASGI app directly."""
    c = env.client()
    run_id = post_run(c).json()["run_id"]

    async def go() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "path": f"/runs/{run_id}/events",
            "raw_path": f"/runs/{run_id}/events".encode(),
            "query_string": b"",
            "root_path": "",
            "scheme": "http",
            "headers": [(b"last-event-id", b"1\r\nSet-Cookie: pwned=1"), (b"host", b"t")],
            "client": ("1.2.3.4", 1),
            "server": ("t", 80),
        }

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            sent.append(msg)

        await c.app(scope, receive, send)  # type: ignore[arg-type]
        return sent

    sent = asyncio.run(go())
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400
    names = [k.lower() for k, _ in start["headers"]]
    assert b"set-cookie" not in names
    assert b"pwned" not in b"".join(m.get("body", b"") for m in sent)


@pytest.mark.parametrize("after", ["-1", "abc", "1e9", "99999999999999999999999", ""])
def test_after_cursor_garbage_is_validated(env: Env, after: str) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    r = c.get(f"/runs/{run_id}/events", params={"after": after})
    assert r.status_code in (200, 400, 422)


def test_event_page_limit_is_capped(env: Env) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    for limit in (0, -1, 1001, 10**9):
        assert (
            c.get(f"/runs/{run_id}/events", params={"after": 0, "limit": limit}).status_code == 422
        )


# -- static console ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/../pyproject.toml",
        "/..%2fpyproject.toml",
        "/%2e%2e/pyproject.toml",
        "/%2e%2e%2f%2e%2e%2fpyproject.toml",
        "/..%252fpyproject.toml",
        "/static/../../pyproject.toml",
        "/....//pyproject.toml",
        "/%00",
        "/index.html%00.png",
        "//etc/passwd",
        "/\\..\\pyproject.toml",
        "/.env",
        "/.git/config",
    ],
)
def test_static_mount_does_not_serve_files_outside_the_web_root(env: Env, path: str) -> None:
    r = env.client().get(path)
    assert r.status_code in (400, 404)
    assert "[project]" not in r.text and "root:" not in r.text and "[core]" not in r.text


def test_static_mount_is_get_only(env: Env) -> None:
    c = env.client()
    assert c.post("/index.html").status_code in (404, 405)
    assert c.put("/index.html").status_code in (404, 405)


def test_dev_and_test_files_are_not_published_with_the_console(env: Env) -> None:
    c = env.client()
    assert c.get("/package.json").status_code == 404
    assert c.get("/test/render.test.mjs").status_code == 404
    assert c.get("/contract.json").status_code == 404
    assert c.get("/test/").status_code == 404
    assert c.get("/assets/index-abc12345.js.map").status_code == 404


@pytest.mark.parametrize(
    "path", ["/index.html", "/", "/assets/index-abc12345.js", "/assets/style-abc12345.css"]
)
def test_console_assets_are_still_served(env: Env, path: str) -> None:
    assert env.client().get(path).status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/assets/index-abc12345.js.map",
        "/.hidden.js",
        "/assets/.env",
        "/assets/icons/../../package.json",
        "/test/contract.mjs",
        "/assets/icons/evil.exe",
        "/package-lock.json",
        "/app.test.js",
        "/%70ackage.json",
        "/app.js",  # the legacy root modules are not part of the build's allowlist
        "/src/main.tsx",
    ],
)
def test_static_allowlist_rejects_everything_else(env: Env, path: str) -> None:
    assert env.client().get(path).status_code in (400, 404)


def test_every_file_shipped_with_the_console_is_classified(fake_dist_dir: Path) -> None:
    """A new file in the build is either served on purpose or not served on purpose. Checked on the
    stand-in build, and on `web/dist` when a real build is present."""
    from dataworker.api.static import DIST_DIR, is_public_asset

    not_served = {"package.json", "contract.json", ".env"}
    roots = [fake_dist_dir] + ([DIST_DIR] if (DIST_DIR / "index.html").is_file() else [])
    for root in roots:
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(root).as_posix()
            if rel.endswith(".map") or rel in not_served:
                assert not is_public_asset(rel), rel
            else:
                assert is_public_asset(rel), rel


# -- response headers -------------------------------------------------------------------------


def test_every_response_carries_the_security_headers_in_both_modes(env: Env, server) -> None:  # type: ignore[no-untyped-def]
    for c in (env.client(), server.client()):
        for path in ("/healthz", "/nope", "/"):
            h = c.get(path).headers
            assert h["x-content-type-options"] == "nosniff", path
            assert "referrer-policy" in h and "permissions-policy" in h, path
        assert c.get("/healthz").headers["cache-control"] == "no-store"


def test_console_has_a_content_security_policy(env: Env) -> None:
    h = env.client().get("/").headers
    csp = {d.split()[0]: d.split()[1:] for d in h["content-security-policy"].split("; ")}
    assert csp["default-src"] == ["'self'"] and csp["frame-ancestors"] == ["'none'"]
    assert csp["script-src"] == ["'self'"]  # no inline script, no eval
    assert "'unsafe-inline'" not in h["content-security-policy"]
    assert "'unsafe-eval'" not in h["content-security-policy"]
    assert csp["object-src"] == ["'none'"] and csp["base-uri"] == ["'none'"]
    assert h["referrer-policy"] == "no-referrer" and "camera=()" in h["permissions-policy"]


def test_csp_can_be_extended_for_a_remote_api_but_not_injected(env: Env) -> None:
    h = (
        env.client(csp_connect_src="https://api.example.com,'unsafe-inline';script-src,*")
        .get("/")
        .headers
    )
    assert "connect-src 'self' https://api.example.com;" in h["content-security-policy"]
    assert "unsafe-inline" not in h["content-security-policy"]


def test_api_docs_are_not_broken_by_the_console_csp(env: Env) -> None:
    assert "content-security-policy" not in env.client().get("/docs").headers


def test_console_html_has_no_inline_script_handler_or_style() -> None:
    """The source page and, when a build is present, the built page (Vite must not inline)."""
    import re

    from dataworker.api.static import DIST_DIR

    pages = [Path(__file__).resolve().parents[2] / "web" / "index.html"]
    if (DIST_DIR / "index.html").is_file():
        pages.append(DIST_DIR / "index.html")
    for page in pages:
        html = page.read_text()
        assert not re.search(r"<script(?![^>]*\ssrc=)", html), page  # every script is external
        assert not re.search(r"\s(on[a-z]+|style)=", html) and "<style" not in html, page


def test_error_bodies_do_not_leak_internals(env: Env, tmp_path: Path) -> None:
    c = env.client()
    for r in (
        c.get("/runs/nope"),
        c.post("/runs", json={}),
        c.post("/runs", content=b"{", headers={"Content-Type": "application/json"}),
    ):
        assert str(tmp_path) not in r.text and "site-packages" not in r.text
        assert "Traceback" not in r.text


# -- stream exhaustion (finding) -----------------------------------------------------------------


def test_settings_cap_concurrent_event_streams() -> None:
    assert any(
        "sse" in name and (("max" in name and "stream" in name) or "concurrent" in name)
        for name in ApiSettings.model_fields
    )


def test_streams_end_on_their_own_when_the_run_is_over(env: Env) -> None:
    c = env.client()
    run_id = post_run(c).json()["run_id"]
    env.sink.emit(run_id, EventType.TOOL_RESULT, payload={"kind": "noop"})
    with c.stream("GET", f"/runs/{run_id}/events") as r:
        text = "".join(r.iter_text())
    assert "event: end" in text  # a finished run closes the stream: no leaked open connection
