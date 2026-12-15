"""The console's contract (`dataworker/web/contract.json`) against the real app, offline.

The same file is checked against the mock backend by `dataworker/web/test/render.test.mjs`, so
the mock cannot drift from the real shapes and `api.js` can rely on them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dataworker.api.static import WEB_DIR, mount_web
from tests.api.conftest import AMBIGUOUS, COUNT_SQL, ONE_STEP, Env
from tests.api.test_api import post_run
from tests.pipeline.fakes import new_model, sql_reply

CONTRACT = json.loads((WEB_DIR / "contract.json").read_text())
SHAPES: dict[str, Any] = CONTRACT["shapes"]


def validate(value: Any, spec: Any, path: str = "$") -> list[str]:
    """The tiny spec language documented in contract.json (mirrors test/contract.mjs)."""
    if isinstance(spec, str):
        token = spec
        if token.endswith("?"):
            if value is None:
                return []
            token = token[:-1]
        if token.startswith("enum:"):
            ok = value in token[5:].split("|")
            return [] if ok else [f"{path}: {value!r} not in {token[5:]}"]
        checks = {
            "string": lambda v: isinstance(v, str),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
            "boolean": lambda v: isinstance(v, bool),
            "object": lambda v: isinstance(v, dict),
            "any": lambda _v: True,
        }
        if token not in checks:
            return [f"{path}: unknown type token {token}"]
        return [] if checks[token](value) else [f"{path}: expected {token}, got {value!r:.40}"]
    if isinstance(spec, list):
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        return [e for i, v in enumerate(value) for e in validate(v, spec[0], f"{path}[{i}]")]
    if "$ref" in spec:
        return validate(value, SHAPES[spec["$ref"]], path)
    if not isinstance(value, dict):
        return [f"{path}: expected object"]
    errors: list[str] = []
    for key, sub in spec.items():
        if key not in value:
            errors.append(f"{path}.{key}: missing")
        else:
            errors += validate(value[key], sub, f"{path}.{key}")
    return errors


def check(value: Any, shape: str) -> None:
    errors = validate(value, SHAPES[shape], shape)
    assert not errors, errors


def sse(
    client: TestClient, url: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    events: list[dict[str, Any]] = []
    ends: list[dict[str, Any]] = []
    names: set[str] = set()
    name = ""
    with client.stream("GET", url) as r:
        for line in r.iter_lines():
            if line.startswith("event:"):
                name = line[6:].strip()
                names.add(name)
            elif line.startswith("data:"):
                (ends if name == CONTRACT["sse"]["end_event_name"] else events).append(
                    json.loads(line[5:])
                )
    return events, ends, names


def test_validator_rejects_wrong_shapes():
    assert validate({"run_id": 1}, {"run_id": "string"})
    assert validate({}, {"run_id": "string"})
    assert validate("x", "enum:a|b")
    assert not validate(None, "string?")
    assert validate({"a": [1, "x"]}, {"a": ["integer"]})


def test_clarification_flow_matches_the_contract(env: Env):
    env.clarify = True
    env.model = new_model(plan=[ONE_STEP], generate=[sql_reply(COUNT_SQL)])
    client = env.client()

    accepted = post_run(client, AMBIGUOUS)
    assert accepted.status_code == 202
    check(accepted.json(), "run_accepted")
    run_id = accepted.json()["run_id"]

    paused = client.get(f"/runs/{run_id}").json()
    check(paused, "run_view")
    assert paused["status"] == "paused" and paused["question"] and paused["report"] is None

    page = client.get(f"/runs/{run_id}/events", params={"after": 0}).json()
    check(page, "events_page")
    assert page["done"] and page["status"] == "paused"
    asked = next(e for e in page["events"] if e["payload"].get("kind") == "clarification_asked")
    assert asked["event_type"] == "checkpoint"
    check(asked["payload"], "clarification_asked_payload")
    option_ids = [o["id"] for o in asked["payload"]["questions"][0]["options"]]

    events, ends, names = sse(client, f"/runs/{run_id}/events")
    assert names == {CONTRACT["sse"]["event_name"], CONTRACT["sse"]["end_event_name"]}
    assert len(ends) == 1 and ends[0]["status"] == "paused"
    check(ends[0], "sse_end")
    for e in events:
        check(e, "event")

    answered = client.post(f"/runs/{run_id}/answer", json={"answer": option_ids[0]})
    assert answered.status_code == 202
    check(answered.json(), "cancel_response")
    again = client.post(f"/runs/{run_id}/answer", json={"answer": "a"})
    assert again.status_code == 409
    check(again.json(), "error_body")
    assert again.json()["error"]["code"] == "not_waiting_for_answer"

    done = client.get(f"/runs/{run_id}").json()
    check(done, "run_view")
    assert done["status"] == "succeeded" and done["question"] is None
    assert done["report_kind"] == "full" and "## Findings" in done["report"]
    check(done["budgets_used"], "budgets_used")

    rest, ends, _ = sse(client, f"/runs/{run_id}/events")
    assert ends[0]["status"] == "succeeded"
    kinds = {e["payload"].get("kind") for e in rest}
    assert {"clarification_resolved", "final_report"} <= kinds
    for e in rest:
        check(e, "event")
        assert e["event_type"] in CONTRACT["event_types"]
    assert next(e for e in rest if e["payload"].get("kind") == "final_report")["payload"][
        "markdown"
    ].startswith("# Report")

    listing = client.get(f"/runs/{run_id}/artifacts").json()
    check(listing, "artifact_list")
    aid = listing["artifacts"][0]["artifact_id"]
    assert re.fullmatch(r"art-[a-z0-9]{6,}", aid)  # what the console turns into a link
    assert f"`{aid}`" in done["report"]
    detail = client.get(f"/runs/{run_id}/artifacts/{aid}").json()
    check(detail, "artifact_detail")
    assert detail["preview"]["rows"] and detail["sql"].startswith("SELECT")


def test_statuses_and_errors_match_the_contract(env: Env):
    client = env.client()
    run_id = post_run(client).json()["run_id"]
    view = client.get(f"/runs/{run_id}").json()
    check(view, "run_view")
    assert (
        view["status"] in CONTRACT["statuses"] and view["status"] in CONTRACT["terminal_statuses"]
    )
    check(client.post(f"/runs/{run_id}/cancel").json(), "cancel_response")

    for r in (
        client.get("/runs/nope"),
        client.get(f"/runs/{run_id}/artifacts/art-000000000000"),
        client.post("/runs", json={"objective": ""}),
        client.post(f"/runs/{run_id}/answer", json={"answer": "x"}),
    ):
        assert r.status_code >= 400
        check(r.json(), "error_body")


def test_api_js_uses_the_contract_names():
    api_js = (WEB_DIR / "api.js").read_text()
    sse_cfg = CONTRACT["sse"]
    assert f'"{sse_cfg["event_name"]}"' in api_js and f'"{sse_cfg["end_event_name"]}"' in api_js
    # `?after=` makes the API answer JSON, so the EventSource URL must not carry it
    assert "new EventSource(url)" in api_js
    for stale in ("non_interactive", "clarification_requested", "awaiting_"):
        assert stale not in api_js


@pytest.fixture
def raw_client(env: Env) -> TestClient:
    return env.client()


def test_console_is_served_after_the_api_routes(raw_client: TestClient):
    r = raw_client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "<title>" in r.text
    for path, mime in (
        ("/app.js", "javascript"),
        ("/app.css", "text/css"),
        ("/api.js", "javascript"),
    ):
        r = raw_client.get(path)
        assert r.status_code == 200 and mime in r.headers["content-type"], path
    assert raw_client.get("/contract.json").status_code == 404  # shipped, not served (SEC-09)
    # API routes win over the static mount
    assert raw_client.get("/healthz").json()["status"] == "ok"
    assert raw_client.get("/docs").status_code == 200
    assert raw_client.get("/openapi.json").status_code == 200
    # no listing, no traversal, unknown paths use the JSON error body
    for path in (
        "/assets/",
        "/assets",
        "/test/",
        "/nope.js",
        "/%2e%2e/pyproject.toml",
        "/..%2f..%2fpyproject.toml",
    ):
        r = raw_client.get(path, follow_redirects=False)
        assert r.status_code in (404, 307), (path, r.status_code)
        assert "Index of" not in r.text and "dependencies" not in r.text
    r = raw_client.get("/nope.js")
    check(r.json(), "error_body")
    assert raw_client.post("/app.js").status_code == 405


def test_missing_web_dir_does_not_break_the_app(tmp_path: Path):
    app = FastAPI()
    assert mount_web(app, tmp_path / "missing") is False
    assert mount_web(app) is True
