from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from dataworker.api import create_app
from dataworker.api.demo_fake import LABEL, build_demo_deps
from tests.api.conftest import make_settings


def wait_for(client: TestClient, run_id: str, status: str) -> dict:
    view: dict = {}
    for _ in range(200):
        view = client.get(f"/runs/{run_id}").json()
        if view["status"] == status:
            return view
        time.sleep(0.05)
    raise AssertionError(f"run never reached {status}: {view}")


def test_demo_fake_runs_a_clarified_question_end_to_end(tmp_path: Path):
    app = create_app(build_demo_deps(tmp_path / "a"), make_settings(sse_poll_s=0.01))
    with TestClient(app) as client:
        # a question the semantic layer finds ambiguous: pause, answer, report
        run_id = client.post("/runs", json={"objective": "What was the total revenue in 2017?"})
        run_id = run_id.json()["run_id"]
        paused = wait_for(client, run_id, "paused")
        assert "revenue" in paused["question"].lower()
        assert client.post(f"/runs/{run_id}/answer", json={"answer": "a"}).status_code == 202
        done = wait_for(client, run_id, "succeeded")
        assert LABEL in done["report"] and done["report_kind"] == "full"
        aid = client.get(f"/runs/{run_id}/artifacts").json()["artifacts"][0]["artifact_id"]
        assert client.get(f"/runs/{run_id}/artifacts/{aid}").json()["preview"]["rows"]

        # an unambiguous question, twice: the script is reusable
        for _ in range(2):
            rid = client.post("/runs", json={"objective": "Which statuses are most common?"})
            wait_for(client, rid.json()["run_id"], "succeeded")
        assert client.get("/").status_code == 200
