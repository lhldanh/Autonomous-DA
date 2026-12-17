"""`GET /runs/{id}/agents` and `agent_run_id` on event JSON (ADA-213)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dataworker.agents import (
    AgentBudget,
    AgentUsage,
    InMemoryAgentRunRepository,
    agent_run_id,
)
from dataworker.api import ApiDeps, create_app
from dataworker.api.agent_tree import synthesize_agents
from dataworker.api.replay import ReplayHub
from dataworker.db.models import AgentRole, AgentStatus, EventType
from dataworker.events import EventRecord
from dataworker.replay import FixtureStore, ReplaySessions
from tests.api.conftest import Env, make_settings
from tests.api.test_web_contract import check
from tests.replay.conftest import FakeClock, ev, make_fixture

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def client_with(env: Env, repo: InMemoryAgentRunRepository | None) -> TestClient:
    cfg = make_settings(sse_poll_s=0.01, sse_heartbeat_s=0.05)
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
        agents=repo,
    )
    return TestClient(create_app(deps, cfg))


def test_events_carry_agent_run_id_and_agents_is_empty_without_a_repository(env: Env):
    client = client_with(env, None)
    run_id = client.post("/runs", json={"objective": "Which statuses?"}).json()["run_id"]
    page = client.get(f"/runs/{run_id}/events", params={"after": 0}).json()
    assert page["events"] and all("agent_run_id" in e for e in page["events"])
    assert all(e["agent_run_id"] is None for e in page["events"])
    check(page["events"][0], "event")
    r = client.get(f"/runs/{run_id}/agents")
    assert r.status_code == 200
    body = r.json()
    check(body, "agent_list")
    assert body == {"run_id": run_id, "agents": []}
    assert client.get("/runs/nope/agents").status_code == 404


def test_agents_returns_the_tree_redacted_and_capped(env: Env):
    repo = InMemoryAgentRunRepository()
    client = client_with(env, repo)
    run_id = client.post("/runs", json={"objective": "Which statuses?"}).json()["run_id"]
    orch = agent_run_id(run_id, None, "orchestrator")
    repo.create(run_id, AgentRole.ORCHESTRATOR, id=orch)
    repo.start(orch)
    secret = "sk-" + "a" * 30
    a = agent_run_id(run_id, orch, "s1")
    repo.create(
        run_id,
        AgentRole.INVESTIGATOR,
        id=a,
        parent_agent_run_id=orch,
        brief={"question": "Q " + "x" * 1000, "hypothesis": "h"},
        budget=AgentBudget(max_tokens=5000, max_steps=6),
    )
    repo.start(a)
    repo.finish(
        a,
        AgentStatus.FAILED,
        result_summary=f"token {secret} leaked " + "y" * 3000,
        usage=AgentUsage(tokens=1200, steps=3, sql_calls=2),
        error=f"boom {secret}",
        findings_count=0,
    )
    body = client.get(f"/runs/{run_id}/agents").json()
    check(body, "agent_list")
    assert [x["role"] for x in body["agents"]] == ["orchestrator", "investigator"]
    child = body["agents"][1]
    assert child["parent_id"] == orch and body["agents"][0]["parent_id"] is None
    assert child["status"] == "failed" and child["budget"]["max_tokens"] == 5000
    assert child["usage"] == {"tokens": 1200, "steps": 3, "sql_calls": 2}
    assert len(child["brief_summary"]) <= 240 and len(child["result_summary"]) <= 400
    assert secret not in json.dumps(body)
    assert child["error"] and "sk-" not in child["error"]
    assert child["started_at"] and child["finished_at"]


def _e(seq: int, ms: int, agent: str | None, kind: str | None = None, **kw: Any) -> EventRecord:
    payload = {"kind": kind, **kw.pop("payload", {})} if kind else kw.pop("payload", {})
    return EventRecord(
        run_id="r",
        seq=seq,
        ts=T0 + timedelta(milliseconds=ms),
        event_type=kw.pop("event_type", EventType.TOOL_RESULT),
        node="execute",
        payload=payload,
        agent_run_id=agent,
        **kw,
    )


def fanout_events() -> list[EventRecord]:
    return [
        _e(1, 0, None, "plan_saved"),
        _e(2, 10, "o", "fan_out_started", payload={"agent_run_ids": ["a1", "a2"], "wave": 0}),
        _e(
            3,
            20,
            "a1",
            "investigator_started",
            payload={"agent_run_id": "a1", "step_id": "s1", "budget": {"max_tokens": 9000}},
        ),
        _e(4, 25, "a2", "investigator_started", payload={"agent_run_id": "a2", "step_id": "s2"}),
        _e(5, 30, "a1", event_type=EventType.LLM_CALL, input_tokens=100, output_tokens=20),
        _e(
            6,
            80,
            "a2",
            "investigator_finished",
            payload={"agent_run_id": "a2", "status": "failed", "findings": 0, "error": "timeout"},
        ),
        _e(
            7,
            90,
            "a1",
            "investigator_finished",
            payload={"agent_run_id": "a1", "status": "succeeded", "findings": 2, "tokens": 400},
        ),
        _e(8, 95, "o", "fan_out_collected", payload={"done": ["s1"]}),
    ]


def test_synthesize_agents_from_tagged_events():
    agents = {a.id: a for a in synthesize_agents(fanout_events())}
    assert list(agents) == ["o", "a1", "a2"]
    assert agents["o"].role == "orchestrator" and agents["o"].status == "succeeded"
    assert agents["a1"].parent_id == "o" and agents["a1"].status == "succeeded"
    assert agents["a1"].findings_count == 2 and agents["a1"].usage.tokens == 400
    assert agents["a1"].budget.max_tokens == 9000 and agents["a1"].brief_summary == "Plan step s1"
    assert agents["a2"].status == "failed" and agents["a2"].error == "timeout"
    assert agents["a2"].finished_at is not None


def test_synthesize_agents_is_empty_without_tags_and_tolerates_missing_events():
    assert synthesize_agents([_e(1, 0, None, "plan_saved")]) == []
    only_finish = [_e(1, 0, "x", "investigator_finished", payload={"status": "succeeded"})]
    (agent,) = synthesize_agents(only_finish)
    assert agent.role == "investigator" and agent.parent_id is None and agent.status == "succeeded"
    declared = [_e(1, 0, "o", "fan_out_started", payload={"agent_run_ids": ["ghost"]})]
    assert [(a.id, a.status) for a in synthesize_agents(declared)] == [
        ("o", "running"),
        ("ghost", "pending"),
    ]


def test_replay_session_gets_a_tree_from_tagged_fixture_events(tmp_path: Path):
    def tag(e: dict[str, Any], agent: str) -> dict[str, Any]:
        return {**e, "agent_run_id": agent}

    events = [
        ev(1, 0, "tool_result", "pipeline", kind="run_started", objective="Fan"),
        tag(
            ev(2, 100, "tool_result", "execute", kind="fan_out_started", agent_run_ids=["a1"]), "o"
        ),
        tag(
            ev(
                3,
                200,
                "tool_result",
                "execute",
                kind="investigator_started",
                agent_run_id="a1",
                step_id="s1",
            ),
            "a1",
        ),
        tag(
            ev(
                4,
                900,
                "tool_result",
                "execute",
                kind="investigator_finished",
                agent_run_id="a1",
                status="succeeded",
                findings=1,
                tokens=50,
            ),
            "a1",
        ),
        tag(ev(5, 950, "tool_result", "execute", kind="fan_out_collected", done=["s1"]), "o"),
        ev(
            6,
            1000,
            "tool_result",
            "pipeline",
            kind="final_report",
            report_kind="full",
            markdown="# R",
        ),
    ]
    root = tmp_path / "fx"
    root.mkdir()
    (root / "fan.json").write_text(json.dumps(make_fixture(events)))
    plain = [events[0], {**events[-1], "seq": 2}]
    (root / "plain.json").write_text(json.dumps(make_fixture(plain)))
    (root / "catalog.json").write_text(
        json.dumps(
            {
                "version": 1,
                "fixtures": [
                    {"id": i, "title": i, "objective": "o", "description": "d"}
                    for i in ("fan", "plain")
                ],
            }
        )
    )
    clock = FakeClock()

    async def sleep(seconds: float) -> None:
        clock.advance(seconds)

    hub = ReplayHub(FixtureStore(root), ReplaySessions(clock=clock), sleep=sleep)
    deps = ApiDeps(
        pipeline_factory=lambda *_a: None,  # type: ignore[arg-type,return-value]
        runs=None,  # type: ignore[arg-type]
        sink=None,  # type: ignore[arg-type]
        artifacts=None,  # type: ignore[arg-type]
        replay=hub,
    )
    client = TestClient(create_app(deps, make_settings(demo_replay_only=True)))
    rid = client.post("/demo/runs", json={"fixture_id": "fan", "speed": "instant"}).json()["run_id"]
    page = client.get(f"/runs/{rid}/events", params={"after": 0}).json()
    assert {e["agent_run_id"] for e in page["events"]} == {None, "o", "a1"}
    body = client.get(f"/runs/{rid}/agents").json()
    check(body, "agent_list")
    assert [(a["id"], a["parent_id"], a["status"]) for a in body["agents"]] == [
        ("o", None, "succeeded"),
        ("a1", "o", "succeeded"),
    ]
    other = client.post("/demo/runs", json={"fixture_id": "plain", "speed": "instant"}).json()
    assert client.get(f"/runs/{other['run_id']}/agents").json()["agents"] == []


def test_fixture_export_keeps_agent_tags_and_plain_events_stay_unchanged():
    from dataworker.cli import build_fixture
    from dataworker.cli.fixture import parse_fixture

    fx = build_fixture(fanout_events())
    tagged = [e for e in fx["events"] if "agent_run_id" in e]
    assert len(tagged) == 7 and "agent_run_id" not in fx["events"][0]
    back = parse_fixture(fx)
    assert [e.agent_run_id for e in back.events] == [e.agent_run_id for e in fanout_events()]


def test_usage_is_summarised_per_tier_with_cost(env: Env):
    from types import SimpleNamespace

    import pytest

    from dataworker.api.service import RunService
    from dataworker.events import InMemoryEventSink

    sink = InMemoryEventSink()  # a clean stream: only the calls below
    for key, node, model, tin, tout in (
        ("u1", "plan", "gpt-4.1", 1000, 100),
        ("u2", "investigator.model", "gpt-4.1-mini-2025-04-14", 2000, 200),
        ("u3", "reflect", "unpriced", 1, 1),
    ):
        sink.emit(
            "r",
            EventType.LLM_CALL,
            node=node,
            payload={"model": model},
            input_tokens=tin,
            output_tokens=tout,
            idempotency_key=key,
        )
    body = RunService(SimpleNamespace(sink=sink, prices=None), lambda job: None).usage("r")  # type: ignore[arg-type]
    tiers = {t.tier: t for t in body.tiers}
    assert tiers["planner"].cost_usd == pytest.approx(0.0028)
    assert tiers["investigator"].models == ["gpt-4.1-mini-2025-04-14"]
    assert tiers["orchestrator"].cost_usd is None and body.total_cost_usd is None
    assert body.total_tokens == 3302


def test_usage_route_exists_and_404s_for_unknown_runs(env: Env):
    client = client_with(env, None)
    run_id = client.post("/runs", json={"objective": "Which statuses?"}).json()["run_id"]
    body = client.get(f"/runs/{run_id}/usage").json()
    assert body["run_id"] == run_id and body["total_tokens"] > 0
    assert client.get("/runs/nope/usage").status_code == 404
