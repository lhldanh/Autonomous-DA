"""The orchestrator agent loop (`PIPELINE_ORCHESTRATOR_TOOLS`): offline, with a scripted chat model
and fake investigator runners. Covers spawn / collect / cancel, the budget and parallelism
refusals, the fallback to the deterministic scheduler and the flag-off path."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from dataworker.agents import InvestigatorBrief
from dataworker.db.models import AgentRole, AgentStatus
from dataworker.events import RunCancelled
from dataworker.investigator import InvestigatorResult
from dataworker.orchestrator import BudgetConfig
from dataworker.orchestrator.agent import (
    ORCHESTRATOR_RULES,
    OrchestratorAgent,
    OrchestratorAgentConfig,
)
from dataworker.orchestrator.fanout import (
    EVENT_ORCH_DECISION,
    EVENT_ORCH_STARTED,
    EVENT_ORCH_STOPPED,
    AgentContext,
    FanOutConfig,
)
from dataworker.planning import StepStatus
from tests.orchestrator.test_fanout import (
    RUN,
    Harness,
    fanout_threads,
    finding_for,
    ok_runner,
    sid,
)


def call(name: str, args: dict[str, Any], id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def say(text: str, *calls: dict[str, Any]) -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))


class ScriptedOrchestrator(BaseChatModel):
    """Plays back AI messages. A step may be a callable that sees the conversation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[Any]
    seen: list[list[BaseMessage]] = []  # noqa: RUF012
    bound: list[list[str]] = []  # noqa: RUF012
    tokens: int = 40

    @property
    def _llm_type(self) -> str:
        return "scripted-orchestrator"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.seen.append(list(messages))
        assert self.script, "the orchestrator was called more often than the script allows"
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        msg: AIMessage = step(list(messages)) if callable(step) else step  # type: ignore[assignment]
        msg = msg.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": self.tokens // 2,
                    "output_tokens": self.tokens // 2,
                    "total_tokens": self.tokens,
                }
            }
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        self.bound.append([getattr(t, "name", str(t)) for t in tools])
        return self.bind(**kwargs)


def model_for(*script: Any, **kw: Any) -> ScriptedOrchestrator:
    return ScriptedOrchestrator(script=list(script), seen=[], bound=[], **kw)


def results_of(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Tool results the model was shown, in order, as parsed JSON."""
    return [json.loads(str(m.content)) for m in messages if isinstance(m, ToolMessage)]


def wire(h: Harness, model: BaseChatModel, **cfg: Any) -> OrchestratorAgent:
    agent = OrchestratorAgent(model, config=OrchestratorAgentConfig(collect_wait_s=5.0, **cfg))
    h.fan.orchestrator_loop = agent
    return agent


def decisions(h: Harness) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in h.sink.list_events(RUN, agent_run_id=h.fan.orchestrator_id)
        if e.payload.get("kind") == EVENT_ORCH_DECISION
    ]


def kinds(h: Harness) -> list[str]:
    return [str(e.payload.get("kind")) for e in h.sink.list_events(RUN)]


def fast(**kw: Any) -> FanOutConfig:
    return FanOutConfig(poll_interval_s=0.01, **kw)


# -- spawn two, collect ---------------------------------------------------------------------
def test_spawn_two_collect_and_stop() -> None:
    model = model_for(
        say(
            "s1 and s2 are independent, start both",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),
            call("spawn_investigation", {"step_id": "s2"}, "c2"),
        ),
        say("wait for both", call("collect_findings", {"all": True, "wait": "all"}, "c3")),
        say("The two findings answer the objective."),
    )
    h = Harness(("s1", "s2", "s3"), ok_runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())

    assert sorted(result.done_step_ids) == ["s1", "s2"]  # s3 was not worth starting: a decision
    assert {f.id for f in result.findings} == {"f-s1", "f-s2"}
    assert {f.id for f in h.ledger.list(RUN)} == {"f-s1", "f-s2"}
    assert h.step_status("s3") is StepStatus.PENDING
    assert result.tokens_used == 200 + 3 * 40  # two investigators + three orchestrator calls

    # the tree: one orchestrator run, parent of two investigator runs, usage on the parent
    orch = h.agents.get(h.fan.orchestrator_id)
    assert orch is not None and orch.role is AgentRole.ORCHESTRATOR
    assert orch.status is AgentStatus.RUNNING or orch.status is AgentStatus.SUCCEEDED
    rows = h.investigators()
    assert len(rows) == 2 and all(r.parent_agent_run_id == orch.id for r in rows)
    assert all(r.status is AgentStatus.SUCCEEDED for r in rows)

    # every decision is an event with tool, args and reason, tagged with the orchestrator run
    ds = decisions(h)
    assert [d["tool"] for d in ds] == [
        "spawn_investigation",
        "spawn_investigation",
        "collect_findings",
    ]
    assert ds[0]["args"] == {"step_id": "s1"} and ds[0]["reason"].startswith("s1 and s2")
    assert all(d["ok"] for d in ds) and ds[2]["turn"] == 2
    assert kinds(h).count(EVENT_ORCH_STARTED) == 1 and kinds(h).count(EVENT_ORCH_STOPPED) == 1
    stopped = next(
        e.payload for e in h.sink.list_events(RUN) if e.payload.get("kind") == EVENT_ORCH_STOPPED
    )
    assert stopped["reason"] == "finished" and stopped["fallback"] is False
    assert stopped["spawned"] == 2 and stopped["turns"] == 3
    # the gateway logged each call like any other tool
    assert (
        sum(1 for e in h.sink.list_events(RUN) if e.node == "orchestrator" and "tool" in e.payload)
        >= 3
    )

    # the model only sees the dispatch tools, the objective, the plan and structured findings
    assert sorted(model.bound[0]) == [
        "cancel_investigation",
        "collect_findings",
        "request_clarification",
        "spawn_investigation",
    ]
    first = model.seen[0]
    assert (
        isinstance(first[0], SystemMessage)
        and str(first[0].content).strip() == ORCHESTRATOR_RULES.strip()
    )
    text = "\n".join(str(m.content) for m in first)
    assert "why did revenue fall?" in text and "S s1 [pending]" in text
    assert "Ready steps: s1, s2, s3" in text
    collected = results_of(model.seen[2])[-1]["data"]
    assert collected["still_running"] == 0
    by_handle = {r["handle"]: r for r in collected["investigations"]}
    assert by_handle["inv-1"]["status"] == "succeeded" and by_handle["inv-1"]["step_id"] == "s1"
    [f] = by_handle["inv-1"]["findings"]
    assert f["claim"] == "claim s1" and f["evidence_artifact_ids"] == ["art-s1"]
    assert "final_answer" not in json.dumps(collected) and "done s1" not in json.dumps(collected)
    assert not fanout_threads()


def test_hypothesis_target_starts_its_first_ready_step() -> None:
    model = model_for(
        say("start the hypothesis", call("spawn_investigation", {"hypothesis_id": "h1"}, "c1")),
        say("collect", call("collect_findings", {"all": True}, "c2")),
        say("done"),
    )
    h = Harness(("s1", "s2"), ok_runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())
    assert result.done_step_ids == ["s1"]  # one spawn = one step
    spawned = results_of(model.seen[1])[0]["data"]
    assert spawned["step_id"] == "s1" and spawned["hypothesis_id"] == "h1"


# -- cancel ---------------------------------------------------------------------------------
def test_cancel_one_stuck_investigator_leaves_the_other() -> None:
    s2_running = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":  # finishes only once s2 is really running (not merely queued)
            s2_running.wait(5)
        if sid(brief) == "s2":  # stuck: only the cancel token ends it
            s2_running.set()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                ctx.check()
                time.sleep(0.005)
        return finding_for(ctx, sid(brief))

    model = model_for(
        say(
            "start both",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),
            call("spawn_investigation", {"step_id": "s2"}, "c2"),
        ),
        say("s1 first", call("collect_findings", {"handles": ["inv-1"], "wait": "any"}, "c3")),
        say(
            "s2 is stuck",
            call("cancel_investigation", {"handle": "inv-2", "reason": "stuck, no progress"}, "c4"),
        ),
        say("settle it", call("collect_findings", {"handles": ["inv-2"], "wait": "all"}, "c5")),
        say("enough"),
    )
    h = Harness(("s1", "s2", "s3"), runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())

    assert result.done_step_ids == ["s1"]
    cancelled = results_of(model.seen[4])[-1]["data"]["investigations"][0]
    assert cancelled["handle"] == "inv-2" and cancelled["status"] == "cancelled"
    assert cancelled["findings"] == []
    # the step goes back to pending (like any replan cancel) and is NOT re-run by the orchestrator
    assert h.step_status("s2") is StepStatus.PENDING
    by_step = {
        InvestigatorBrief.from_record(r.brief).plan_step_ids[0]: r for r in h.investigators()
    }
    assert by_step["s2"].status is AgentStatus.CANCELLED
    assert by_step["s1"].status is AgentStatus.SUCCEEDED
    ev = [
        e.payload
        for e in h.sink.list_events(RUN, agent_run_id=by_step["s2"].id)
        if e.payload.get("kind") == "investigator_cancelled"
    ]
    assert ev and ev[0]["reason"] == "replan"
    cancel_decision = next(d for d in decisions(h) if d["tool"] == "cancel_investigation")
    assert (
        cancel_decision["reason"] == "s2 is stuck" and cancel_decision["args"]["handle"] == "inv-2"
    )
    assert not fanout_threads()


def test_cancelling_a_finished_or_unknown_handle_is_a_clear_error() -> None:
    model = model_for(
        say("go", call("spawn_investigation", {"step_id": "s1"}, "c1")),
        say("wait", call("collect_findings", {"all": True, "wait": "all"}, "c2")),
        say(
            "too late",
            call("cancel_investigation", {"handle": "inv-1", "reason": "nothing to do"}, "c3"),
            call("cancel_investigation", {"handle": "inv-9", "reason": "nothing to do"}, "c4"),
        ),
        say("done"),
    )
    h = Harness(("s1", "s2"), ok_runner, config=fast())
    wire(h, model)
    h.fan.execute(h.state())
    late, unknown = results_of(model.seen[3])[-2:]
    assert late["ok"] is False and late["code"] == "not_running"
    assert unknown["ok"] is False and unknown["code"] == "not_found" and "inv-1" in unknown["hint"]


# -- refusals -------------------------------------------------------------------------------
def test_budget_pool_refusals() -> None:
    # 20_000 tokens, 25% reserve: 15_000 spendable; min grant 2_000
    model = model_for(
        say(
            "try three",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),  # equal share: 5_000
            call("spawn_investigation", {"step_id": "s2", "sub_budget_tokens": 12_000}, "c2"),
            call("spawn_investigation", {"step_id": "s2", "sub_budget_tokens": 10_000}, "c3"),
        ),
        say("pool is empty now", call("spawn_investigation", {"step_id": "s3"}, "c4")),
        say("stop"),
        tokens=0,
    )
    gate = {"open": False}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        while not gate["open"] and not ctx.should_stop():
            time.sleep(0.005)
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2", "s3"),
        runner,
        config=fast(),
        budgets=BudgetConfig(max_tokens=20_000),
    )
    wire(h, model)
    try:
        # the stop reply ends the loop while s1 and s2 run: open the gate from the model's turn
        model.script[-1] = lambda _m: (gate.update(open=True), say("stop"))[1]
        result = h.fan.execute(h.state())
    finally:
        gate["open"] = True
    first = results_of(model.seen[1])
    assert first[0]["ok"] is True and first[0]["data"]["budget_tokens"] == 5_000
    assert first[1]["ok"] is False and first[1]["code"] == "budget_exceeded"
    assert "10000 tokens are unassigned" in first[1]["message"] and first[1]["repairable"] is True
    assert first[2]["ok"] is True and first[2]["data"]["budget_tokens"] == 10_000
    assert first[2]["data"]["pool_tokens_left"] == 0
    refused = results_of(model.seen[2])[-1]
    assert refused["ok"] is False and refused["code"] == "budget_exceeded"
    assert "minimum grant is 2000" in refused["message"]
    # sum of grants never exceeded the spendable part of the run budget
    grants = [r.budget.max_tokens or 0 for r in h.investigators()]
    assert sum(grants) <= 15_000 and sorted(grants) == [5_000, 10_000]
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    ds = decisions(h)
    assert [d["ok"] for d in ds] == [True, False, True, False]
    assert ds[1]["code"] == "budget_exceeded"


def test_parallelism_limit_refuses_and_a_slot_frees_up() -> None:
    gate = {"open": False}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        while sid(brief) == "s1" and not gate["open"] and not ctx.should_stop():
            time.sleep(0.005)
        return finding_for(ctx, sid(brief))

    def release(_m: list[BaseMessage]) -> AIMessage:
        gate["open"] = True
        return say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c3"))

    model = model_for(
        say(
            "two at once",
            call("spawn_investigation", {"step_id": "s1"}, "c1"),
            call("spawn_investigation", {"step_id": "s2"}, "c2"),
        ),
        release,
        say("stop"),
    )
    h = Harness(("s1", "s2"), runner, config=fast(max_parallel=1))
    wire(h, model)
    result = h.fan.execute(h.state())
    s1, s2 = results_of(model.seen[1])
    assert s1["ok"] is True
    assert s2["ok"] is False and s2["code"] == "parallelism_limit"
    assert "1 investigators are running; the limit is 1" in s2["message"]
    assert result.done_step_ids == ["s1"]


def test_not_ready_unknown_and_double_spawn_are_refused() -> None:
    model = model_for(
        say(
            "bad calls",
            call("spawn_investigation", {"step_id": "s2"}, "c1"),  # waits for s1
            call("spawn_investigation", {"step_id": "nope"}, "c2"),
            call("spawn_investigation", {"hypothesis_id": "h9"}, "c3"),
            call("spawn_investigation", {"step_id": "s1", "hypothesis_id": "h1"}, "c4"),
            call("spawn_investigation", {"step_id": "s1"}, "c5"),
            call("spawn_investigation", {"step_id": "s1"}, "c6"),  # over max_calls_per_turn
        ),
        say("done"),
    )
    h = Harness(("s1", "s2"), ok_runner, config=fast(), deps={"s2": ["s1"]})
    wire(h, model, max_calls_per_turn=5)
    h.fan.execute(h.state())
    r = results_of(model.seen[1])
    assert r[0]["code"] == "not_ready" and "waits for s1" in r[0]["message"]
    assert r[1]["code"] == "not_found" and "Ready steps: s1" in r[1]["hint"]
    assert r[2]["code"] == "not_found"
    assert r[3]["code"] == "invalid_arguments"  # exactly one of step_id / hypothesis_id
    assert r[4]["ok"] is True
    assert r[5]["code"] == "too_many_calls"


# -- fallback -------------------------------------------------------------------------------
def test_turn_cap_falls_back_to_the_deterministic_scheduler() -> None:
    model = model_for(
        say("start one", call("spawn_investigation", {"step_id": "s1"}, "c1")),
        say("look", call("collect_findings", {"all": True, "wait": "none"}, "c2")),
    )
    h = Harness(("s1", "s2", "s3"), ok_runner, config=fast())
    wire(h, model, max_turns=2)
    result = h.fan.execute(h.state())
    assert result.done_step_ids is not None and sorted(result.done_step_ids) == ["s1", "s2", "s3"]
    assert any(
        "orchestrator: turn_cap" in e and "deterministic scheduler" in e for e in result.errors
    )
    stopped = next(
        e.payload for e in h.sink.list_events(RUN) if e.payload.get("kind") == EVENT_ORCH_STOPPED
    )
    assert stopped["reason"] == "turn_cap" and stopped["fallback"] is True and stopped["turns"] == 2
    assert len(h.investigators()) == 3  # s1 by the agent, s2 and s3 by the waves, each once
    assert not fanout_threads()


def test_a_failing_model_falls_back_and_nothing_is_lost() -> None:
    model = model_for(RuntimeError("provider is down"))
    h = Harness(("s1", "s2"), ok_runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    assert any("orchestrator: failed" in e and "provider is down" in e for e in result.errors)


def test_stopping_without_spawning_is_not_a_decision() -> None:
    model = model_for(say("nothing to do here"))
    h = Harness(("s1", "s2"), ok_runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    assert any("no_progress" in e for e in result.errors)


def test_orchestrator_does_not_rerun_a_step_it_cancelled_when_falling_back() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1" and ctx.invocation < 900:  # the agent's spawn (slot 900+)
            raise AssertionError("unexpected")
        if sid(brief) == "s1":
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                ctx.check()
                time.sleep(0.005)
        return finding_for(ctx, sid(brief))

    model = model_for(
        say("start", call("spawn_investigation", {"step_id": "s1"}, "c1")),
        say(
            "drop it",
            call("cancel_investigation", {"handle": "inv-1", "reason": "not needed"}, "c2"),
        ),
        # then the model fails: the waves must run s2 only
        RuntimeError("boom"),
    )
    h = Harness(("s1", "s2"), runner, config=fast())
    wire(h, model)
    result = h.fan.execute(h.state())
    assert result.done_step_ids == ["s2"]
    assert h.step_status("s1") is StepStatus.PENDING


def test_a_slow_model_call_cannot_outlive_the_run_budget() -> None:
    """The loop's own calls are charged: with a tiny run budget it stops instead of looping."""
    model = model_for(
        say("a", call("collect_findings", {"all": True, "wait": "none"}, "c1")),
    )
    h = Harness(("s1",), ok_runner, config=fast(), budgets=BudgetConfig(max_tokens=1_000))
    wire(h, model)
    result = h.fan.execute(h.state())
    # not even one minimum grant fits: nothing can start, the loop ends before any model call
    assert result.done_step_ids == [] and not model.seen
    assert h.investigators() == []


# -- clarification --------------------------------------------------------------------------
def test_request_clarification_is_recorded_and_limited() -> None:
    q = "Does revenue mean gross or net of refunds? I will assume net."
    model = model_for(
        say("ambiguous", call("request_clarification", {"question": q}, "c1")),
        say(
            "again",
            call("request_clarification", {"question": q + " Second"}, "c2"),
            call("request_clarification", {"question": q + " Third"}, "c3"),
        ),
        say("go", call("spawn_investigation", {"step_id": "s1"}, "c4")),
        say("done"),
    )
    h = Harness(("s1",), ok_runner, config=fast(), budgets=BudgetConfig(max_clarifications=2))
    wire(h, model)
    result = h.fan.execute(h.state())
    first = results_of(model.seen[1])[0]["data"]
    assert first["status"] == "deferred"
    second, third = results_of(model.seen[2])[-2:]
    assert second["ok"] is True and third["code"] == "budget_exceeded"
    assert any("orchestrator question (unanswered)" in e for e in result.errors)
    asked = [
        e.payload
        for e in h.sink.list_events(RUN)
        if e.payload.get("kind") == "orchestrator_clarification"
    ]
    assert len(asked) == 2 and asked[0]["question"] == q and asked[0]["status"] == "deferred"


def test_clarification_port_supplies_an_answer() -> None:
    model = model_for(
        say(
            "ask", call("request_clarification", {"question": "Gross or net revenue?? (net)"}, "c1")
        ),
        say("stop"),
    )
    h = Harness(("s1",), ok_runner, config=fast())
    agent = wire(h, model)
    agent.clarification_port = lambda q: "net"
    h.fan.execute(h.state())
    got = results_of(model.seen[1])[0]["data"]
    assert got["status"] == "asked" and got["answer"] == "net"


# -- user cancel ----------------------------------------------------------------------------
def test_user_cancel_stops_everything_and_raises() -> None:
    flag = {"cancel": False}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        while True:
            ctx.check()
            time.sleep(0.005)

    def trigger(_m: list[BaseMessage]) -> AIMessage:
        flag["cancel"] = True
        return say("wait", call("collect_findings", {"all": True, "wait": "all"}, "c2"))

    model = model_for(say("go", call("spawn_investigation", {"step_id": "s1"}, "c1")), trigger)
    h = Harness(("s1", "s2"), runner, config=fast(), cancel_check=lambda _r: flag["cancel"])
    wire(h, model)
    with pytest.raises(RunCancelled):
        h.fan.execute(h.state())
    [row] = h.investigators()
    assert row.status is AgentStatus.CANCELLED
    orch = h.agents.get(h.fan.orchestrator_id)
    assert orch is not None and orch.status is AgentStatus.CANCELLED
    assert not fanout_threads()


# -- flag off -------------------------------------------------------------------------------
def test_without_the_loop_execute_is_the_deterministic_scheduler() -> None:
    def one() -> tuple[list[str], list[str], list[str], int]:
        h = Harness(("s1", "s2", "s3", "s4"), ok_runner, config=fast())
        assert h.fan.orchestrator_loop is None
        result = h.fan.execute(h.state())
        events = [
            (e.event_type.value, e.node, str(e.payload.get("kind")))
            for e in h.sink.list_events(RUN)
        ]
        flat = sorted(f"{a}|{b}|{c}" for a, b, c in events)
        return (
            flat,
            [f.id for f in result.findings],
            [f.id for f in h.ledger.list(RUN)],
            result.tokens_used,
        )

    a, b = one(), one()
    assert a == b
    flat, findings, ledger, tokens = a
    assert findings == ledger == ["f-s1", "f-s2", "f-s3", "f-s4"] and tokens == 400
    assert not any("orchestrator_" in line for line in flat)  # no decision / started / stopped
    assert {line.split("|")[2] for line in flat if "fan_out" in line} == {
        "fan_out_collected",
        "fan_out_started",
    }


def _granted(steps: tuple[str, ...], request: int, max_tokens: int) -> int:
    model = model_for(
        say(
            "go", call("spawn_investigation", {"step_id": "s1", "sub_budget_tokens": request}, "c")
        ),
        say("wait", call("collect_findings", {"all": True, "wait": "all"}, "c2")),
        say("done"),
        tokens=0,
    )
    h = Harness(steps, ok_runner, config=fast(), budgets=BudgetConfig(max_tokens=max_tokens))
    wire(h, model)
    h.fan.execute(h.state())
    return next(
        r.budget.max_tokens or 0 for r in h.investigators() if "s1" in r.brief["plan_step_ids"]
    )


def test_a_small_sub_budget_request_is_raised_to_the_floor_but_not_past_the_share() -> None:
    assert FanOutConfig().floor_agent_tokens == 40_000
    assert _granted(("s1",), 8_000, 400_000) == 40_000  # asked 8k, an investigation needs more
    assert _granted(("s1",), 60_000, 400_000) == 60_000  # a bigger request is untouched
    # 45k spendable / 3 ready steps = 15k: the floor never takes more than the equal share
    assert _granted(("s1", "s2", "s3"), 3_000, 60_000) == 15_000
