"""`cancel_investigation` on a step that has not started: it is never run and its plan step becomes
`cancelled` (terminal). Offline, fake investigators."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from dataworker.agents import InvestigatorBrief
from dataworker.db.models import AgentStatus
from dataworker.execution.cancel import CancelReason
from dataworker.investigator import InvestigatorResult
from dataworker.orchestrator.fanout import AgentContext, FanOutConfig
from dataworker.pipeline.report import step_caveats
from dataworker.planning import (
    IllegalTransition,
    PlanStep,
    StepStatus,
    mark_step,
    next_ready_steps,
)
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, ok_runner, sid, tree_of
from tests.orchestrator.test_orchestrator_agent import call, fast, model_for, say, wire


def test_a_step_waiting_in_a_wave_is_never_started_and_becomes_cancelled() -> None:
    gate = threading.Event()
    started: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        started.append(sid(brief))
        if sid(brief) == "s1":
            assert gate.wait(5)
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2", "s3"), runner, config=FanOutConfig(max_parallel=1, poll_interval_s=0.01)
    )
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.update(result=h.fan.execute(h.state())))
    t.start()
    while "s1" not in started:  # s1 holds the only slot; s2 and s3 wait for it
        threading.Event().wait(0.005)
    hit = h.fan.cancel_investigation("s3", CancelReason.REPLAN, "not needed any more")
    assert hit == ["queued:s3"]
    assert h.fan.cancel_investigation("s3") == []  # one cancel is enough
    assert h.fan.cancel_investigation("nope") == []
    gate.set()
    t.join(10)

    result = out["result"]
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    assert started.count("s3") == 0  # never started
    assert h.step_status("s3") is StepStatus.CANCELLED
    tree = h.plans.get_current(RUN)
    assert tree is not None and "not needed" in (tree.step("s3").caveat or "")
    rows = {InvestigatorBrief.from_record(r.brief).plan_step_ids[0]: r for r in h.investigators()}
    assert rows["s3"].status is AgentStatus.CANCELLED and rows["s2"].status is AgentStatus.SUCCEEDED
    cancelled_events = [
        e.payload
        for e in h.sink.list_events(RUN, agent_run_id=rows["s3"].id)
        if e.payload.get("kind") == "investigator_cancelled"
    ]
    assert cancelled_events and cancelled_events[0]["started"] is False
    assert not h.fan._waiting and not h.fan._cancel_waiting  # nothing left registered


def test_a_cancelled_step_is_not_offered_again_by_later_waves_or_a_retry_pass() -> None:
    gate = threading.Event()
    started: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        started.append(sid(brief))
        if sid(brief) == "s1":
            assert gate.wait(5)
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2"),
        runner,
        config=FanOutConfig(max_parallel=1, max_investigators=2, poll_interval_s=0.01),
    )
    t = threading.Thread(target=lambda: h.fan.execute(h.state()))
    t.start()
    while "s1" not in started:
        threading.Event().wait(0.005)
    assert h.fan.cancel_investigation("s2") == ["queued:s2"]
    gate.set()
    t.join(10)
    assert h.step_status("s2") is StepStatus.CANCELLED
    again = h.fan.execute(h.state(done_step_ids=["s1"]))  # e.g. a RETRY_EXECUTE pass
    assert again.done_step_ids == [] and started == ["s1"]
    tree = h.plans.get_current(RUN)
    assert tree is not None and next_ready_steps(tree) == []


def test_orchestrator_cancel_of_a_not_yet_started_investigation_marks_the_step_cancelled() -> None:
    """The session path: the ticket exists but its thread has not picked it up yet. The loop then
    fails, and the deterministic fallback must not run the cancelled step."""
    ran: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        ran.append(sid(brief))
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2"), runner, config=fast())
    hold = threading.Event()
    real_work = h.fan._work

    def delayed(t: Any) -> Any:  # the pool thread is slow to start the ticket
        hold.wait(5)
        return real_work(t)

    h.fan._work = delayed  # type: ignore[method-assign]
    model = model_for(
        say("start s1", call("spawn_investigation", {"step_id": "s1"}, "c1")),
        say("drop it", call("cancel_investigation", {"handle": "inv-1", "reason": "moot"}, "c2")),
        RuntimeError("the model is gone"),  # -> deterministic fallback for what is left
    )
    wire(h, model)
    threading.Timer(0.3, hold.set).start()
    result = h.fan.execute(h.state())

    assert h.step_status("s1") is StepStatus.CANCELLED
    assert ran == ["s2"]  # the fallback ran the other step, not the cancelled one
    assert result.done_step_ids == ["s2"]
    assert h.step_status("s2") is StepStatus.DONE


def test_a_user_cancel_of_waiting_steps_keeps_them_pending_for_a_resume() -> None:
    gate = threading.Event()
    started: list[str] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        started.append(sid(brief))
        gate.wait(5)
        ctx.check()
        return finding_for(ctx, sid(brief))

    flag = {"stop": False}
    h = Harness(
        ("s1", "s2"),
        runner,
        config=FanOutConfig(max_parallel=1, poll_interval_s=0.01),
        cancel_check=lambda _rid: flag["stop"],
    )
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            h.fan.execute(h.state())
        except Exception as exc:
            out["exc"] = exc

    t = threading.Thread(target=run)
    t.start()
    while "s1" not in started:
        threading.Event().wait(0.005)
    flag["stop"] = True
    gate.set()
    t.join(10)
    assert type(out["exc"]).__name__ == "RunCancelled"
    assert h.step_status("s2") is StepStatus.PENDING  # a run cancel is not a drop


def test_cancelled_is_terminal_and_blocks_its_dependants() -> None:
    tree = tree_of("s1", "s2", deps={"s2": ["s1"]})
    cancelled = mark_step(tree, "s1", StepStatus.CANCELLED)
    assert cancelled.step("s1").status is StepStatus.CANCELLED
    assert next_ready_steps(cancelled) == []  # s2 waits for a step that will never be done
    for status in (StepStatus.RUNNING, StepStatus.PENDING, StepStatus.DONE, StepStatus.FAILED):
        with pytest.raises(IllegalTransition):
            mark_step(cancelled, "s1", status)
    assert mark_step(cancelled, "s1", StepStatus.CANCELLED) is not None  # re-applying is a no-op
    running = mark_step(tree, "s1", StepStatus.RUNNING)
    with pytest.raises(IllegalTransition):
        mark_step(running, "s1", StepStatus.CANCELLED)  # a started step is stopped, not dropped


def test_the_report_names_cancelled_steps() -> None:
    step = PlanStep(id="s1", hypothesis_id="h1", description="check churn")
    tree = tree_of("s1")
    tree = tree.model_copy(
        update={"steps": [step.model_copy(update={"status": StepStatus.CANCELLED})]}
    )
    assert any("cancelled before it started" in n for n in step_caveats(tree, [], []))


def test_cancelled_steps_do_not_count_against_or_for_a_hypothesis() -> None:
    h = Harness(("s1", "s2"), ok_runner, config=fast())
    h.plans.update_step(RUN, "s2", StepStatus.CANCELLED)
    tree = h.plans.get_current(RUN)
    assert tree is not None
    # s1 still pending: the hypothesis stays open; cancelled s2 neither blocks nor refutes it
    assert h.fan._refute_hypotheses(tree) is tree
