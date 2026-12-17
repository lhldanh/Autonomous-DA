"""Fan-out cancellation reaches in-flight work: a per-investigator cancel token cancels the
running query through the executor, with fake connectors only (no model, no network)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, cast

import pytest

from dataworker.agents import InvestigatorBrief
from dataworker.db.models import AgentStatus
from dataworker.events import RunCancelled
from dataworker.execution import LocalArtifactStore, SafeExecutor
from dataworker.execution.cancel import Cancelled, CancelReason
from dataworker.investigator import InvestigatorResult
from dataworker.orchestrator.fanout import (
    EVENT_INVESTIGATOR_CANCELLED,
    AgentContext,
    FanOutConfig,
)
from dataworker.planning import StepStatus
from tests.execution.test_cancel import CATALOG, SQL, SlowConnector
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, sid

JOIN_S = 5.0


class SlowQueryRunners:
    """Runners that run one query on a per-step slow connector through a real SafeExecutor."""

    def __init__(self, tmp_path: Path, slow: set[str]) -> None:
        self.slow = slow
        self.connectors = {s: SlowConnector() for s in slow}
        self.store = LocalArtifactStore(tmp_path / "artifacts")
        self.exited = {s: threading.Event() for s in slow}

    def __call__(self, brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        step = sid(brief)
        if step not in self.slow:
            return finding_for(ctx, step)
        conn = self.connectors[step]
        ex = SafeExecutor(cast(Any, conn), CATALOG, self.store)
        try:
            ex.execute(SQL, query_id=f"{ctx.run_id}-{step}")
        finally:
            self.exited[step].set()
        raise AssertionError("the slow query should have been cancelled")


def cancelled_events(h: Harness) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in h.sink.list_events(RUN)
        if e.payload.get("kind") == EVENT_INVESTIGATOR_CANCELLED
    ]


def test_user_cancel_cancels_the_running_query(tmp_path: Path) -> None:
    runner = SlowQueryRunners(tmp_path, {"s1"})
    conn = runner.connectors["s1"]
    h = Harness(
        ("s1",),
        runner,
        config=FanOutConfig(poll_interval_s=0.01, stop_grace_s=JOIN_S),
        cancel_check=lambda _rid: conn.started.is_set(),
    )
    with pytest.raises(RunCancelled):
        h.fan.execute(h.state())
    assert runner.exited["s1"].wait(JOIN_S)
    assert conn.cancel_calls == [f"{RUN}-s1"]  # cancelled at the connector
    (row,) = h.investigators()
    assert row.status is AgentStatus.CANCELLED
    (event,) = cancelled_events(h)
    assert event["reason"] == "user" and event["started"] is True and event["abandoned"] is False
    assert event["interrupted"] == [{"kind": "sql", "target": f"{RUN}-s1", "ok": True}]
    assert h.step_status("s1") is StepStatus.PENDING


def test_timeout_cancels_the_running_query_and_fails_the_step(tmp_path: Path) -> None:
    runner = SlowQueryRunners(tmp_path, {"s1"})
    conn = runner.connectors["s1"]
    h = Harness(
        ("s1",),
        runner,
        config=FanOutConfig(poll_interval_s=0.01, timeout_s=0.15, stop_grace_s=JOIN_S),
    )
    result = h.fan.execute(h.state())
    assert runner.exited["s1"].wait(JOIN_S)
    assert conn.cancel_calls == [f"{RUN}-s1"]
    (row,) = h.investigators()
    assert row.status is AgentStatus.FAILED and "timed out" in (row.error or "")
    (event,) = cancelled_events(h)
    assert event["reason"] == "timeout" and event["abandoned"] is False
    assert [i["kind"] for i in event["interrupted"]] == ["sql"]
    assert "s1" not in result.done_step_ids
    assert h.step_status("s1") is StepStatus.FAILED


def test_cancel_investigation_stops_one_investigator_and_siblings_continue(
    tmp_path: Path,
) -> None:
    runner = SlowQueryRunners(tmp_path, {"s1"})
    conn = runner.connectors["s1"]
    sibling_may_finish = threading.Event()
    inner = runner.__call__

    def gated(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s2":  # the sibling finishes only after s1 was cancelled
            assert sibling_may_finish.wait(JOIN_S)
        return inner(brief, ctx)

    h = Harness(("s1", "s2"), gated, config=FanOutConfig(poll_interval_s=0.01))
    out: list[Any] = []
    th = threading.Thread(target=lambda: out.append(h.fan.execute(h.state())))
    th.start()
    assert conn.started.wait(JOIN_S)
    cancelled = h.fan.cancel_investigation("s1", CancelReason.REPLAN, "plan changed")
    assert len(cancelled) == 1
    assert runner.exited["s1"].wait(JOIN_S)
    sibling_may_finish.set()
    th.join(JOIN_S)
    assert not th.is_alive()
    assert conn.cancel_calls == [f"{RUN}-s1"]
    by_step = {r.brief["plan_step_ids"][0]: r.status for r in h.investigators()}
    assert by_step == {"s1": AgentStatus.CANCELLED, "s2": AgentStatus.SUCCEEDED}
    (event,) = cancelled_events(h)
    assert event["reason"] == "replan" and event["step_id"] == "s1"
    assert out[0].done_step_ids == ["s2"]
    assert h.step_status("s1") is StepStatus.PENDING  # a replan or resume may run it again
    assert h.fan.cancel_investigation("s1") == []  # nothing is running it any more


def test_a_stuck_agent_is_still_abandoned_after_the_grace_and_reported(tmp_path: Path) -> None:
    release = threading.Event()

    def stuck(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        release.wait(JOIN_S)  # ignores its token entirely
        raise Cancelled(CancelReason.TIMEOUT)

    h = Harness(
        ("s1",),
        stuck,
        config=FanOutConfig(poll_interval_s=0.01, timeout_s=0.05, stop_grace_s=0.1),
    )
    try:
        h.fan.execute(h.state())
    finally:
        release.set()
    (event,) = cancelled_events(h)
    assert event["reason"] == "timeout" and event["abandoned"] is True
    assert event["interrupted"] == []
