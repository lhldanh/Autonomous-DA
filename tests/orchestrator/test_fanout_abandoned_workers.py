"""An investigator that ignores stop is abandoned, and the pool it held a worker of must not
stop the rest of the wave (or session) from running."""

from __future__ import annotations

import threading
from typing import Any

from dataworker.agents import InvestigatorBrief
from dataworker.db.models import AgentRole, AgentStatus
from dataworker.execution.cancel import CancelReason
from dataworker.investigator import InvestigatorResult
from dataworker.orchestrator.fanout import AgentContext, FanOutConfig
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, sid

JOIN_S = 10.0


def test_wave_runs_the_next_step_after_a_worker_was_abandoned() -> None:
    release = threading.Event()
    second_ran = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            release.wait(JOIN_S + 5)  # deaf to ctx.stop: its worker thread is stuck
        else:
            second_ran.set()
        return finding_for(ctx, sid(brief))

    cfg = FanOutConfig(max_parallel=1, timeout_s=0.05, stop_grace_s=0.05, poll_interval_s=0.01)
    h = Harness(("s1", "s2"), runner, config=cfg)
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.update(result=h.fan.execute(h.state())), daemon=True)
    t.start()
    try:
        t.join(JOIN_S)
        assert not t.is_alive(), "the wave hangs behind the abandoned worker"
        assert second_ran.is_set()
        statuses = {r.brief["plan_step_ids"][0]: r.status for r in h.investigators()}
        assert statuses["s1"] is AgentStatus.FAILED
        assert statuses["s2"] is AgentStatus.SUCCEEDED
    finally:
        release.set()
        t.join(JOIN_S)


def test_session_runs_a_spawn_after_a_worker_was_abandoned() -> None:
    from typing import cast

    from dataworker.orchestrator.fanout import _Acc
    from dataworker.orchestrator.session import OrchestratorSession
    from dataworker.tools.orchestrator_tools import SpawnInvestigationArgs
    from dataworker.tools.spec import ToolCallContext

    release = threading.Event()
    second_ran = threading.Event()

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            release.wait(JOIN_S + 5)
        else:
            second_ran.set()
        return finding_for(ctx, sid(brief))

    cfg = FanOutConfig(max_parallel=1, timeout_s=0.05, stop_grace_s=0.05, poll_interval_s=0.01)
    h = Harness(("s1", "s2"), runner, config=cfg)
    state = h.state()
    h.agents.create(RUN, AgentRole.ORCHESTRATOR, id=h.fan.orchestrator_id, brief={"role": "root"})
    session = OrchestratorSession(
        h.fan, state, _Acc(), base=0, usage=state.budget, t_node=h.fan._clock()
    )
    ctx = cast(ToolCallContext, None)
    done = threading.Event()

    def drive() -> None:
        try:
            session.spawn(SpawnInvestigationArgs(step_id="s1"), ctx)
            while session.active():  # timeout, stop grace, abandonment
                session.reap()
                threading.Event().wait(0.01)
            session.spawn(SpawnInvestigationArgs(step_id="s2"), ctx)
            session.drain()
        finally:
            done.set()

    t = threading.Thread(target=drive, daemon=True)
    t.start()
    try:
        assert done.wait(JOIN_S), "the session hangs behind the abandoned worker"
        assert second_ran.is_set()
    finally:
        release.set()
        session.close()
        t.join(JOIN_S)


def test_a_cancel_that_wins_the_race_with_the_timeout_is_not_reported_as_a_timeout() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        while not ctx.should_stop():
            threading.Event().wait(0.005)
        ctx.check()
        return finding_for(ctx, sid(brief))

    cfg = FanOutConfig(timeout_s=0.05, stop_grace_s=5.0, poll_interval_s=0.01)
    h = Harness(("s1",), runner, config=cfg)
    make_ticket = h.fan._ticket

    def ticket(*args: Any, **kwargs: Any) -> Any:
        t = make_ticket(*args, **kwargs)
        cancel = t.ctx.token.cancel

        def racing_cancel(reason: CancelReason, detail: str = "") -> bool:
            if reason is CancelReason.TIMEOUT:  # cancel_investigation lands in the gap
                cancel(CancelReason.REPLAN, "plan changed")
            return cancel(reason, detail)

        t.ctx.token.cancel = racing_cancel  # type: ignore[method-assign]
        return t

    h.fan._ticket = ticket  # type: ignore[method-assign]
    h.fan.execute(h.state())
    row = h.investigators()[0]
    assert row.status is AgentStatus.CANCELLED, (row.status, row.error)
