"""`cancel_agent` drops one agent run's queued LLM calls; siblings and the run carry on."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from dataworker.events import agent_scope
from dataworker.execution.cancel import CancelReason, CancelToken, cancel_scope
from dataworker.llm import (
    InMemoryUsageRecorder,
    LlmCallQueue,
    LlmQueueCancelled,
    ManagedChatModel,
    QueueConfig,
    RetryPolicy,
)
from tests.llm.conftest import ScriptedChatModel

JOIN_S = 5.0


class Waiters:
    """Fills the only slot, then lets tests park calls behind it."""

    def __init__(self) -> None:
        self.queue = LlmCallQueue(QueueConfig(max_concurrent=1, max_wait_s=30.0))
        self.release = threading.Event()
        self.threads: list[threading.Thread] = []
        self.results: dict[str, Any] = {}
        holder_in = threading.Event()

        def hold() -> None:
            holder_in.set()
            self.release.wait(JOIN_S)

        self._start("holder", lambda: self.queue.call(hold, run_id="r", agent_id="holder"))
        assert holder_in.wait(JOIN_S)

    def _start(self, name: str, fn: Any) -> None:
        def target() -> None:
            try:
                self.results[name] = fn()
            except BaseException as exc:
                self.results[name] = exc

        th = threading.Thread(target=target)
        th.start()
        self.threads.append(th)

    def park(self, name: str, agent_id: str | None, run_id: str = "r") -> None:
        self._start(name, lambda: self.queue.call(lambda: name, run_id=run_id, agent_id=agent_id))

    def wait_depth(self, depth: int) -> None:
        for _ in range(int(JOIN_S / 0.01)):
            if self.queue.stats()["depth"] >= depth:
                return
            threading.Event().wait(0.01)
        raise AssertionError("calls never queued")

    def finish(self) -> None:
        self.release.set()
        for th in self.threads:
            th.join(JOIN_S)
            assert not th.is_alive()


def test_cancel_agent_drops_only_that_agents_waiting_calls() -> None:
    w = Waiters()
    w.park("a1", "agent-a")
    w.park("a2", "agent-a")
    w.park("b1", "agent-b")
    w.park("run-level", None)  # a call with no agent tag
    w.wait_depth(4)
    w.queue.cancel_agent("agent-a", "r")
    # Cancelled calls leave at once, before the slot frees; the others are still waiting.
    for _ in range(int(JOIN_S / 0.01)):
        if w.queue.stats()["depth"] == 2:
            break
        threading.Event().wait(0.01)
    assert w.queue.stats()["depth"] == 2
    w.finish()
    for name in ("a1", "a2"):
        assert isinstance(w.results[name], LlmQueueCancelled)
        assert w.results[name].agent_id == "agent-a"
    assert w.results["b1"] == "b1" and w.results["run-level"] == "run-level"
    assert w.queue.stats()["cancelled"] == 2
    # a later call of the cancelled agent is refused up front, a new agent is fine
    with pytest.raises(LlmQueueCancelled):
        w.queue.call(lambda: 1, run_id="r", agent_id="agent-a")
    assert w.queue.call(lambda: 1, run_id="r", agent_id="agent-c") == 1


def test_clear_agent_and_clear_run_lift_the_refusal() -> None:
    q = LlmCallQueue()
    q.cancel_agent("a", "r")
    q.cancel_agent("b", "r")
    q.clear_agent("a")
    assert q.call(lambda: 1, run_id="r", agent_id="a") == 1
    q.clear_run("r")
    assert q.call(lambda: 1, run_id="r", agent_id="b") == 1


def test_cancel_run_still_drops_every_agent_of_the_run() -> None:
    w = Waiters()
    w.park("a1", "agent-a")
    w.park("b1", "agent-b")
    w.wait_depth(2)
    w.queue.cancel_run("r")
    w.finish()
    assert isinstance(w.results["a1"], LlmQueueCancelled)
    assert isinstance(w.results["b1"], LlmQueueCancelled)


def test_a_cancel_token_drops_the_agents_calls_made_through_the_managed_model() -> None:
    w = Waiters()
    token_a, token_b = CancelToken(), CancelToken()

    def invoke(agent: str, token: CancelToken) -> Any:
        model = ManagedChatModel(
            inner=ScriptedChatModel(script=["hello"], calls=[]),
            recorder=InMemoryUsageRecorder(),
            run_id="r",
            caller=f"investigator-{agent}",
            queue=w.queue,
            policy=RetryPolicy(max_attempts=1),
        )
        with agent_scope(agent), cancel_scope(token):
            return model.invoke([HumanMessage("hi")]).content

    w._start("a", lambda: invoke("agent-a", token_a))
    w._start("b", lambda: invoke("agent-b", token_b))
    w.wait_depth(2)
    token_a.cancel(CancelReason.TIMEOUT)  # agent a timed out: its queued call goes, b's stays
    for _ in range(int(JOIN_S / 0.01)):
        if "a" in w.results:
            break
        threading.Event().wait(0.01)
    assert isinstance(w.results["a"], LlmQueueCancelled)
    assert "b" not in w.results
    w.finish()
    assert w.results["b"] == "hello"
