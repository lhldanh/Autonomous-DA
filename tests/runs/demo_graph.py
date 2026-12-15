"""A tiny three-node graph (NOT the real orchestrator) to exercise events, resume and cancel."""

from __future__ import annotations

import operator
import os
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from dataworker.events import (
    EventCallbackHandler,
    EventSink,
    instrument_node,
    run_id_from_config,
)
from dataworker.events.node import step_from_config


class State(TypedDict):
    log: Annotated[list[str], operator.add]


@tool
def add(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y


class Crash:
    """Failure injection for node `b`, after its tool result was recorded."""

    def __init__(self, mode: str | None = None) -> None:
        self.mode = mode  # None | "raise" | "exit"

    def maybe(self) -> None:
        if self.mode == "raise":
            raise RuntimeError("boom")
        if self.mode == "exit":
            os._exit(137)  # a real kill: no except/finally blocks, no error event


def build_graph(
    sink: EventSink,
    checkpointer: BaseCheckpointSaver[Any],
    *,
    cancel_check: Callable[[str], bool] | None = None,
    crash: Crash | None = None,
    on_node: Callable[[str], None] | None = None,
) -> Any:
    crash = crash or Crash()

    def make(name: str, with_tool: bool = False, may_crash: bool = False) -> Any:
        def node(state: State, config: RunnableConfig) -> dict[str, list[str]]:
            if on_node:
                on_node(name)
            if with_tool:
                handler = EventCallbackHandler(
                    sink, run_id_from_config(config), name, step_from_config(config)
                )
                add.invoke({"x": 1, "y": 2}, config={"callbacks": [handler]})
            if may_crash:
                crash.maybe()
            return {"log": [name]}

        return instrument_node(name, node, sink, cancel_check=cancel_check)

    g = StateGraph(State)
    g.add_node("a", make("a"))
    g.add_node("b", make("b", with_tool=True, may_crash=True))
    g.add_node("c", make("c"))
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", "c")
    g.add_edge("c", END)
    return g.compile(checkpointer=checkpointer)


def normalise(events: list[Any], *, drop_errors: bool = False) -> list[tuple[Any, ...]]:
    """Events minus timestamps and durations, for stream comparison."""
    return [
        (e.seq, e.event_type.value, e.node, e.payload, e.idempotency_key)
        for e in events
        if not (drop_errors and e.event_type.value == "error")
    ]
