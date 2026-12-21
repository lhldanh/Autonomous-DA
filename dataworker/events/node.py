"""Wrap LangGraph nodes so they emit events and honour cancellation at node boundaries."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink


class RunCancelled(Exception):
    """Raised at a node boundary once cancellation was requested for the run."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run {run_id} cancelled")
        self.run_id = run_id


RUN_ID_KEY = "run_id"


def run_id_from_config(config: RunnableConfig) -> str:
    """The run id is the LangGraph thread_id (see RunManager), unless the graph runs on a thread
    of its own (an investigator that checkpoints) and names the run in `configurable.run_id`."""
    configurable = config.get("configurable") or {}
    if configurable.get(RUN_ID_KEY) is not None:
        return str(configurable[RUN_ID_KEY])
    thread_id = configurable.get("thread_id")
    if thread_id is None:
        raise ValueError("graph must be invoked with configurable.thread_id = run_id")
    return str(thread_id)


def step_from_config(config: RunnableConfig) -> int:
    return int((config.get("metadata") or {}).get("langgraph_step", 0))


def instrument_node(
    name: str,
    fn: Callable[..., Any],
    sink: EventSink,
    *,
    cancel_check: Callable[[str], bool] | None = None,
    key_scope: Callable[[RunnableConfig], str] | None = None,
) -> Callable[[Any, RunnableConfig], Any]:
    """Return a node that emits node_start / node_end / error with duration.

    Idempotency keys are `<node>:<langgraph_step>:<type>`: a node re-executed after a crash
    reuses the stored node_start instead of duplicating it. Errors are always recorded (no key).
    A graph that is invoked several times in one run (a subgraph inside a node) passes `key_scope`
    to prefix the keys with something unique per invocation, since its steps restart at 1.
    """
    takes_config = len(inspect.signature(fn).parameters) >= 2

    def wrapped(state: Any, config: RunnableConfig) -> Any:
        run_id = run_id_from_config(config)
        scope = f"{key_scope(config)}:" if key_scope is not None else ""
        prefix = f"{scope}{name}:{step_from_config(config)}"
        if cancel_check is not None and cancel_check(run_id):
            raise RunCancelled(run_id)
        sink.emit(run_id, EventType.NODE_START, node=name, idempotency_key=f"{prefix}:node_start")
        t0 = time.perf_counter()
        try:
            result = fn(state, config) if takes_config else fn(state)
        except Exception as exc:
            sink.emit(
                run_id,
                EventType.ERROR,
                node=name,
                payload={"error_type": type(exc).__name__, "message": str(exc)},
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
            raise
        sink.emit(
            run_id,
            EventType.NODE_END,
            node=name,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            idempotency_key=f"{prefix}:node_end",
        )
        return result

    wrapped.__name__ = name
    return wrapped
