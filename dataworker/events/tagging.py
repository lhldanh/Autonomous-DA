"""Event tagging: which agent run produced an event.

A sink stamps `agent_run_id` on every event it stores. The id comes from the explicit `emit`
argument, else from the ambient scope set here, so an investigator subgraph (nodes, callbacks and
the gateway all emit through the same sink) tags its events without any of them knowing about
agent runs. Outside a scope the tag is None: the event belongs to the run itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_CURRENT: ContextVar[str | None] = ContextVar("dataworker_agent_run_id", default=None)


def current_agent_run_id() -> str | None:
    return _CURRENT.get()


@contextmanager
def agent_scope(agent_run_id: str | None) -> Iterator[None]:
    """Tag every event emitted inside the block (and in LangGraph nodes it runs) with this id.
    Scopes nest; passing None clears the tag for the block."""
    token = _CURRENT.set(agent_run_id)
    try:
        yield
    finally:
        _CURRENT.reset(token)
