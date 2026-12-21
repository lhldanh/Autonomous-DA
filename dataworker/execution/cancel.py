"""Per-investigator cancellation scope: one ``CancelToken`` per agent run.

The token is the single place that says "this investigator must stop". It is set on user cancel,
on the investigator's own timeout, when its budget runs out and when the orchestrator drops it
(replan). What it does when set:

* ``cancelled`` / ``checkpoint()``: cooperative checks. The investigator loop calls them before
  each LLM call and before each tool call (``dataworker.investigator.graph``).
* ``track(kind, target, interrupt)``: an in-flight operation (an SQL query, a sandbox run)
  registers how to interrupt it. ``cancel()`` calls those interrupters, so a running query is
  cancelled at the connector (``SafeExecutor`` registers ``connector.cancel_query``) and a
  running sandbox process is killed, instead of being left to finish on an abandoned thread.
* ``on_cancel(key, fn)``: other cleanup, e.g. dropping this agent's queued LLM calls
  (``LlmCallQueue.cancel_agent``).

The token travels in a ``ContextVar`` (``cancel_scope``), like ``events.agent_scope``, so the
layers between the fan-out and the executor need no extra parameter. First reason wins. Pure
stdlib: ``execution``, ``sandbox`` and ``llm`` can all import it.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class CancelReason(StrEnum):
    USER = "user"  # the run was cancelled
    TIMEOUT = "timeout"  # this investigator used its time share
    BUDGET = "budget"  # the pool of time or tokens it draws from ran out
    REPLAN = "replan"  # the orchestrator dropped it (the plan is changing)


class Cancelled(Exception):
    """Raised at a cooperative checkpoint (or when an interrupted operation returns) once the
    investigator's token is set."""

    def __init__(self, reason: CancelReason = CancelReason.USER, detail: str = "") -> None:
        super().__init__(
            f"investigator cancelled ({reason.value})" + (f": {detail}" if detail else "")
        )
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True, slots=True)
class Interrupted:
    """One in-flight operation the cancel reached."""

    kind: str  # "sql" | "python" | ...
    target: str  # query id, container name, ...
    ok: bool  # the interrupter ran without raising

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "target": self.target, "ok": self.ok}


class _Op:
    __slots__ = ("interrupt", "kind", "target")

    def __init__(self, kind: str, target: str, interrupt: Callable[[], object] | None) -> None:
        self.kind = kind
        self.target = target
        self.interrupt = interrupt


class CancelToken:
    """Thread-safe, set once. ``event`` may be supplied so existing code that holds a plain
    ``threading.Event`` (and sets it) is seen as a cancel with reason USER."""

    def __init__(self, event: threading.Event | None = None) -> None:
        self.event = event or threading.Event()
        self._lock = threading.Lock()
        self._reason: CancelReason | None = None
        self._detail = ""
        self._ops: list[_Op] = []
        self._callbacks: dict[str, Callable[[], object]] = {}
        self._interrupted: list[Interrupted] = []

    # -- state -----------------------------------------------------------------------------
    @property
    def cancelled(self) -> bool:
        return self.event.is_set()

    @property
    def reason(self) -> CancelReason | None:
        if not self.event.is_set():
            return None
        with self._lock:
            return self._reason or CancelReason.USER  # set directly on the event: a user stop

    @property
    def detail(self) -> str:
        with self._lock:
            return self._detail

    @property
    def interrupted(self) -> list[Interrupted]:
        with self._lock:
            return list(self._interrupted)

    def checkpoint(self) -> None:
        """Raise ``Cancelled`` if the token is set. Cheap: call it freely between steps."""
        if self.event.is_set():
            raise Cancelled(self.reason or CancelReason.USER)

    # -- cancel ----------------------------------------------------------------------------
    def cancel(self, reason: CancelReason, detail: str = "") -> bool:
        """Set the token (first reason wins), interrupt in-flight operations and run the
        cleanup callbacks. Returns True when this call was the one that set it. Interrupters run
        on the calling thread, outside the lock, and never raise out of here."""
        with self._lock:
            first = self._reason is None
            if first:
                self._reason = reason
                self._detail = detail
            self.event.set()
            ops = list(self._ops) if first else []
            callbacks = list(self._callbacks.values()) if first else []
        if not first:
            return False
        for op in ops:
            self._interrupt(op)
        for fn in callbacks:
            with contextlib.suppress(Exception):
                fn()
        return True

    def _interrupt(self, op: _Op) -> None:
        ok = True
        if op.interrupt is not None:
            try:
                op.interrupt()
            except Exception:
                ok = False
        with self._lock:
            self._interrupted.append(Interrupted(op.kind, op.target, ok))

    # -- in-flight operations --------------------------------------------------------------
    @contextmanager
    def track(
        self, kind: str, target: str, interrupt: Callable[[], object] | None = None
    ) -> Iterator[None]:
        """Mark an operation as running for the duration of the block. Raises ``Cancelled`` on
        entry if already cancelled; if a cancel arrives meanwhile, ``interrupt`` is called from
        the cancelling thread (the block itself then ends however the operation reports it)."""
        op = _Op(kind, target, interrupt)
        late = False
        with self._lock:
            if self.event.is_set():
                late = True
            else:
                self._ops.append(op)
        if late:
            raise Cancelled(self.reason or CancelReason.USER)
        try:
            yield
        finally:
            with self._lock, contextlib.suppress(ValueError):
                self._ops.remove(op)

    def on_cancel(self, key: str, fn: Callable[[], object]) -> None:
        """Run ``fn`` when the token is cancelled (at once if it already is). One callback per
        key: registering the same key again is a no-op."""
        with self._lock:
            if key in self._callbacks:
                return
            self._callbacks[key] = fn
            already = self._reason is not None
        if already:
            with contextlib.suppress(Exception):
                fn()


# -- ambient token ------------------------------------------------------------------------------
_CURRENT: ContextVar[CancelToken | None] = ContextVar("dataworker_cancel_token", default=None)


def current_token() -> CancelToken | None:
    return _CURRENT.get()


@contextmanager
def cancel_scope(token: CancelToken | None) -> Iterator[None]:
    """Make ``token`` the ambient token for the block (and for LangGraph nodes it runs)."""
    handle = _CURRENT.set(token)
    try:
        yield
    finally:
        _CURRENT.reset(handle)


def checkpoint() -> None:
    """``current_token().checkpoint()``, a no-op outside a scope."""
    token = _CURRENT.get()
    if token is not None:
        token.checkpoint()


__all__ = [
    "CancelReason",
    "CancelToken",
    "Cancelled",
    "Interrupted",
    "cancel_scope",
    "checkpoint",
    "current_token",
]
