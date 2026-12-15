"""`ReplayEngine`: plays a `Script` as a run-event stream on a (virtual) clock.

The engine owns no thread and sleeps never: it is a pure function of the operations applied to
it (`pause`, `resume`, `answer`) and the clock readings at which they happen, so a test drives it
with a fake clock and gets the same events every time. Callers poll `snapshot()` / `events_after()`.

Time model. `virtual_ms` is how far into the recording the viewer is. It advances `speed` times as
fast as the clock (`speed = inf` shows everything at once), stands still while the viewer has
paused, and stops at a recorded clarification until `answer()`. An event is visible once
`virtual_ms >= event.t_ms`; the recording's own gaps are replayed as they were (scaled), the
viewer's thinking time at a question is not.

Resume. Event `seq` values are the recording's, so a client that reconnects with
`Last-Event-ID: n` simply asks for `events_after(n)` and gets the same continuation. Which
continuation is fixed by the first `answer()`; later answers are rejected.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from dataworker.replay.store import Pause, Script, Step

Clock = Callable[[], float]
Status = Literal["running", "paused", "succeeded", "partial", "failed", "cancelled"]

SPEEDS: dict[str, float] = {"1x": 1.0, "4x": 4.0, "instant": math.inf}
_OUTCOME_STATUS: dict[str, Status] = {
    "complete": "succeeded",
    "partial": "partial",
    "failed": "failed",
    "cancelled": "cancelled",
    "incomplete": "partial",
}


class NotWaitingForAnswer(Exception):
    pass


@dataclass(frozen=True)
class Snapshot:
    status: Status
    last_seq: int  # highest visible seq (0 before the first event)
    question: str | None  # set while status == "paused"
    done: bool  # nothing more will appear without an action by the viewer (finished or paused)
    viewer_paused: bool
    branch: str | None


def match_option(answer: str, options: tuple[tuple[str, str], ...]) -> str | None:
    """Map a free-text answer to an option id: the id itself, a label, or the label's lead word."""
    a = answer.strip().lower().rstrip(".)")
    if not a:
        return None
    for oid, _label in options:
        if a == oid.lower():
            return oid
    for oid, label in options:
        lab = label.lower()
        if a == lab or lab.startswith(a + ":") or lab.startswith(a + " "):
            return oid
    return None


class ReplayEngine:
    def __init__(self, script: Script, *, speed: float = 1.0, clock: Clock = time.monotonic):
        if speed <= 0 or math.isnan(speed):
            raise ValueError("speed must be positive")
        self.script = script
        self.speed = speed
        self._clock = clock
        self._lock = threading.Lock()
        self._banked = 0.0  # virtual ms accumulated before `_since`
        self._since: float | None = clock()  # clock reading when it last started running
        self._viewer_paused = False
        self._answered = script.pause is None
        self._branch: str | None = None
        self._cancelled = False

    # --- time ------------------------------------------------------------------------------
    def _cap(self) -> float:
        pause = self.script.pause
        return math.inf if self._answered or pause is None else float(pause.t_ms)

    def _settle(self) -> float:
        """Bring `_banked` up to now (clamped at the question) and return virtual ms."""
        now = self._clock()
        if self._since is not None and not self._viewer_paused:
            if math.isinf(self.speed):
                self._banked = self._cap()
            else:
                gained = (now - self._since) * 1000.0 * self.speed
                self._banked = min(self._banked + max(gained, 0.0), self._cap())
        self._since = now
        return self._banked

    def virtual_ms(self) -> float:
        with self._lock:
            return self._settle()

    # --- viewer controls -------------------------------------------------------------------
    def pause(self) -> None:
        with self._lock:
            self._settle()
            self._viewer_paused = True

    def resume(self) -> None:
        with self._lock:
            self._settle()
            self._viewer_paused = False

    def cancel(self) -> None:
        with self._lock:
            self._settle()
            self._cancelled = True
            self._viewer_paused = True  # the clock stops: nothing more is shown

    def answer(self, text: str) -> str | None:
        """Answer the recorded question; returns the branch taken (None: the main continuation)."""
        with self._lock:
            v = self._settle()
            pause = self.script.pause
            if self._cancelled or pause is None or self._answered or v < pause.t_ms:
                raise NotWaitingForAnswer("the replay is not waiting for an answer")
            choice = match_option(text, pause.options)
            self._branch = choice if choice in self.script.branches else None
            self._answered = True
            return self._branch

    # --- reading ---------------------------------------------------------------------------
    def _steps(self) -> tuple[Step, ...]:
        if self._answered:
            return self.script.head + self.script.continuation(self._branch)
        return self.script.head

    def _visible(self, v: float) -> list[Step]:
        return [s for s in self._steps() if s.t_ms <= v]

    def events_after(self, cursor: int = 0, limit: int | None = None) -> list[Step]:
        with self._lock:
            v = self._settle()
            rows = [s for s in self._visible(v) if s.event.seq > cursor]
        return rows if limit is None else rows[:limit]

    def visible(self) -> list[Step]:
        return self.events_after(0)

    def snapshot(self) -> Snapshot:
        with self._lock:
            v = self._settle()
            steps = self._steps()
            shown = [s for s in steps if s.t_ms <= v]
            last_seq = shown[-1].event.seq if shown else 0
            pause: Pause | None = self.script.pause
            if self._cancelled:
                return Snapshot(
                    "cancelled", last_seq, None, True, self._viewer_paused, self._branch
                )
            all_shown = len(shown) == len(steps)
            if not self._answered and pause is not None and all_shown:
                return Snapshot(
                    "paused", last_seq, pause.question, True, self._viewer_paused, self._branch
                )
            if all_shown:
                status = _OUTCOME_STATUS.get(self.script.outcome, "partial")
                return Snapshot(status, last_seq, None, True, self._viewer_paused, self._branch)
            return Snapshot("running", last_seq, None, False, self._viewer_paused, self._branch)

    def final_steps(self) -> tuple[Step, ...]:
        """Everything the current branch will eventually show (for report/artifact lookups)."""
        with self._lock:
            return self._steps()
