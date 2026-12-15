"""Cap on concurrent SSE streams (SEC-10): a global and a per-client limit, released exactly once.

A stream is open for as long as its run lasts (up to `sse_max_s`), so without a cap a few dozen
idle clients could hold every connection. `acquire` is non-blocking; the route turns `None` into a
429. `guard` wraps the response body so the slot is released when the stream ends, fails, is
cancelled by a disconnect, or is closed before it ever started.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator
from typing import Final


class StreamSlots:
    def __init__(self, max_total: int, max_per_client: int) -> None:
        self.max_total: Final = max_total
        self.max_per_client: Final = max_per_client
        self._lock = threading.Lock()
        self._per_client: dict[str, int] = {}
        self._total = 0

    @property
    def active(self) -> int:
        with self._lock:
            return self._total

    def active_for(self, client: str) -> int:
        with self._lock:
            return self._per_client.get(client, 0)

    def acquire(self, client: str) -> Slot | None:
        with self._lock:
            if self._total >= self.max_total or self._per_client.get(client, 0) >= (
                self.max_per_client
            ):
                return None
            self._total += 1
            self._per_client[client] = self._per_client.get(client, 0) + 1
        return Slot(self, client)

    def _release(self, client: str) -> None:
        with self._lock:
            self._total -= 1
            left = self._per_client.get(client, 0) - 1
            if left > 0:
                self._per_client[client] = left
            else:
                self._per_client.pop(client, None)


class Slot:
    """One held stream slot; `release` is idempotent."""

    def __init__(self, owner: StreamSlots, client: str) -> None:
        self._owner = owner
        self._client = client
        self._lock = threading.Lock()
        self._held = True

    def release(self) -> None:
        with self._lock:
            if not self._held:
                return
            self._held = False
        self._owner._release(self._client)


async def guard(body: AsyncIterator[str], slot: Slot) -> AsyncIterator[str]:
    """Yield from `body`, releasing `slot` however the iteration ends (also on cancellation)."""
    try:
        async for chunk in body:
            yield chunk
    finally:
        slot.release()
