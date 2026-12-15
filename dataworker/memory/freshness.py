"""Where the "current" dataset snapshot comes from, and a scheduled-style sweep (ADA-302).

No scheduler lives here: `StalenessSweeper` is a plain callable that a cron, a startup hook or a
test calls. The clock is the manager's (injectable).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from dataworker.catalog.profile import ProfileStore
from dataworker.memory.manager import MemoryManager
from dataworker.memory.models import Memory
from dataworker.memory.staleness import StalenessContext

log = logging.getLogger(__name__)

OLIST_EXPECTED_COUNTS = Path(__file__).resolve().parents[2] / "infra" / "olist_expected_counts.json"


def olist_dataset_hash(path: Path = OLIST_EXPECTED_COUNTS) -> str:
    """The Olist dataset version: sha256 of the expected-counts file. Its row counts change if,
    and only if, the dataset the project is pinned to changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog_context(store: ProfileStore, *, dataset_hash: str | None = None) -> StalenessContext:
    """Snapshot from the catalog profile store: per-table schema fingerprints, and (unless given)
    a dataset hash over every table's profile content hash."""
    profiles = store.load_all()
    fingerprints = {p.table.lower(): p.schema_fingerprint for p in profiles}
    if dataset_hash is None and profiles:
        body = "\n".join(f"{p.table.lower()}:{p.content_hash}" for p in profiles)
        dataset_hash = hashlib.sha256(body.encode()).hexdigest()
    return StalenessContext(dataset_hash=dataset_hash, schema_fingerprints=fingerprints)


class StalenessSweeper:
    """`sweeper()` sweeps every workspace and returns the memories it marked stale, by workspace.
    A failing workspace is logged and skipped; the others are still swept."""

    def __init__(
        self,
        manager: MemoryManager,
        workspaces: Iterable[str] | Callable[[], Iterable[str]],
        context_for: Callable[[str], StalenessContext | None] | None = None,
    ) -> None:
        self._manager = manager
        self._workspaces = workspaces
        self._context_for = context_for

    def __call__(self) -> dict[str, list[Memory]]:
        names = self._workspaces() if callable(self._workspaces) else self._workspaces
        out: dict[str, list[Memory]] = {}
        for ws in names:
            try:
                ctx = self._context_for(ws) if self._context_for else None
                out[ws] = self._manager.sweep_stale(ws, ctx)
            except Exception:
                log.exception("staleness sweep failed for workspace %s", ws)
                out[ws] = []
        return out
