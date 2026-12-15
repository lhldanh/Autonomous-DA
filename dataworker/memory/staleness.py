"""Staleness rules as pure functions. The `MemoryManager` applies them (`sweep_stale`)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from dataworker.memory.models import Memory, MemoryStatus, Reason


def is_expired(memory: Memory, now: datetime) -> bool:
    return memory.expires_at is not None and memory.expires_at <= now


def dataset_changed(memory: Memory, current_dataset_hash: str | None) -> bool:
    """The data the memory was learned from is no longer the data in the workspace. Unknown on
    either side means no evidence of change (a memory without a hash never goes stale this way)."""
    return (
        memory.dataset_hash is not None
        and current_dataset_hash is not None
        and memory.dataset_hash != current_dataset_hash
    )


def staleness_reason(
    memory: Memory, *, now: datetime, current_dataset_hash: str | None = None
) -> Reason | None:
    """Why an approved memory should stop being served, or None. Only approved rows qualify."""
    if memory.status is not MemoryStatus.APPROVED:
        return None
    if is_expired(memory, now):
        return Reason.EXPIRED
    if dataset_changed(memory, current_dataset_hash):
        return Reason.DATASET_CHANGED
    return None


def select_stale(
    memories: Iterable[Memory], *, now: datetime, current_dataset_hash: str | None = None
) -> list[tuple[Memory, Reason]]:
    out: list[tuple[Memory, Reason]] = []
    for m in memories:
        reason = staleness_reason(m, now=now, current_dataset_hash=current_dataset_hash)
        if reason is not None:
            out.append((m, reason))
    return out
