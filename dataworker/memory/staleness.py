"""Staleness rules as pure functions. The `MemoryManager` applies them (`sweep_stale`).

A memory stops being served (becomes `stale`) when, in this order:

* `expired`: `expires_at` has passed;
* `dataset_changed`: the dataset snapshot it was learned from differs from the current one;
* `schema_changed`: `structured["table"]` names a table whose current schema fingerprint differs
  from `structured["schema_fingerprint"]` recorded with the memory;
* `contradicted`: a NEWER approved memory of the same kind says something different about the same
  subject (`structured["subject"]`) or the same key signature;
* `negative_feedback`: the verifier rejected claims resting on it `threshold` times.

Unknown on either side is never evidence of change.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

from dataworker.memory.gate import key_signature
from dataworker.memory.models import FEEDBACK_KEY, Memory, MemoryStatus, Reason

DEFAULT_NEGATIVE_THRESHOLD = 3


@dataclass(frozen=True)
class StalenessContext:
    """What is true NOW about a workspace's data, supplied by the caller (see `freshness.py`)."""

    dataset_hash: str | None = None
    schema_fingerprints: Mapping[str, str] = field(default_factory=dict)  # table -> fingerprint
    negative_threshold: int = DEFAULT_NEGATIVE_THRESHOLD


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


def schema_changed(memory: Memory, fingerprints: Mapping[str, str]) -> bool:
    table = memory.structured.get("table")
    recorded = memory.structured.get("schema_fingerprint")
    if not isinstance(table, str) or not isinstance(recorded, str):
        return False
    current = fingerprints.get(table.lower())
    return current is not None and current != recorded


def negative_feedback(memory: Memory) -> int:
    v = memory.structured.get(FEEDBACK_KEY, 0)
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _subject(m: Memory) -> str:
    v = m.structured.get("subject")
    return v.strip().casefold() if isinstance(v, str) else ""


def contradicts(newer: Memory, older: Memory) -> bool:
    """`newer` is an approved memory of the same kind created after `older` that says something
    else about the same subject or the same key signature."""
    if newer.id == older.id or newer.kind != older.kind:
        return False
    if newer.status is not MemoryStatus.APPROVED or newer.created_at <= older.created_at:
        return False
    if newer.content_sha256 == older.content_sha256:
        return False
    subject = _subject(older)
    return (bool(subject) and subject == _subject(newer)) or (
        newer.key != older.key and key_signature(newer.key) == key_signature(older.key)
    )


def staleness_reason(
    memory: Memory,
    *,
    now: datetime,
    current_dataset_hash: str | None = None,
    schema_fingerprints: Mapping[str, str] | None = None,
    approved_peers: Iterable[Memory] = (),
    negative_threshold: int | None = None,
) -> Reason | None:
    """Why an approved memory should stop being served, or None. Only approved rows qualify."""
    if memory.status is not MemoryStatus.APPROVED:
        return None
    if is_expired(memory, now):
        return Reason.EXPIRED
    if dataset_changed(memory, current_dataset_hash):
        return Reason.DATASET_CHANGED
    if schema_fingerprints and schema_changed(memory, schema_fingerprints):
        return Reason.SCHEMA_CHANGED
    if any(contradicts(p, memory) for p in approved_peers):
        return Reason.CONTRADICTED
    if negative_threshold is not None and negative_feedback(memory) >= negative_threshold:
        return Reason.NEGATIVE_FEEDBACK
    return None


def select_stale(
    memories: Iterable[Memory],
    *,
    now: datetime,
    current_dataset_hash: str | None = None,
    schema_fingerprints: Mapping[str, str] | None = None,
    negative_threshold: int | None = None,
) -> list[tuple[Memory, Reason]]:
    rows = list(memories)
    approved = [m for m in rows if m.status is MemoryStatus.APPROVED]
    out: list[tuple[Memory, Reason]] = []
    for m in rows:
        reason = staleness_reason(
            m,
            now=now,
            current_dataset_hash=current_dataset_hash,
            schema_fingerprints=schema_fingerprints,
            approved_peers=approved,
            negative_threshold=negative_threshold,
        )
        if reason is not None:
            out.append((m, reason))
    return out
