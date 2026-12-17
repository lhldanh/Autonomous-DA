"""Workspace memory value objects and the pure helpers shared by every store.

A memory is a short, structured, workspace-scoped statement (a metric definition, a schema fact,
a data quirk, ...) with provenance. Rows are immutable history: a change is a NEW version that
supersedes the old row, nothing is overwritten. Only the `MemoryManager` writes (see `manager`).
"""

from __future__ import annotations

import enum
import hashlib
import re
import unicodedata
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_KEY_CHARS = 120
MAX_CONTENT_CHARS = 1_000
MAX_STRUCTURED_BYTES = 4_096
MAX_EVIDENCE = 20
# Reserved key of `Memory.structured`: how many times the memory was served and the verifier
# rejected the claim that rested on it. Owned by the manager; never taken from a proposal or edit.
FEEDBACK_KEY = "negative_feedback"
# Reserved key of `Memory.structured`: how many later runs proposed the same lesson again (merged
# instead of stored twice). Owned by the manager, like FEEDBACK_KEY.
OCCURRENCES_KEY = "occurrences"


class MemoryKind(enum.StrEnum):
    METRIC_DEFINITION = "metric_definition"
    SCHEMA_FACT = "schema_fact"
    DATA_QUIRK = "data_quirk"
    USER_PREFERENCE = "user_preference"
    QUERY_PATTERN = "query_pattern"
    CAVEAT = "caveat"


class MemoryStatus(enum.StrEnum):
    CANDIDATE = "candidate"  # proposed, waiting for approval; never served to agents
    APPROVED = "approved"  # the only status `retrieve` serves (and only while not expired)
    REJECTED = "rejected"  # a human said no; kept for audit
    STALE = "stale"  # was approved, no longer trusted (expired, source changed); not served
    SUPERSEDED = "superseded"  # replaced by a newer version (`superseded_by`)


# Rows that count as "the current memory for this key". At most one pending candidate and at most
# one approved/stale row exist per (workspace, kind, key) (partial unique indexes, migration 0004).
LIVE_STATUSES = frozenset({MemoryStatus.CANDIDATE, MemoryStatus.APPROVED, MemoryStatus.STALE})


TRANSITIONS: dict[MemoryStatus, frozenset[MemoryStatus]] = {
    MemoryStatus.CANDIDATE: frozenset(
        {MemoryStatus.APPROVED, MemoryStatus.REJECTED, MemoryStatus.SUPERSEDED}
    ),
    MemoryStatus.APPROVED: frozenset({MemoryStatus.STALE, MemoryStatus.SUPERSEDED}),
    MemoryStatus.STALE: frozenset(
        {MemoryStatus.APPROVED, MemoryStatus.SUPERSEDED, MemoryStatus.REJECTED}
    ),
    MemoryStatus.REJECTED: frozenset(),
    MemoryStatus.SUPERSEDED: frozenset(),
}


class MemoryError_(Exception):
    """Base class of memory errors."""


class MemoryNotFound(MemoryError_, LookupError):
    """Unknown id, or an id that belongs to another workspace (indistinguishable on purpose)."""


class MemoryConflict(MemoryError_):
    """A write would break the one-live-row-per-key or version uniqueness."""


class IllegalMemoryTransition(MemoryError_):
    pass


def check_transition(old: MemoryStatus, new: MemoryStatus) -> None:
    if new not in TRANSITIONS[old]:
        raise IllegalMemoryTransition(f"{old.value} -> {new.value} is not allowed")


class EvidenceRef(BaseModel):
    """Pointer to something that backs a memory. `run_id` must be the proposing run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1, max_length=24)  # finding | step | artifact | query | ...
    id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=64)

    def as_json(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id, "run_id": self.run_id}


class Candidate(BaseModel):
    """What an agent PROPOSES. It is a claim, not a memory: the write gate decides.

    Provenance (run, agent run) is not part of the candidate: it comes from the `WriteContext`
    the manager is called with, so an agent cannot claim to be another run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    workspace_id: str = Field(min_length=1, max_length=64)
    kind: MemoryKind
    key: str = Field(min_length=1)  # normalized by the gate; length checked there
    content: str = Field(min_length=1)
    structured: dict[str, Any] = Field(default_factory=dict)
    evidence: tuple[EvidenceRef, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)
    finding_id: str | None = Field(default=None, max_length=128)
    step_id: str | None = Field(default=None, max_length=64)
    expires_at: datetime | None = None
    dataset_hash: str | None = Field(default=None, max_length=128)  # source snapshot hash


class WriteContext(BaseModel):
    """Who is writing, from where. Set by the orchestrator, never by an agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workspace_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    agent_run_id: str | None = Field(default=None, max_length=64)


class Memory(BaseModel):
    """One stored row (one version of one memory)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    workspace_id: str
    kind: MemoryKind
    key: str
    version: int = 1
    status: MemoryStatus
    content: str
    structured: dict[str, Any] = Field(default_factory=dict)
    content_sha256: str
    source_run_id: str | None = None
    source_agent_run_id: str | None = None
    source_finding_id: str | None = None
    source_step_id: str | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    confidence: float = 0.0
    dataset_hash: str | None = None
    conflicts_with: str | None = None  # id of the approved row a candidate would replace
    superseded_by: str | None = None
    status_reason: str | None = None  # reason code of the last status change
    hit_count: int = 0
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime | None = None


class Outcome(enum.StrEnum):
    APPROVED = "approved"  # stored, auto-approved by configured policy
    CANDIDATE = "candidate"  # stored, waiting for a human
    REVIEW = "review"  # stored as a candidate that CONFLICTS with an approved memory
    REJECTED = "rejected"  # not stored


class Reason(enum.StrEnum):
    OK = "ok"
    AUTO_APPROVED = "auto_approved"
    WORKSPACE_MISMATCH = "workspace_mismatch"
    RUN_CAP = "run_cap"
    OVERSIZE = "oversize"
    EMPTY = "empty"
    BAD_KEY = "bad_key"
    BAD_STRUCTURED = "bad_structured"
    UNICODE_TRICK = "unicode_trick"
    INJECTION = "injection"
    SECRET = "secret"
    URL = "url"
    PII = "pii"
    NO_EVIDENCE = "no_evidence"
    EVIDENCE_FOREIGN_RUN = "evidence_foreign_run"
    EVIDENCE_MISSING = "evidence_missing"
    LOW_CONFIDENCE = "low_confidence"
    DUPLICATE = "duplicate"
    NEAR_DUPLICATE = "near_duplicate"
    CONFLICT = "conflict"
    PENDING_CONFLICT = "pending_conflict"
    # human review / lifecycle
    HUMAN_APPROVED = "human_approved"
    HUMAN_REJECTED = "human_rejected"
    HUMAN_EDITED = "human_edited"
    SUPERSEDED = "superseded"
    MARKED_STALE = "marked_stale"
    EXPIRED = "expired"
    DATASET_CHANGED = "dataset_changed"
    DELETED = "deleted"
    # access control and staleness (ADA-297, ADA-302)
    ACCESS_DENIED = "access_denied"
    SCHEMA_CHANGED = "schema_changed"
    CONTRADICTED = "contradicted"
    NEGATIVE_FEEDBACK = "negative_feedback"
    REVALIDATED = "revalidated"


class Decision(BaseModel):
    """The write gate's verdict, returned to the proposer and emitted as an event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: Outcome
    reason: Reason
    detail: str = ""  # short, never contains the rejected content
    memory_id: str | None = None
    version: int | None = None
    conflicts_with: str | None = None


# -- normalisation ---------------------------------------------------------------------------

_KEY_SEP = re.compile(r"[^a-z0-9]+")
_WS = re.compile(r"\s+")


def fold_text(text: str) -> str:
    """NFKC + casefold + collapsed whitespace: the form used for hashing and matching."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def normalize_key(key: str) -> str:
    """`Revenue  Definition!` and `revenue_definition` are the same key."""
    folded = unicodedata.normalize("NFKC", key).casefold()
    return _KEY_SEP.sub("_", folded).strip("_")


def content_sha256(kind: MemoryKind, content: str) -> str:
    """Hash of the folded content within its kind, so re-wordings of case/spacing collide."""
    return hashlib.sha256(f"{kind.value}\n{fold_text(content)}".encode()).hexdigest()
