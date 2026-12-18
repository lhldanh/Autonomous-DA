"""Findings ledger: the durable record of what an investigator concluded.

The orchestrator state keeps only `FindingRef`s (id + one-line claim); the full finding with its
evidence ids and caveat lives here. A Postgres-backed implementation can replace the in-memory
one behind the same protocol.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Collection, Iterable
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dataworker.memory.suggestions import (
    MAX_MEMORY_IDS,
    MAX_SUGGESTIONS,
    MemoryId,
    MemorySuggestion,
)
from dataworker.orchestrator.state import MAX_CLAIM, FindingRef

Confidence = Literal["low", "medium", "high"]
MAX_CAVEAT = 300
MAX_EVIDENCE = 10
ArtifactId = Annotated[str, Field(min_length=1, max_length=64)]
FindingStatus = Literal["supported", "refuted", "inconclusive"]
MAX_FOLLOWUPS = 5
MAX_FOLLOWUP = 200
Followup = Annotated[str, Field(min_length=1, max_length=MAX_FOLLOWUP)]


class FindingUsage(BaseModel):
    """What producing a finding cost (the investigator run's share), set by the orchestrator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokens: int = Field(default=0, ge=0)
    steps: int = Field(default=0, ge=0)
    sql_calls: int = Field(default=0, ge=0)


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    run_id: str
    claim: str = Field(min_length=1, max_length=MAX_CLAIM)
    # Never empty, except for an `inconclusive` finding (the orchestrator records one when an
    # investigator crashed or timed out and so has nothing to cite).
    evidence_artifact_ids: list[ArtifactId] = Field(max_length=MAX_EVIDENCE)
    caveat: str | None = Field(default=None, max_length=MAX_CAVEAT)
    confidence: Confidence
    agent: str
    phase: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Optional, so findings stored before they existed still load (and default to the old meaning).
    status: FindingStatus = "supported"
    suggested_followups: list[Followup] = Field(default_factory=list, max_length=MAX_FOLLOWUPS)
    usage: FindingUsage | None = None
    step_id: str | None = Field(default=None, max_length=64)  # plan step it answers, if known
    # Memories (ids from the brief) the claim rests on: the verifier re-checks such a claim against
    # fresh evidence and can veto the memory. Suggestions are candidates only the Memory Manager
    # may turn into memory. Both optional, so older stored findings still load.
    memory_ids: list[MemoryId] = Field(default_factory=list, max_length=MAX_MEMORY_IDS)
    memory_suggestions: list[MemorySuggestion] = Field(
        default_factory=list, max_length=MAX_SUGGESTIONS
    )

    @model_validator(mode="after")
    def _evidence_required(self) -> Finding:
        if not self.evidence_artifact_ids and self.status != "inconclusive":
            raise ValueError("a finding needs at least one evidence artifact id")
        return self

    def ref(self) -> FindingRef:
        return FindingRef(id=self.id, claim=self.claim)


def finding_id(run_id: str, call_id: str) -> str:
    """Deterministic, so a tool call replayed after a crash writes the same finding once."""
    return "f-" + hashlib.sha256(f"{run_id}:{call_id}".encode()).hexdigest()[:16]


_NON_WORD = re.compile(r"[^\w.%+-]+")


def normalize_claim(claim: str) -> str:
    """The claim with case, punctuation and spacing folded away: two findings that say the same
    thing in the same words compare equal."""
    # a sign is part of the number: "-5%" and "\u22125%" must not fold into "5%"
    return _NON_WORD.sub(" ", claim.lower().replace("\u2212", "-")).strip()


def duplicate_findings(
    findings: Iterable[Finding], rejected: Collection[str] = ()
) -> dict[str, str]:
    """Findings that restate an earlier one: same normalized claim, same evidence artifacts.
    Maps the id of each superseded finding to the id of the newest one (kept; a rejected one
    only stands for the group when every member was rejected, so a duplicate never hides the
    finding that survived verification). Findings with no evidence (the orchestrator's
    `inconclusive` notes) are never merged."""
    groups: dict[tuple[str, tuple[str, ...]], list[Finding]] = {}
    for f in findings:
        if not f.evidence_artifact_ids:
            continue
        key = (normalize_claim(f.claim), tuple(sorted(set(f.evidence_artifact_ids))))
        groups.setdefault(key, []).append(f)
    out: dict[str, str] = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        pool = [p for p in enumerate(group) if p[1].id not in rejected] or list(enumerate(group))
        newest = max(pool, key=lambda p: (p[1].created_at, p[0]))[1]
        out.update({f.id: newest.id for f in group if f.id != newest.id})
    return out


REASON_SAME_CLAIM = "same_claim"
REASON_STEP_SUPERSEDED = "step_superseded"
REASON_STEP_REJECTED = "step_rejected"


def superseded_findings(
    findings: Iterable[Finding], rejected: Collection[str] = ()
) -> dict[str, tuple[str, str]]:
    """What the report leaves out: maps the id of each dropped finding to (id of the finding that
    stands for it, reason).

    1. the same claim over the same evidence (`duplicate_findings`): reason `same_claim`;
    2. per plan step only the newest finding that was not rejected stands (a retry round answers
       the same step again, in other words): older ones are `step_superseded`, rejected ones
       `step_rejected`. A step whose findings were all rejected keeps its newest one, so the
       report never loses a step silently.

    `inconclusive` findings and findings with no step are only ever merged by rule 1."""
    items = list(findings)
    out: dict[str, tuple[str, str]] = {
        old: (kept, REASON_SAME_CLAIM) for old, kept in duplicate_findings(items, rejected).items()
    }
    by_step: dict[str, list[Finding]] = {}
    for f in items:
        if f.step_id and f.evidence_artifact_ids and f.status != "inconclusive":
            by_step.setdefault(f.step_id, []).append(f)
    for group in by_step.values():
        live = [f for f in group if f.id not in out]
        if len(live) < 2:
            continue
        pool_ids = {f.id for f in live if f.id not in rejected} or {f.id for f in live}
        newest = max(
            ((f, i) for i, f in enumerate(live) if f.id in pool_ids),
            key=lambda p: (p[0].created_at, p[1]),
        )[0]
        for f in live:
            if f.id != newest.id:
                why = REASON_STEP_REJECTED if f.id in rejected else REASON_STEP_SUPERSEDED
                out[f.id] = (newest.id, why)
    return out


@runtime_checkable
class FindingsLedger(Protocol):
    def add(self, finding: Finding) -> bool:
        """Store the finding; False (and no change) if its id is already present."""
        ...

    def get(self, run_id: str, finding_id: str) -> Finding | None: ...

    def list(self, run_id: str) -> list[Finding]: ...


class InMemoryFindingsLedger:
    def __init__(self) -> None:
        self._by_run: dict[str, dict[str, Finding]] = {}
        self._lock = threading.Lock()

    def add(self, finding: Finding) -> bool:
        with self._lock:
            bucket = self._by_run.setdefault(finding.run_id, {})
            if finding.id in bucket:
                return False
            bucket[finding.id] = finding
            return True

    def get(self, run_id: str, finding_id: str) -> Finding | None:
        with self._lock:
            return self._by_run.get(run_id, {}).get(finding_id)

    def list(self, run_id: str) -> list[Finding]:
        with self._lock:
            return list(self._by_run.get(run_id, {}).values())
