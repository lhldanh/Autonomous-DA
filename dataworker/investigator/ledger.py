"""Findings ledger: the durable record of what an investigator concluded.

The orchestrator state keeps only `FindingRef`s (id + one-line claim); the full finding with its
evidence ids and caveat lives here. A Postgres-backed implementation can replace the in-memory
one behind the same protocol.
"""

from __future__ import annotations

import hashlib
import threading
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from dataworker.orchestrator.state import MAX_CLAIM, FindingRef

Confidence = Literal["low", "medium", "high"]
MAX_CAVEAT = 300
MAX_EVIDENCE = 10
ArtifactId = Annotated[str, Field(min_length=1, max_length=64)]


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    run_id: str
    claim: str = Field(min_length=1, max_length=MAX_CLAIM)
    evidence_artifact_ids: list[ArtifactId] = Field(min_length=1, max_length=MAX_EVIDENCE)
    caveat: str | None = Field(default=None, max_length=MAX_CAVEAT)
    confidence: Confidence
    agent: str
    phase: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def ref(self) -> FindingRef:
        return FindingRef(id=self.id, claim=self.claim)


def finding_id(run_id: str, call_id: str) -> str:
    """Deterministic, so a tool call replayed after a crash writes the same finding once."""
    return "f-" + hashlib.sha256(f"{run_id}:{call_id}".encode()).hexdigest()[:16]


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
