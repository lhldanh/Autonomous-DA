"""Typed results shared by all verification levels, and the evidence input type."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
import sqlglot
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from dataworker.execution.artifacts import ArtifactStore

MAX_MESSAGE = 500


class Severity(enum.StrEnum):
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK = {Severity.INFO: 0, Severity.WARN: 1, Severity.FAIL: 2}


def worst(*severities: Severity) -> Severity:
    return max(severities, key=lambda s: s.rank, default=Severity.INFO)


class CheckResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    severity: Severity
    message: str = Field(max_length=MAX_MESSAGE)
    evidence_refs: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """All L1 results for one finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    results: list[CheckResult]

    @property
    def severity(self) -> Severity:
        return worst(*(r.severity for r in self.results))

    @property
    def passed(self) -> bool:
        return self.severity is not Severity.FAIL

    @property
    def failures(self) -> list[CheckResult]:
        return [r for r in self.results if r.severity is Severity.FAIL]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.severity is Severity.WARN]


def _sql_dialect(name: str | None) -> str | None:
    """A dialect sqlglot can read, else None: derived artifacts record ``polars`` (not SQL)."""
    if not name:
        return None
    try:
        sqlglot.Dialect.get_or_raise(name)
    except ValueError:
        return None
    return name


@dataclass(frozen=True)
class EvidenceArtifact:
    """One evidence table plus what is known about how it was produced."""

    artifact_id: str
    table: pl.DataFrame
    sql: str | None = None
    truncated: bool = False
    row_cap: int | None = None
    dialect: str | None = None

    @classmethod
    def from_store(cls, store: ArtifactStore, artifact_id: str) -> EvidenceArtifact:
        prov = store.read_provenance(artifact_id)
        return cls(
            artifact_id=artifact_id,
            table=store.read_table(artifact_id),
            sql=prov.normalized_sql,
            truncated=prov.truncated,
            row_cap=prov.row_cap,
            dialect=_sql_dialect(prov.dialect),
        )


def load_artifacts(
    store: ArtifactStore, artifact_ids: list[str]
) -> tuple[list[EvidenceArtifact], list[str]]:
    """Load what exists; return (artifacts, ids that could not be read)."""
    found: list[EvidenceArtifact] = []
    missing: list[str] = []
    for aid in artifact_ids:
        try:
            found.append(EvidenceArtifact.from_store(store, aid))
        except (OSError, ValueError):
            missing.append(aid)
    return found, missing


@dataclass(frozen=True)
class CheckConfig:
    null_rate_warn: float = 0.5
    number_rel_tol: float = 0.005
    number_abs_tol: float = 0.0
    # Share columns may not sum past this (1% slack for rounding).
    share_sum_slack: float = 0.01
