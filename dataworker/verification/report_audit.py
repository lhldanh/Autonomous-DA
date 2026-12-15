"""L3: report-level audit. Every quantitative sentence must map to evidence or be labeled.

Pure functions over a markdown draft and the run's findings (plus, optionally, their evidence
tables). The audit never edits the report; it returns which claims are backed, by which finding
and artifact, which are not, and a coverage score.

A claim is a sentence (or table row) containing at least one number that is not a date, id, list
marker or bare year. It is SUPPORTED when every one of its numbers is found in a finding's claim
text or in one of that finding's artifacts (restricted to the findings/artifacts it cites by id,
if it cites any). It is UNSUPPORTED when some number is found nowhere, unless the sentence is
labeled unverified, in which case it is reported separately and does not count as covered.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from dataworker.investigator.ledger import Finding
from dataworker.verification.models import EvidenceArtifact
from dataworker.verification.numbers import (
    ParsedNumber,
    extract_numbers,
    match_in_frame,
    numbers_match,
)

_FENCED = re.compile(r"```.*?```", re.DOTALL)
_LIST_MARK = re.compile(r"^\s*(?:(?:[-*+]|\d+[.)])\s+)+")
_FOOTNOTE = re.compile(r"\[\d+\]")
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'*_])")
_UNVERIFIED = re.compile(r"\b(unverified|not verified|unconfirmed)\b", re.IGNORECASE)


class ClaimStatus(enum.StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    LABELED_UNVERIFIED = "labeled_unverified"


class ReportClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    line: int  # 1-based line in the markdown
    numbers: list[str]  # raw number strings, as written


class ClaimMapping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    claim: ReportClaim
    status: ClaimStatus
    finding_ids: list[str] = []
    artifact_ids: list[str] = []
    unmatched_numbers: list[str] = []


class ReportAudit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mappings: list[ClaimMapping]

    def _with(self, status: ClaimStatus) -> list[ClaimMapping]:
        return [m for m in self.mappings if m.status is status]

    @property
    def unsupported(self) -> list[ClaimMapping]:
        return self._with(ClaimStatus.UNSUPPORTED)

    @property
    def labeled_unverified(self) -> list[ClaimMapping]:
        return self._with(ClaimStatus.LABELED_UNVERIFIED)

    @property
    def coverage(self) -> float:
        """Supported claims / all quantitative claims (1.0 for a report with none)."""
        if not self.mappings:
            return 1.0
        return len(self._with(ClaimStatus.SUPPORTED)) / len(self.mappings)

    @property
    def ok(self) -> bool:
        return not self.unsupported


@dataclass(frozen=True)
class FindingEvidence:
    finding: Finding
    artifacts: Sequence[EvidenceArtifact] = field(default_factory=tuple)


def _units(markdown: str) -> list[tuple[int, str]]:
    """(line number, text unit): sentences of prose, whole rows of tables."""
    text = _FENCED.sub(lambda m: "\n" * m.group(0).count("\n"), markdown)
    units: list[tuple[int, str]] = []
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or (_TABLE_SEP.match(line) and "|" in line):
            continue
        if line.startswith("|"):
            units.append((i, " ".join(c.strip() for c in line.strip("|").split("|"))))
            continue
        line = _FOOTNOTE.sub("", _LIST_MARK.sub("", line))
        units += [(i, s.strip()) for s in _SENTENCE_SPLIT.split(line) if s.strip()]
    return units


def split_claims(markdown: str) -> list[ReportClaim]:
    claims = []
    for line, unit in _units(markdown):
        nums = extract_numbers(unit)
        if nums:
            claims.append(ReportClaim(text=unit, line=line, numbers=[n.raw for n in nums]))
    return claims


def _backed_by(
    num: ParsedNumber, ev: FindingEvidence, *, rel_tol: float
) -> tuple[bool, str | None]:
    """(matched, artifact id when the match came from a table)."""
    if any(numbers_match(num, n, rel_tol=rel_tol) for n in extract_numbers(ev.finding.claim)):
        return True, None
    for art in ev.artifacts:
        if match_in_frame(num, art.table, rel_tol=rel_tol):
            return True, art.artifact_id
    return False, None


def map_claims(
    claims: Sequence[ReportClaim],
    evidence: Sequence[FindingEvidence],
    *,
    rejected_finding_ids: Collection[str] = (),
    rel_tol: float = 0.005,
) -> ReportAudit:
    rejected = set(rejected_finding_ids)
    mappings: list[ClaimMapping] = []
    for claim in claims:
        cited = [
            e
            for e in evidence
            if e.finding.id in claim.text
            or any(a.artifact_id in claim.text for a in e.artifacts)
            or any(i in claim.text for i in e.finding.evidence_artifact_ids)
        ]
        pool = [e for e in (cited or evidence) if e.finding.id not in rejected]
        nums = extract_numbers(claim.text)
        findings: list[str] = []
        artifacts: list[str] = []
        unmatched: list[str] = []
        for num in nums:
            hit = False
            for ev in pool:
                ok, art = _backed_by(num, ev, rel_tol=rel_tol)
                if ok:
                    hit = True
                    if ev.finding.id not in findings:
                        findings.append(ev.finding.id)
                    if art and art not in artifacts:
                        artifacts.append(art)
            if not hit:
                unmatched.append(num.raw)
        if _UNVERIFIED.search(claim.text):
            status = ClaimStatus.LABELED_UNVERIFIED
        elif unmatched:
            status = ClaimStatus.UNSUPPORTED
        else:
            status = ClaimStatus.SUPPORTED
        mappings.append(
            ClaimMapping(
                claim=claim,
                status=status,
                finding_ids=findings,
                artifact_ids=artifacts,
                unmatched_numbers=unmatched,
            )
        )
    return ReportAudit(mappings=mappings)


def audit_report(
    markdown: str,
    evidence: Sequence[FindingEvidence],
    *,
    rejected_finding_ids: Collection[str] = (),
) -> ReportAudit:
    return map_claims(split_claims(markdown), evidence, rejected_finding_ids=rejected_finding_ids)
