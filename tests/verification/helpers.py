from __future__ import annotations

from typing import Any

import polars as pl

from dataworker.investigator.ledger import Finding
from dataworker.verification import EvidenceArtifact, Severity, VerificationReport


def art(
    data: dict[str, list[Any]] | pl.DataFrame,
    *,
    sql: str | None = None,
    truncated: bool = False,
    aid: str = "art-1",
    schema: dict[str, Any] | None = None,
) -> EvidenceArtifact:
    df = data if isinstance(data, pl.DataFrame) else pl.DataFrame(data, schema=schema)
    return EvidenceArtifact(artifact_id=aid, table=df, sql=sql, truncated=truncated, row_cap=1000)


def finding(claim: str, ids: list[str] | None = None, fid: str = "f-1") -> Finding:
    return Finding(
        id=fid,
        run_id="run-1",
        claim=claim,
        evidence_artifact_ids=ids or ["art-1"],
        confidence="medium",
        agent="investigator",
        phase="execute",
    )


def sev(report: VerificationReport, name: str) -> Severity:
    """Worst severity among the results of one check."""
    rs = [r.severity for r in report.results if r.name == name]
    assert rs, f"no result for check {name!r}: {[r.name for r in report.results]}"
    return max(rs, key=lambda s: s.rank)
