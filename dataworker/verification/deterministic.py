"""L1 aggregator: run every deterministic check over a finding and its evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dataworker.investigator.ledger import Finding
from dataworker.verification.checks import (
    CHECK_ERROR,
    Check,
    CheckContext,
)
from dataworker.verification.consistency import ALL_CHECKS
from dataworker.verification.models import (
    CheckConfig,
    CheckResult,
    EvidenceArtifact,
    Severity,
    VerificationReport,
)

CHECK_EVIDENCE = "evidence_available"


def verify_deterministic(
    finding: Finding,
    artifacts: Sequence[EvidenceArtifact] | Mapping[str, EvidenceArtifact],
    *,
    config: CheckConfig | None = None,
    checks: Sequence[tuple[str, Check]] = ALL_CHECKS,
) -> VerificationReport:
    """Check the finding against the artifacts named in `finding.evidence_artifact_ids`.

    Evidence ids that are not among `artifacts` are a FAIL (a claim without readable evidence
    is unsupported). A check that raises is reported as a WARN, never swallowed silently.
    """
    pool = list(artifacts.values()) if isinstance(artifacts, Mapping) else list(artifacts)
    by_id = {a.artifact_id: a for a in pool}
    wanted = finding.evidence_artifact_ids
    present = tuple(by_id[i] for i in wanted if i in by_id)
    results: list[CheckResult] = []
    missing = [i for i in wanted if i not in by_id]
    if missing:
        results.append(
            CheckResult(
                name=CHECK_EVIDENCE,
                severity=Severity.FAIL,
                message=f"evidence artifact(s) not available: {', '.join(missing)}",
                evidence_refs=missing,
            )
        )
    if not present:
        return VerificationReport(finding_id=finding.id, results=results)
    ctx = CheckContext(claim=finding.claim, artifacts=present, config=config or CheckConfig())
    for name, check in checks:
        try:
            results.extend(check(ctx))
        except Exception as exc:
            results.append(
                CheckResult(
                    name=CHECK_ERROR,
                    severity=Severity.WARN,
                    message=f"check {name} crashed: {type(exc).__name__}: {exc}"[:500],
                    evidence_refs=ctx.refs,
                )
            )
    return VerificationReport(finding_id=finding.id, results=results)
