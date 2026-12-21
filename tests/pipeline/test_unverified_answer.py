"""The last attempt failed verification: evidence whose numbers passed L1 and that only the critic
refused is kept in the Answer, labelled unverified, instead of "no finding was verified"."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from dataworker.investigator.ledger import Finding, InMemoryFindingsLedger
from dataworker.orchestrator import FindingRef, GraphState
from dataworker.pipeline.synthesis import collect_input
from dataworker.synthesis.confidence import confidence_ceiling

T0 = datetime(2026, 1, 1, tzinfo=UTC)
NO_STORE: Any = SimpleNamespace()  # figures are best effort: an unreadable artifact is skipped


def fnd(
    fid: str, step: str, minutes: int, claim: str = "Credit card orders average 165.82."
) -> Finding:
    return Finding(
        id=fid,
        run_id="r",
        claim=claim,
        evidence_artifact_ids=[f"art-{fid}"],
        confidence="high",
        agent="inv",
        phase="execute",
        step_id=step,
        created_at=T0 + timedelta(minutes=minutes),
    )


def build(findings: list[Finding], rejected: set[str], unverified: dict[str, str], **kw: Any):
    ledger = InMemoryFindingsLedger()
    for f in findings:
        ledger.add(f)
    state = GraphState(
        objective="o", findings=[FindingRef(id=f.id, claim=f.claim) for f in findings]
    )
    return collect_input(
        state,
        ledger=ledger,
        store=NO_STORE,
        tree=None,
        run_id="r",
        rejected=rejected,
        partial=kw.pop("partial", True),
        stop_reason=None,
        unverified=unverified,
        **kw,
    )


def test_a_critic_only_rejection_is_kept_as_unverified_evidence() -> None:
    inp = build([fnd("f-1", "s1", 0)], {"f-1"}, {"f-1": "the SQL runs no Welch ANOVA"})
    assert len(inp.findings) == 1
    got = inp.findings[0]
    assert got.id == "f-1" and got.claim.startswith("Unverified:")
    assert got.confidence == "low" and got.status == "inconclusive"
    assert got.caveat is not None and "the SQL runs no Welch ANOVA" in got.caveat
    assert "f-1" not in inp.rejected_ids  # it may be cited, as unverified
    assert confidence_ceiling(inp).level == "low"


def test_only_the_newest_rejected_finding_of_a_step_is_kept() -> None:
    inp = build(
        [fnd("f-1", "s1", 0), fnd("f-2", "s1", 5)],
        {"f-1", "f-2"},
        {"f-1": "x", "f-2": "y"},
    )
    assert [f.id for f in inp.findings] == ["f-2"]


def test_an_l1_failure_is_never_kept() -> None:
    inp = build([fnd("f-1", "s1", 0)], {"f-1"}, {})
    assert inp.findings == ()


def test_a_verified_finding_means_no_unverified_one_is_added() -> None:
    inp = build(
        [fnd("f-1", "s1", 0), fnd("f-2", "s2", 1, "Other 9.")],
        {"f-1"},
        {"f-1": "x"},
    )
    assert [f.id for f in inp.findings] == ["f-2"]


def test_a_complete_run_never_keeps_rejected_evidence() -> None:
    inp = build([fnd("f-1", "s1", 0)], {"f-1"}, {"f-1": "x"}, partial=False)
    assert inp.findings == ()
