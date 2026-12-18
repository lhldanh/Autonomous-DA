"""Two findings with the same claim over the same evidence (a replan round that answered again)
are one finding in the report; the newest is kept and the drop is logged."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from dataworker.events import InMemoryEventSink
from dataworker.investigator.ledger import (
    Finding,
    InMemoryFindingsLedger,
    duplicate_findings,
    normalize_claim,
)
from dataworker.orchestrator import BudgetReason, FindingRef, GraphState
from dataworker.orchestrator.report import build_final_report, build_partial_report
from dataworker.pipeline.events import EVENT_FINDING_DEDUPLICATED
from dataworker.pipeline.nodes import PipelineNodes

T0 = datetime(2026, 1, 1, tzinfo=UTC)
CLAIM = "Late orders average 2.567 vs 4.294 on time: a 1.728 point gap."


def fnd(fid: str, claim: str = CLAIM, ev: list[str] | None = None, minutes: int = 0) -> Finding:
    return Finding(
        id=fid,
        run_id="r",
        claim=claim,
        evidence_artifact_ids=["art-1"] if ev is None else ev,
        confidence="medium",
        agent="inv",
        phase="execute",
        status="supported" if ev != [] else "inconclusive",
        created_at=T0 + timedelta(minutes=minutes),
    )


def test_normalized_claims_ignore_case_spacing_and_punctuation() -> None:
    assert normalize_claim("Late  orders: 2.567!") == normalize_claim("late orders 2.567")
    assert normalize_claim("2.567") != normalize_claim("2.568")


def test_the_newest_of_identical_findings_is_kept() -> None:
    old, new = fnd("f-old", minutes=0), fnd("f-new", CLAIM.upper(), minutes=5)
    other = fnd("f-other", "A different claim about 5 orders", minutes=9)
    assert duplicate_findings([old, new, other]) == {"f-old": "f-new"}
    assert duplicate_findings([new, old, other]) == {"f-old": "f-new"}  # order does not matter


def test_same_claim_but_other_evidence_or_no_evidence_is_not_a_duplicate() -> None:
    a, b = fnd("f-a"), fnd("f-b", ev=["art-2"], minutes=1)
    assert duplicate_findings([a, b]) == {}
    n1, n2 = fnd("f-1", ev=[]), fnd("f-2", ev=[], minutes=1)
    assert duplicate_findings([n1, n2]) == {}
    assert duplicate_findings(
        [fnd("f-x", ev=["a", "b"]), fnd("f-y", ev=["b", "a"], minutes=1)]
    ) == {"f-x": "f-y"}


def test_reports_leave_hidden_findings_out() -> None:
    state = GraphState(
        objective="o",
        findings=[FindingRef(id="f-old", claim=CLAIM), FindingRef(id="f-new", claim=CLAIM)],
    )
    text = build_partial_report(state, BudgetReason.STEPS, {"f-old"})
    assert text.count(CLAIM) == 1 and "[f-new]" in text and "[f-old]" not in text
    assert build_final_report(state, {"f-old"}).count(CLAIM) == 1
    assert build_partial_report(state, BudgetReason.STEPS).count(CLAIM) == 2  # default: unchanged


def test_pipeline_deduplicates_logs_and_is_idempotent() -> None:
    ledger = InMemoryFindingsLedger()
    for f in (
        fnd("f-6473", minutes=0),
        fnd("f-2e81", minutes=7),
        fnd("f-solo", "Other 9", minutes=8),
    ):
        ledger.add(f)
    sink = InMemoryEventSink()
    fake = SimpleNamespace(p=SimpleNamespace(run_id="r", ledger=ledger, sink=sink))
    state = GraphState(
        objective="o", findings=[FindingRef(id=i, claim=CLAIM) for i in ("f-6473", "f-2e81")]
    )
    assert PipelineNodes._deduplicate(fake, state) == {"f-6473"}  # type: ignore[arg-type]
    PipelineNodes._deduplicate(fake, state)  # type: ignore[arg-type]
    events = [
        e.payload
        for e in sink.list_events("r")
        if e.payload.get("kind") == EVENT_FINDING_DEDUPLICATED
    ]
    assert events[0] == {
        "kind": EVENT_FINDING_DEDUPLICATED,
        "dropped": "f-6473",
        "kept": "f-2e81",
    }
    assert len({e["dropped"] for e in events}) == 1


def test_a_finding_missing_from_the_ledger_does_not_break_the_report() -> None:
    fake = SimpleNamespace(
        p=SimpleNamespace(run_id="r", ledger=InMemoryFindingsLedger(), sink=InMemoryEventSink())
    )
    state = GraphState(objective="o", findings=[FindingRef(id="f-gone", claim=CLAIM)])
    assert PipelineNodes._deduplicate(fake, state) == set()  # type: ignore[arg-type]
