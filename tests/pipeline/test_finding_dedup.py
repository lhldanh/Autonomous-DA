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
    superseded_findings,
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
    fake = SimpleNamespace(
        p=SimpleNamespace(run_id="r", ledger=ledger, sink=sink), _rejected_ids=set()
    )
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
        "reason": "same_claim",
    }
    assert len({e["dropped"] for e in events}) == 1


def test_a_finding_missing_from_the_ledger_does_not_break_the_report() -> None:
    fake = SimpleNamespace(
        p=SimpleNamespace(run_id="r", ledger=InMemoryFindingsLedger(), sink=InMemoryEventSink()),
        _rejected_ids=set(),
    )
    state = GraphState(objective="o", findings=[FindingRef(id="f-gone", claim=CLAIM)])
    assert PipelineNodes._deduplicate(fake, state) == set()  # type: ignore[arg-type]


def stepped(fid: str, claim: str, step: str | None, minutes: int, art: str = "art-1") -> Finding:
    return fnd(fid, claim, [art], minutes).model_copy(update={"step_id": step})


def test_per_step_only_the_latest_non_rejected_finding_stands() -> None:
    # b1_3: the same step answered in other words in every retry round
    f1 = stepped("f1", "AL has the highest late share, 23.9%", "r2.s1", 0, "art-a")
    f2 = stepped("f2", "State AL is worst: 95 of 397 late", "r2.s1", 5, "art-b")
    f3 = stepped("f3", "Worst delivery: AL (23.93% late)", "r2.s1", 9, "art-c")
    other = stepped("g1", "Gap is significant", "r2.s2", 3, "art-d")
    assert superseded_findings([f1, f2, f3, other]) == {
        "f1": ("f3", "step_superseded"),
        "f2": ("f3", "step_superseded"),
    }
    # the newest one was rejected: the newest non-rejected one stands, rejected ones are dropped
    assert superseded_findings([f1, f2, f3, other], {"f3"}) == {
        "f1": ("f2", "step_superseded"),
        "f3": ("f2", "step_rejected"),
    }
    # every finding of the step rejected: the newest stays so the step is not lost
    got = superseded_findings([f1, f2], {"f1", "f2"})
    assert got == {"f1": ("f2", "step_rejected")}


def test_findings_without_a_step_or_inconclusive_are_not_merged_by_step() -> None:
    a, b = stepped("a", "One 1", None, 0, "x"), stepped("b", "Two 2", None, 1, "y")
    assert superseded_findings([a, b]) == {}
    n = fnd("n", ev=[]).model_copy(update={"step_id": "s"})
    assert superseded_findings([n, stepped("c", "Three 3", "s", 2)]) == {}


def test_pipeline_logs_the_step_reason_and_hides_rejected() -> None:
    ledger = InMemoryFindingsLedger()
    for f in (
        stepped("f-a", "AL is worst at 23.9%", "s1", 0, "a1"),
        stepped("f-b", "Worst is AL, 23.93% late", "s1", 4, "a2"),
    ):
        ledger.add(f)
    sink = InMemoryEventSink()
    fake = SimpleNamespace(
        p=SimpleNamespace(run_id="r", ledger=ledger, sink=sink), _rejected_ids={"f-b"}
    )
    state = GraphState(objective="o", findings=[FindingRef(id=i, claim=i) for i in ("f-a", "f-b")])
    assert PipelineNodes._deduplicate(fake, state) == {"f-b"}  # type: ignore[arg-type]
    (ev,) = [
        e.payload
        for e in sink.list_events("r")
        if e.payload.get("kind") == EVENT_FINDING_DEDUPLICATED
    ]
    assert ev["reason"] == "step_rejected" and ev["kept"] == "f-a"


def test_a_rejected_duplicate_does_not_hide_the_one_that_survived() -> None:
    kept, rejected_new = fnd("f-ok", minutes=0), fnd("f-bad", minutes=5)
    assert duplicate_findings([kept, rejected_new], {"f-bad"}) == {"f-bad": "f-ok"}
    assert superseded_findings([kept, rejected_new], {"f-bad"}) == {"f-bad": ("f-ok", "same_claim")}
    # all rejected: the newest still stands for the group
    assert duplicate_findings([kept, rejected_new], {"f-bad", "f-ok"}) == {"f-ok": "f-bad"}


def test_a_sign_is_part_of_the_claim() -> None:
    assert normalize_claim("Revenue changed by \u22125%") != normalize_claim(
        "Revenue changed by 5%"
    )
    assert normalize_claim("Revenue changed by \u22125%") == normalize_claim(
        "revenue changed by -5%"
    )
    assert (
        duplicate_findings(
            [fnd("f-a", "Revenue changed by -5%"), fnd("f-b", "Revenue changed by 5%", minutes=1)]
        )
        == {}
    )
