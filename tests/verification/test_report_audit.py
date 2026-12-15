from __future__ import annotations

import pytest

from dataworker.verification import (
    ClaimStatus,
    FindingEvidence,
    audit_report,
    map_claims,
    split_claims,
)
from tests.verification.helpers import art, finding

REPORT = """# Delivery analysis

## Summary

Delivered orders totalled 96,478 in the period. Late deliveries were 8.1% of orders [f-1].
The average review score was 4.09. Customers love the service.

- Top state SP had 41,746 customers (f-2).
- 1. Something with no numbers

| State | Orders |
|---|---|
| SP | 41,746 |

```sql
SELECT 12345 FROM t;
```

In 2017 things happened. Revenue grew 99% (unverified).
"""


def test_split_claims_keeps_numeric_sentences_only() -> None:
    claims = split_claims(REPORT)
    texts = [c.text for c in claims]
    assert texts == [
        "Delivered orders totalled 96,478 in the period.",
        "Late deliveries were 8.1% of orders [f-1].",
        "The average review score was 4.09.",
        "Top state SP had 41,746 customers (f-2).",
        "SP 41,746",
        "Revenue grew 99% (unverified).",
    ]
    assert claims[0].numbers == ["96,478"] and claims[0].line == 5
    assert all("12345" not in t for t in texts)  # code blocks are ignored


def test_split_claims_edge_cases() -> None:
    assert split_claims("") == []
    assert split_claims("# 2017 Report\nNo numbers, only the year 2017.") == []
    two = split_claims("It rose 5%. It then fell 3.5% (see [1]).")
    assert [c.numbers for c in two] == [["5%"], ["3.5%"]]


def evidence():
    return [
        FindingEvidence(
            finding("Delivered orders totalled 96,478", ["art-1"], "f-1"),
            [art({"n": [96478], "late_rate": [0.081]}, aid="art-1")],
        ),
        FindingEvidence(
            finding("Average review score is 4.09", ["art-2"], "f-2"),
            [art({"avg_score": [4.0864]}, aid="art-2")],
        ),
    ]


def test_mapping_supported_unsupported_and_labeled() -> None:
    audit = audit_report(REPORT, evidence())
    by_text = {m.claim.text: m for m in audit.mappings}
    ok = by_text["Delivered orders totalled 96,478 in the period."]
    assert ok.status is ClaimStatus.SUPPORTED and ok.finding_ids == ["f-1"]
    late = by_text["Late deliveries were 8.1% of orders [f-1]."]
    assert late.status is ClaimStatus.SUPPORTED and late.artifact_ids == ["art-1"]  # 0.081 cell
    score = by_text["The average review score was 4.09."]
    assert score.status is ClaimStatus.SUPPORTED and score.finding_ids == ["f-2"]
    sp = by_text["Top state SP had 41,746 customers (f-2)."]
    assert sp.status is ClaimStatus.UNSUPPORTED and sp.unmatched_numbers == ["41,746"]
    labeled = by_text["Revenue grew 99% (unverified)."]
    assert labeled.status is ClaimStatus.LABELED_UNVERIFIED
    assert {m.claim.text for m in audit.unsupported} == {
        "Top state SP had 41,746 customers (f-2).",
        "SP 41,746",
    }
    assert len(audit.labeled_unverified) == 1 and not audit.ok


def test_coverage_score() -> None:
    audit = audit_report(REPORT, evidence())
    assert audit.coverage == pytest.approx(3 / 6)
    assert audit_report("No quantities here.", evidence()).coverage == 1.0
    assert audit_report("No quantities here.", evidence()).ok
    full = audit_report("Delivered orders totalled 96,478.", evidence())
    assert full.coverage == 1.0 and full.ok


def test_all_numbers_of_a_sentence_must_be_backed() -> None:
    audit = audit_report("Orders were 96,478 and revenue was 1,234.", evidence())
    (m,) = audit.mappings
    assert m.status is ClaimStatus.UNSUPPORTED and m.unmatched_numbers == ["1,234"]
    assert m.finding_ids == ["f-1"]


def test_citation_restricts_the_evidence_pool() -> None:
    # 4.09 exists in f-2 but the sentence cites f-1, so f-2 cannot back it.
    audit = audit_report("The score was 4.09 [f-1].", evidence())
    assert audit.mappings[0].status is ClaimStatus.UNSUPPORTED
    audit2 = audit_report("The score was 4.09 [f-2].", evidence())
    assert audit2.mappings[0].status is ClaimStatus.SUPPORTED


def test_rejected_findings_do_not_back_claims() -> None:
    audit = audit_report(
        "Delivered orders totalled 96,478.", evidence(), rejected_finding_ids={"f-1"}
    )
    assert audit.mappings[0].status is ClaimStatus.UNSUPPORTED


def test_finding_claim_text_alone_can_back_a_number_without_artifacts() -> None:
    ev = [FindingEvidence(finding("Late rate was 8.1%", ["art-1"], "f-9"))]
    audit = map_claims(split_claims("About 8.1% of orders were late."), ev)
    assert audit.mappings[0].status is ClaimStatus.SUPPORTED
    # a percent in the report does not match a bare number in the finding
    audit2 = map_claims(split_claims("About 8.1 orders were late."), ev)
    assert audit2.mappings[0].status is ClaimStatus.UNSUPPORTED


def test_audit_is_deterministic_and_pure() -> None:
    ev = evidence()
    assert audit_report(REPORT, ev) == audit_report(REPORT, ev)
