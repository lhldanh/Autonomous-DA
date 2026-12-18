"""The confidence label is computed from verified facts; the model's value can only lower it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from dataworker.synthesis import FindingFacts, HypothesisFacts, SynthesisInput, Synthesizer
from dataworker.synthesis.confidence import confidence_ceiling, final_confidence
from tests.synthesis.test_synthesizer import Scripted, reply


def ff(i: int, **kw: Any) -> FindingFacts:
    base: dict[str, Any] = {
        "id": f"f-{i}",
        "claim": f"Claim {i} holds for 10 orders.",
        "figures": "art: n=10",
        "numbers": (10.0,),
        "verifier": "confirmed",
    }
    return FindingFacts(**{**base, **kw})


def inp(findings: tuple[FindingFacts, ...] | None = None, **kw: Any) -> SynthesisInput:
    fs = findings if findings is not None else (ff(1), ff(2), ff(3))
    return SynthesisInput(objective="q", findings=fs, **kw)


def ceiling(i: SynthesisInput):
    return confidence_ceiling(i)


def test_clean_run_allows_high() -> None:
    c = ceiling(inp(hypotheses=(HypothesisFacts("h", "supported"),)))
    assert c.level == "high" and c.rules == ()


@pytest.mark.parametrize(
    ("name", "i", "level"),
    [
        ("partial_run", inp(partial=True), "low"),
        ("no_supported_finding", inp((ff(1, status="inconclusive"),)), "low"),
        ("single_supported_finding", inp((ff(1),)), "medium"),
        (
            "weak_findings_majority",
            inp((ff(1), ff(2, status="refuted"), ff(3, status="inconclusive"))),
            "medium",
        ),
        (
            "caveated_majority",
            inp(
                (
                    ff(1, caveat="Based on a sample of 1000 rows."),
                    ff(2, caveat="rows cut by the row cap"),
                    ff(3),
                )
            ),
            "medium",
        ),
        ("truncated_evidence", inp((ff(1), ff(2), ff(3, truncated=True))), "medium"),
        (
            "no_finding_confirmed",
            inp(tuple(ff(i, verifier="inconclusive") for i in range(3))),
            "medium",
        ),
        (
            "unconfirmed_majority",
            inp((ff(1), ff(2, verifier="inconclusive"), ff(3, verifier=None))),
            "medium",
        ),
        (
            "hypotheses_not_supported",
            inp(hypotheses=(HypothesisFacts("a", "refuted"), HypothesisFacts("b", "refuted"))),
            "medium",
        ),
    ],
)
def test_each_rule_sets_its_ceiling(name: str, i: SynthesisInput, level: str) -> None:
    c = ceiling(i)
    assert name in c.rules and c.level == level


def test_rules_that_do_not_apply_stay_silent() -> None:
    assert ceiling(inp(findings=(ff(1, caveat="Cancellation reasons are not recorded."),) * 3))
    c = ceiling(inp((ff(1, caveat="one-off note"), ff(2), ff(3))))
    assert c.level == "high"
    # a verifier that never ran is not held against the findings
    c2 = ceiling(inp(tuple(ff(i, verifier=None) for i in range(3))))
    assert c2.level == "high"


def test_inputs_are_recorded() -> None:
    c = ceiling(inp((ff(1), ff(2, truncated=True, verifier="inconclusive"))))
    assert c.inputs["findings"] == 2 and c.inputs["truncated"] == 1
    assert c.inputs["verifier_confirmed"] == 1 and c.inputs["verifier_inconclusive"] == 1


def test_model_can_only_lower() -> None:
    c = ceiling(inp((ff(1),)))  # medium
    assert final_confidence("high", c) == "medium"
    assert final_confidence("medium", c) == "medium"
    assert final_confidence("low", c) == "low"
    assert final_confidence(None, c) == "medium"


def run_with(model_confidence: str, i: SynthesisInput):
    answer = "Claim 1 holds for 10 orders."
    model = Scripted(
        replies=[reply(answer, key_points=[], limits=[], confidence=model_confidence)], calls=[]
    )
    return Synthesizer(model).synthesize(i)


def test_same_findings_same_label_whatever_the_model_claims() -> None:
    i = inp((ff(1), ff(2), ff(3, truncated=True)))  # ceiling: medium
    assert ceiling(i).level == "medium"
    assert run_with("high", i).confidence == run_with("medium", i).confidence == "medium"
    clean = inp()
    assert run_with("high", clean).confidence == ceiling(clean).level == "high"
    weak = inp((ff(1),))
    s = run_with("high", weak)
    assert s.confidence == "medium" and s.model_confidence == "high"
    assert s.confidence_ceiling == "medium" and "single_supported_finding" in s.ceiling_rules
    assert run_with("low", clean).confidence == "low"  # the model may lower it


def test_fallback_also_carries_the_ceiling() -> None:
    i = replace(inp(), partial=True)
    s = Synthesizer(Scripted(replies=[RuntimeError("x")], calls=[])).synthesize(i)
    assert s.fallback and s.confidence == "low" and s.confidence_ceiling == "low"
    assert s.model_confidence is None and "partial_run" in s.ceiling_rules
