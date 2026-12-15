from __future__ import annotations

import json
from typing import Any

from dataworker.planning import (
    Hypothesis,
    HypothesisStatus,
    PlanStep,
    PlanTree,
    StepStatus,
)


def step(
    sid: str,
    hyp: str = "h1",
    *,
    deps: list[str] | None = None,
    status: StepStatus = StepStatus.PENDING,
    **kw: Any,
) -> PlanStep:
    kw.setdefault("description", f"query for {sid}")
    return PlanStep(id=sid, hypothesis_id=hyp, depends_on=deps or [], status=status, **kw)


def hyp(hid: str = "h1", status: HypothesisStatus = HypothesisStatus.OPEN, **kw: Any) -> Hypothesis:
    return Hypothesis(id=hid, statement=f"statement of {hid}", status=status, **kw)


def small_tree(rev: int = 1, prefix: str = "") -> PlanTree:
    """h1: s1 -> s2 ; h2: s3 (independent)."""
    p = prefix
    return PlanTree(
        rev=rev,
        hypotheses=[hyp(f"{p}h1", confidence=0.6), hyp(f"{p}h2")],
        steps=[
            step(f"{p}s1", f"{p}h1", expected_evidence="share by state"),
            step(f"{p}s2", f"{p}h1", deps=[f"{p}s1"]),
            step(f"{p}s3", f"{p}h2"),
        ],
    )


def draft_json(
    n_steps: int = 2, *, bad_hypothesis: bool = False, tail: str = "", cyclic: bool = False
) -> str:
    steps = [
        {
            "id": f"s{i}",
            "hypothesis_id": "h9" if bad_hypothesis and i == 1 else "h1",
            "description": f"aggregate orders for part {i}",
            "tool_hint": "run_sql",
            "intent": "aggregate",
            "depends_on": [f"s{i - 1}"] if i > 1 else [],
            "expected_evidence": "a drop after March",
        }
        for i in range(1, n_steps + 1)
    ]
    if cyclic and n_steps >= 2:
        steps[0]["depends_on"] = ["s2"]
    body = {
        "hypotheses": [{"id": "h1", "statement": "Late deliveries drove churn", "confidence": 0.5}],
        "steps": steps,
    }
    return "```json\n" + json.dumps(body) + "\n```" + tail
