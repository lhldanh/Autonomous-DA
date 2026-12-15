from __future__ import annotations

from typing import Any

from dataworker.memory import (
    Candidate,
    EvidenceRef,
    MemoryKind,
    StaticEvidenceChecker,
    WriteContext,
)


def ctx(ws: str, run: str = "run_1", agent: str | None = "agent_1") -> WriteContext:
    return WriteContext(workspace_id=ws, run_id=run, agent_run_id=agent)


def cand(
    ws: str,
    *,
    run: str = "run_1",
    key: str = "revenue_definition",
    content: str = (
        "Revenue is the sum of order item prices for delivered orders, freight excluded."
    ),
    kind: MemoryKind = MemoryKind.METRIC_DEFINITION,
    evidence_ids: tuple[str, ...] = ("f1",),
    confidence: float = 0.9,
    **over: Any,
) -> Candidate:
    refs = tuple(EvidenceRef(kind="finding", id=i, run_id=run) for i in evidence_ids)
    fields: dict[str, Any] = {
        "workspace_id": ws,
        "kind": kind,
        "key": key,
        "content": content,
        "evidence": refs,
        "confidence": confidence,
    }
    fields.update(over)
    return Candidate(**fields)


def known(evidence: StaticEvidenceChecker, run: str = "run_1", *ids: str) -> None:
    for i in ids or ("f1",):
        evidence.add(run, "finding", i)
