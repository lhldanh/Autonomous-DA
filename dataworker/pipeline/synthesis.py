"""The answer synthesis step of a pipeline run (PIPELINE_SYNTHESIS).

`build_answer` gathers what the synthesizer may see from the run's own stores (the verified
findings of the ledger, the key figures of their evidence artifacts, the plan's hypotheses), runs
`Synthesizer.synthesize` and records the outcome as `synthesis_built` (and, when the answer came
from the template, `synthesis_fallback` with the reason). It never raises: whatever goes wrong the
caller still gets an `## Answer` section.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution import ArtifactStore
from dataworker.investigator.ledger import Finding, FindingsLedger, superseded_findings
from dataworker.orchestrator import GraphState
from dataworker.pipeline.events import (
    EVENT_SYNTHESIS_BUILT,
    EVENT_SYNTHESIS_FALLBACK,
    PIPELINE_NODE,
    emit,
)
from dataworker.pipeline.report import step_caveats
from dataworker.planning import PlanTree
from dataworker.synthesis import (
    FindingFacts,
    HypothesisFacts,
    Synthesis,
    SynthesisInput,
    Synthesizer,
    fallback_synthesis,
    render_answer,
)
from dataworker.synthesis.figures import artifact_figures
from dataworker.synthesis.models import MAX_FIGURES, MAX_NUMBERS

ARTIFACTS_PER_FINDING = 3
MAX_GAPS = 6


@dataclass(frozen=True)
class AnswerSection:
    lines: list[str]
    tokens: int = 0


def verified_findings(
    state: GraphState, ledger: FindingsLedger, run_id: str, rejected: Collection[str]
) -> list[Finding]:
    """Non-rejected findings, the newest one per plan step (`superseded_findings`)."""
    found = [f for ref in state.findings if (f := ledger.get(run_id, ref.id)) is not None]
    dupes = superseded_findings(found, rejected)
    return [f for f in found if f.id not in dupes and f.id not in rejected]


MAX_UNVERIFIED = 3


def unverified_findings(
    state: GraphState, ledger: FindingsLedger, run_id: str, unverified: Mapping[str, str]
) -> list[Finding]:
    """The newest critic-only rejected finding of each plan step (best effort, at most
    `MAX_UNVERIFIED`): its figures passed every deterministic check, only the critic refused the
    claim."""
    found = [
        f
        for ref in state.findings
        if ref.id in unverified and (f := ledger.get(run_id, ref.id)) is not None
    ]
    newest: dict[str, tuple[int, Finding]] = {}
    for i, f in enumerate(found):
        key = f.step_id or f.id
        if key not in newest or (f.created_at, i) >= (newest[key][1].created_at, newest[key][0]):
            newest[key] = (i, f)
    ordered = sorted(newest.values(), key=lambda p: p[0])
    return [f for _i, f in ordered][-MAX_UNVERIFIED:]


def _figures(finding: Finding, store: ArtifactStore) -> tuple[str, tuple[float, ...], bool]:
    texts: list[str] = []
    numbers: list[float] = []
    truncated = False
    for aid in finding.evidence_artifact_ids[:ARTIFACTS_PER_FINDING]:
        with contextlib.suppress(Exception):
            prov = store.read_provenance(aid)
            fig = artifact_figures(
                aid, store.read_table(aid), prov.row_count, truncated=prov.truncated
            )
            truncated = truncated or prov.truncated
            texts.append(fig.text)
            numbers += fig.numbers
    text = "\n".join(texts)
    if len(text) > MAX_FIGURES:
        text = text[: MAX_FIGURES - 4].rstrip(", ;|\n") + " ..."
    return text, tuple(numbers[:MAX_NUMBERS]), truncated


def _hypotheses(tree: PlanTree | None, findings: Sequence[Finding]) -> tuple[HypothesisFacts, ...]:
    if tree is None:
        return ()
    out: list[HypothesisFacts] = []
    for h in tree.hypotheses:
        status = h.status.value
        if status == "open":
            steps = {s.id for s in tree.steps_for(h.id)}
            mine = [f.status for f in findings if f.step_id in steps]
            status = (
                "refuted"
                if "refuted" in mine
                else "supported"
                if "supported" in mine
                else "inconclusive"
            )
        out.append(HypothesisFacts(h.statement, status))
    return tuple(out)


def collect_input(
    state: GraphState,
    *,
    ledger: FindingsLedger,
    store: ArtifactStore,
    tree: PlanTree | None,
    run_id: str,
    rejected: Collection[str],
    partial: bool,
    stop_reason: str | None,
    verifier_outcomes: Mapping[str, str] | None = None,
    unverified: Mapping[str, str] | None = None,
) -> SynthesisInput:
    findings = verified_findings(state, ledger, run_id, rejected)
    kept_unverified: dict[str, str] = {}
    if partial and not findings and unverified:
        # nothing was verified: keep the best evidence the critic alone refused, labelled as such
        kept = unverified_findings(state, ledger, run_id, unverified)
        kept_unverified = {f.id: unverified[f.id] for f in kept}
        findings = kept
    facts = []
    for f in findings:
        figures, numbers, truncated = _figures(f, store)
        if f.id in kept_unverified:
            why = _one_line(kept_unverified[f.id], 160)
            note = (
                f"UNVERIFIED: the critic rejected this claim ({why}); its figures match the "
                "evidence but it was not independently confirmed"
            )
            facts.append(
                FindingFacts(
                    f.id,
                    f"Unverified: {f.claim}",
                    f"{note}. {f.caveat}" if f.caveat else note,
                    "low",
                    "inconclusive",
                    figures,
                    numbers,
                    truncated,
                    "inconclusive",
                )
            )
            continue
        facts.append(
            FindingFacts(
                f.id,
                f.claim,
                f.caveat,
                f.confidence,
                f.status,
                figures,
                numbers,
                truncated,
                (verifier_outcomes or {}).get(f.id),
            )
        )
    gaps = step_caveats(tree, [], []) if tree is not None else []  # unfinished steps only
    return SynthesisInput(
        objective=state.objective,
        findings=tuple(facts),
        hypotheses=_hypotheses(tree, findings),
        gaps=tuple(gaps[:MAX_GAPS]),
        partial=partial,
        stop_reason=stop_reason,
        rejected_ids=tuple(sorted(set(rejected) - set(kept_unverified))),
    )


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _record(sink: EventSink, run_id: str, s: Synthesis) -> None:
    emit(
        sink,
        run_id,
        EventType.TOOL_RESULT,
        PIPELINE_NODE,
        {
            "kind": EVENT_SYNTHESIS_BUILT,
            "key_points": len(s.key_points),
            "dropped_sentences": len(s.dropped),
            "dropped": list(s.dropped[:5]),
            "tokens": s.tokens,
            "findings": s.findings,
            "confidence": s.confidence,
            "model_confidence": s.model_confidence,
            "confidence_ceiling": s.confidence_ceiling,
            "ceiling_rules": list(s.ceiling_rules),
            "ceiling_inputs": s.ceiling_inputs,
            "fallback": s.fallback,
            "partial": s.partial,
        },
        key=f"{PIPELINE_NODE}:{EVENT_SYNTHESIS_BUILT}",
    )
    if s.fallback:
        emit(
            sink,
            run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {
                "kind": EVENT_SYNTHESIS_FALLBACK,
                "reason": s.fallback_reason,
                "findings": s.findings,
                "dropped_sentences": len(s.dropped),
            },
            key=f"{PIPELINE_NODE}:{EVENT_SYNTHESIS_FALLBACK}",
        )


def build_answer(
    synthesizer: Synthesizer,
    state: GraphState,
    *,
    ledger: FindingsLedger,
    store: ArtifactStore,
    tree: PlanTree | None,
    sink: EventSink,
    run_id: str,
    rejected: Collection[str],
    partial: bool,
    stop_reason: str | None = None,
    verifier_outcomes: Mapping[str, str] | None = None,
    unverified: Mapping[str, str] | None = None,
) -> AnswerSection:
    """The `## Answer` lines for the report (never raises)."""
    try:
        inp = collect_input(
            state,
            ledger=ledger,
            store=store,
            tree=tree,
            run_id=run_id,
            rejected=rejected,
            partial=partial,
            stop_reason=stop_reason,
            verifier_outcomes=verifier_outcomes,
            unverified=unverified,
        )
        result = synthesizer.synthesize(inp)
    except Exception as exc:  # assembling the input failed: summarize the findings in the state
        result = _from_state(state, partial, stop_reason, exc)
    with contextlib.suppress(Exception):
        _record(sink, run_id, result)
    return AnswerSection(render_answer(result), result.tokens)


def _from_state(
    state: GraphState, partial: bool, stop_reason: str | None, exc: Exception
) -> Synthesis:
    facts: Any = tuple(FindingFacts(f.id, f.claim) for f in state.findings)
    inp = SynthesisInput(state.objective, facts, partial=partial, stop_reason=stop_reason)
    return fallback_synthesis(inp, f"internal_error: {type(exc).__name__}: {str(exc)[:120]}")


__all__ = [
    "AnswerSection",
    "build_answer",
    "collect_input",
    "unverified_findings",
    "verified_findings",
]
