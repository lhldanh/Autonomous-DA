"""The Reflect node adapter (ADA-282): `OrchestratorNodes.reflect` for a pipeline run.

`make_reflect_node` gathers the run's own facts (objective, clarification answers, plan outcome,
findings ledger, verification results, repair attempts, errors) from the stores the pipeline
already writes (event sink, findings ledger, plan repository) and hands them to a `Reflector`,
which proposes candidate memories through the `MemoryManager`. The node returns an empty
`NodeResult` apart from the tokens the reflection used, and it never raises: a failure is
recorded as a `reflection` event and the run ends normally.

`RunEvidenceChecker` is the `EvidenceChecker` for the memory gate: a reference is valid only if
it is an id of that run (finding, artifact or clarification question), so a memory cannot cite
another run's or an invented id.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from dataworker.clarify import load_clarified_objective
from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.investigator.ledger import FindingsLedger
from dataworker.memory.models import EvidenceRef
from dataworker.memory.reflect import (
    EVENT_KIND,
    NODE,
    CheckFact,
    ClarificationFact,
    FindingFact,
    ReflectInput,
    Reflector,
    RepairFact,
    VerificationFact,
)
from dataworker.memory.signals import SignalFacts
from dataworker.orchestrator import GraphState, Node, NodeResult
from dataworker.pipeline.events import emit
from dataworker.pipeline.memory import collect_signal_facts
from dataworker.pipeline.nodes import PipelineParts
from dataworker.planning import PlanRepository

EVENT_VERIFICATION = "verification"
EVENT_REPAIR_ATTEMPT = "repair_attempt"
EVENT_REPAIR_ESCALATED = "repair_escalated"
_EXECUTE_NODE = "execute"
_REPAIR_NODE = "repair"
_MAX_ERRORS = 10

ReflectFactory = Callable[[PipelineParts], Node]


def _clarifications(sink: EventSink, run_id: str) -> tuple[ClarificationFact, ...]:
    clarified = load_clarified_objective(sink, run_id)
    if clarified is None:
        return ()
    defs = {
        name: next(
            (
                d.split(":", 1)[1].strip().splitlines()[0]
                for d in clarified.metric_definitions
                if d.lstrip().startswith(f"- {name}:")
            ),
            None,
        )
        for name in clarified.metrics
    }
    facts = []
    for a in clarified.answers:
        definition = next((text for name, text in defs.items() if text and name in a.summary), None)
        facts.append(
            ClarificationFact(
                question_id=a.question_id,
                term=a.term,
                summary=a.summary,
                assumed=a.assumed,
                definition=definition,
            )
        )
    return tuple(facts)


def _verifications(events: list[Any]) -> tuple[VerificationFact, ...]:
    out = []
    for e in events:
        p = e.payload
        if p.get("kind") != EVENT_VERIFICATION:
            continue
        checks = tuple(
            CheckFact(str(r.get("name", "")), str(r.get("severity", "")), str(r.get("message", "")))
            for r in p.get("l1", [])
            if r.get("severity") in ("warn", "fail")
        )
        critic = p.get("critic") or {}
        out.append(
            VerificationFact(
                finding_id=str(p.get("finding_id", "")),
                severity=str(p.get("severity", "info")),
                checks=checks,
                critic_unsupported=critic.get("verdict") == "unsupported",
            )
        )
    return tuple(out)


def _repairs(events: list[Any]) -> tuple[RepairFact, ...]:
    """Runs of failed repair attempts that ended in a success, paired with the artifact of the
    execution that succeeded (the last `ok` execute result before the success attempt)."""
    out: list[RepairFact] = []
    failures: list[tuple[str, str | None]] = []
    artifact: str | None = None
    for e in events:
        p = e.payload
        if e.node == _EXECUTE_NODE and p.get("status") == "ok" and p.get("artifact_id"):
            artifact = str(p["artifact_id"])
        elif e.node == _REPAIR_NODE and p.get("kind") == EVENT_REPAIR_ESCALATED:
            failures = []
        elif e.node == _REPAIR_NODE and p.get("kind") == EVENT_REPAIR_ATTEMPT:
            if p.get("outcome") == "success":
                if failures and artifact:
                    out.append(RepairFact(tuple(failures), artifact))
                failures = []
            else:
                failures.append((str(p.get("class", "unknown")), p.get("error_code")))
    return tuple(out)


def _plan_outcome(state: GraphState, repo: PlanRepository, run_id: str) -> str:
    tree = repo.get_current(run_id)
    counts: dict[str, int] = {}
    for s in tree.steps if tree else []:
        counts[s.status.value] = counts.get(s.status.value, 0) + 1
    steps = ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "no steps"
    kind = state.report_kind or "no report"
    exhausted = (
        f", budget exhausted: {state.budget_exhausted.value}" if state.budget_exhausted else ""
    )
    return f"{kind} report; steps: {steps}{exhausted}"


def collect_reflect_input(
    state: GraphState,
    *,
    run_id: str,
    workspace_id: str,
    sink: EventSink,
    ledger: FindingsLedger,
    repo: PlanRepository,
    dataset_hash: str | None = None,
) -> ReflectInput:
    events = sink.list_events(run_id)
    found = ledger.list(run_id)
    findings = tuple(
        FindingFact(
            id=f.id,
            claim=f.claim,
            evidence_artifact_ids=tuple(f.evidence_artifact_ids),
            caveat=f.caveat,
            step_id=f.step_id,
            status=f.status,
            memory_suggestions=tuple(f.memory_suggestions),
        )
        for f in found
    )
    verifications = _verifications(events)
    verified = {
        v.finding_id: v.severity != "fail" and not v.critic_unsupported for v in verifications
    }
    return ReflectInput(
        run_id=run_id,
        workspace_id=workspace_id,
        objective=state.objective,
        plan_outcome=_plan_outcome(state, repo, run_id),
        findings=findings,
        verifications=verifications,
        repairs=_repairs(events),
        clarifications=_clarifications(sink, run_id),
        errors=tuple(state.errors[-_MAX_ERRORS:]),
        dataset_hash=dataset_hash,
        signals=_signals(state, events, found, repo, run_id, verified),
    )


def _signals(
    state: GraphState,
    events: list[Any],
    found: list[Any],
    repo: PlanRepository,
    run_id: str,
    verified: dict[str, bool],
) -> SignalFacts:
    """Facts of the newer run signals; empty (and Reflect unchanged) when there are none."""
    try:
        return collect_signal_facts(state, events, found, repo.get_current(run_id), verified)
    except Exception:  # an aid: never lose the rest of the reflection
        return SignalFacts()


class RunEvidenceChecker:
    """Memory-gate `EvidenceChecker`: a ref must be an id that run really produced."""

    def __init__(self, ledger: FindingsLedger, sink: EventSink) -> None:
        self._ledger = ledger
        self._sink = sink

    def exists(self, ref: EvidenceRef) -> bool:
        try:
            if ref.kind == "finding":
                return self._ledger.get(ref.run_id, ref.id) is not None
            if ref.kind == "artifact":
                return any(ref.id in f.evidence_artifact_ids for f in self._ledger.list(ref.run_id))
            if ref.kind == "clarification":
                return any(c.question_id == ref.id for c in _clarifications(self._sink, ref.run_id))
        except Exception:
            return False
        return False


def make_reflect_node(
    *,
    reflector: Reflector,
    workspace_id: str,
    run_id: str,
    sink: EventSink,
    ledger: FindingsLedger,
    repo: PlanRepository,
    dataset_hash: str | None = None,
) -> Node:
    """`GraphState -> NodeResult` for `OrchestratorNodes.reflect`. Never raises."""

    def reflect(state: GraphState, /) -> NodeResult:
        try:
            inp = collect_reflect_input(
                state,
                run_id=run_id,
                workspace_id=workspace_id,
                sink=sink,
                ledger=ledger,
                repo=repo,
                dataset_hash=dataset_hash,
            )
            result = reflector.reflect(inp)
            return NodeResult(tokens_used=result.tokens_used)
        except Exception as exc:  # reflection must never fail the run
            with contextlib.suppress(Exception):
                emit(
                    sink,
                    run_id,
                    EventType.TOOL_RESULT,
                    NODE,
                    {
                        "kind": EVENT_KIND,
                        "failed": True,
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                        "proposed": 0,
                    },
                    key=f"{NODE}:{EVENT_KIND}:failed",
                )
            return NodeResult()

    return reflect


def reflect_factory(
    reflector: Reflector, workspace_id: str, *, dataset_hash: str | None = None
) -> ReflectFactory:
    """What `build_pipeline(reflect=...)` takes: it binds the run's own stores at build time."""

    def factory(parts: PipelineParts) -> Node:
        return make_reflect_node(
            reflector=reflector,
            workspace_id=workspace_id,
            run_id=parts.run_id,
            sink=parts.sink,
            ledger=parts.ledger,
            repo=parts.repo,
            dataset_hash=dataset_hash,
        )

    return factory


__all__ = [
    "ReflectFactory",
    "RunEvidenceChecker",
    "collect_reflect_input",
    "make_reflect_node",
    "reflect_factory",
]
