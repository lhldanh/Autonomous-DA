"""Adapter: the Verify phase of the orchestrator, built from the verification layers.

`make_verify_node(...)` returns a `GraphState -> NodeResult` node for `OrchestratorNodes.verify`.
For each finding in state it loads the ledger entry and its artifacts, runs L1, then (only if L1
did not fail and a critic is configured) L2, and maps the outcome to a verdict:

* all findings pass (warnings allowed)            -> PASS
* a fixable failure (empty/truncated result, bad period, NaN, claim number missing, units ...)
                                                    -> RETRY_EXECUTE
* a fan-out failure, or the critic refuted a claim -> REPLAN (the approach itself is wrong)

REPLAN wins over RETRY_EXECUTE. Retry limits are the orchestrator's budget, not this node's.
Findings are judged once: a passed one is not re-verified after a retry, and a rejected one is
considered superseded once a later round brings new findings (state never drops findings).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution.artifacts import ArtifactStore
from dataworker.investigator.ledger import Finding, FindingsLedger
from dataworker.orchestrator.nodes import Node
from dataworker.orchestrator.state import GraphState, NodeResult, Verdict
from dataworker.verification.checks import CHECK_FAN_OUT
from dataworker.verification.critic import (
    FindingVerification,
    LlmCritic,
    build_critic_input,
    combine,
)
from dataworker.verification.deterministic import verify_deterministic
from dataworker.verification.models import (
    CheckConfig,
    CheckResult,
    Severity,
    VerificationReport,
    load_artifacts,
)

VERIFY_NODE = "verify"
EVENT_KIND_VERIFICATION = "verification"
MAX_ERRORS_REPORTED = 10

Question = str | Callable[[GraphState], str]
# What the step a finding came from was meant to answer (its hypothesis and description).
Scope = Callable[[Finding], str | None]


def decide_verdict(results: list[FindingVerification]) -> Verdict:
    """Pure mapping from per-finding outcomes to the orchestrator verdict."""
    if not results:
        return Verdict.RETRY_EXECUTE  # nothing was recorded, so nothing can be reported
    if any(r.refuted or _fan_out_failed(r.l1) for r in results):
        return Verdict.REPLAN
    if any(r.severity is Severity.FAIL for r in results):
        return Verdict.RETRY_EXECUTE
    return Verdict.PASS


def _fan_out_failed(report: VerificationReport) -> bool:
    return any(r.name == CHECK_FAN_OUT for r in report.failures)


def _describe_failures(v: FindingVerification) -> list[str]:
    msgs = [f"finding {v.finding_id}: {r.name}: {r.message}" for r in v.l1.failures]
    if v.refuted and v.critic is not None:
        msgs.append(f"finding {v.finding_id}: critic: {'; '.join(v.critic.verdict.reasons)}")
    return msgs


def _payload(v: FindingVerification) -> dict[str, object]:
    def row(r: CheckResult) -> dict[str, str]:
        return {"name": r.name, "severity": r.severity.value, "message": r.message}

    payload: dict[str, object] = {
        "kind": EVENT_KIND_VERIFICATION,
        "finding_id": v.finding_id,
        "severity": v.severity.value,
        "l1": [row(r) for r in v.l1.results if r.severity is not Severity.INFO],
    }
    if v.critic is not None:
        payload["critic"] = {
            "verdict": v.critic.verdict.verdict,
            "reasons": v.critic.verdict.reasons,
            "caveats": v.critic.verdict.caveats,
            "guard": v.critic.guard,
            "valid": v.critic.valid,
            "prompt_version": v.critic.prompt_version,
        }
    return payload


def make_verify_node(
    *,
    run_id: str,
    ledger: FindingsLedger,
    store: ArtifactStore,
    critic: LlmCritic | None = None,
    sink: EventSink | None = None,
    question: Question | None = None,
    config: CheckConfig | None = None,
    on_result: Callable[[FindingVerification], None] | None = None,
    l1: bool = True,
    scope: Scope | None = None,
) -> Node:
    """Build the verify node for one run (it carries the run id, which the state does not).

    `question` defaults to the objective in state; `critic=None` runs L1 only (the L2 ablation).
    `on_result` receives every `FindingVerification`, e.g. to keep it for the report phase.
    `scope` maps a finding to the scope of its step: the critic judges the claim against that, not
    against the whole objective. `l1=False` skips the deterministic checks (the step-level
    ablation): every finding then passes L1 with no results, whatever its evidence."""
    passed: set[str] = set()
    rejected: set[str] = set()

    def verify(state: GraphState, /) -> NodeResult:
        q = question(state) if callable(question) else (question or state.objective)
        results: list[FindingVerification] = []
        errors: list[str] = []
        tokens = 0
        # State only ever grows, so a rejected finding stays in it. A rejected finding counts as
        # superseded once a later round brings new findings; it is not judged again.
        fresh = [r for r in state.findings if r.id not in passed and r.id not in rejected]
        for ref in fresh:
            finding = ledger.get(run_id, ref.id)
            if finding is None:
                errors.append(f"finding {ref.id} is not in the ledger")
                continue
            artifacts, _ = load_artifacts(store, list(finding.evidence_artifact_ids))
            l1_report = (
                verify_deterministic(finding, artifacts, config=config)
                if l1
                else VerificationReport(finding_id=finding.id, results=[])
            )
            crit = None
            if critic is not None and l1_report.passed:
                try:
                    crit = critic.review(
                        build_critic_input(q, finding.claim, artifacts, _scope(scope, finding))
                    )
                    tokens += crit.tokens_used
                except Exception as exc:  # an unavailable critic must not sink the run
                    errors.append(f"critic failed for {ref.id}: {type(exc).__name__}: {exc}")
            v = combine(l1_report, crit)
            results.append(v)
            if v.severity is Severity.FAIL:
                rejected.add(ref.id)
                errors += _describe_failures(v)
            else:
                passed.add(ref.id)
            _emit(sink, run_id, state.budget.steps, v)
            if on_result is not None:
                on_result(v)
        if not state.findings:
            verdict = Verdict.RETRY_EXECUTE
            errors.append("no findings to verify")
        elif results:
            verdict = decide_verdict(results)
        elif fresh:  # none of the new findings could even be loaded
            verdict = Verdict.RETRY_EXECUTE
        elif rejected:
            verdict = Verdict.RETRY_EXECUTE
            errors.append("no new findings since the rejected ones")
        else:
            verdict = Verdict.PASS  # everything was verified in an earlier round
        return NodeResult(verdict=verdict, tokens_used=tokens, errors=errors[:MAX_ERRORS_REPORTED])

    return verify


def _scope(scope: Scope | None, finding: Finding) -> str | None:
    if scope is None:
        return None
    try:
        return scope(finding)
    except Exception:  # a missing plan must not sink verification: no scope, whole question
        return None


def _emit(sink: EventSink | None, run_id: str, step: int, v: FindingVerification) -> None:
    if sink is None:
        return
    with contextlib.suppress(Exception):
        sink.emit(
            run_id,
            EventType.TOOL_RESULT,
            node=VERIFY_NODE,
            payload=_payload(v),
            idempotency_key=f"verification:{v.finding_id}:{step}",
        )
