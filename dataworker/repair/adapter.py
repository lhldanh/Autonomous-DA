"""Orchestrator adapter (ADA-66): turn a :class:`RepairOutcome` into a ``NodeResult``.

WHY: the graph state is a closed, size-capped schema. The repair loop's rich outcome is reduced
to short error strings, one finding and a verdict, so a failed repair becomes an ordinary
Verify -> Plan retry that spends the orchestrator's retry budget rather than a special path.
"""

from __future__ import annotations

from dataworker.orchestrator.state import FindingRef, NodeResult, Verdict
from dataworker.repair.classify import FailureClass
from dataworker.repair.loop import RepairOutcome

MAX_ERRORS = 6


def to_node_errors(outcome: RepairOutcome) -> NodeResult:
    if outcome.status == "ok":
        last = outcome.attempts[-1].sql_hash if outcome.attempts else "none"
        findings = (
            [FindingRef(id=f"repair-{last}", claim="SQL repaired and executed")]
            if len(outcome.attempts) > 1
            else []
        )
        return NodeResult(
            tokens_used=outcome.tokens_used, findings=findings, errors=list(outcome.warnings)
        )
    errors = [f"repair escalated ({outcome.failure_class.value}): {outcome.reason}"]
    errors += [f"replan hint: {s}" for s in outcome.suggestions_for_replan]
    last = outcome.attempts[-1].sql_hash if outcome.attempts else "none"
    verdict = (
        Verdict.RETRY_EXECUTE
        if outcome.failure_class is FailureClass.SOURCE_UNAVAILABLE
        else Verdict.REPLAN
    )
    return NodeResult(
        tokens_used=outcome.tokens_used,
        verdict=verdict,
        errors=errors[:MAX_ERRORS],
        findings=[
            FindingRef(
                id=f"repair-fail-{last}",
                claim=f"repair gave up after {len(outcome.attempts)} attempt(s): "
                f"{outcome.failure_class.value}"[:300],
            )
        ],
    )
