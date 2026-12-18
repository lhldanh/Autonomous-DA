"""An investigator that ran out of budget after successful queries but recorded nothing leaves an
`inconclusive` finding that cites those query results (not an empty one)."""

from __future__ import annotations

from dataworker.agents import InvestigatorBrief
from dataworker.investigator import InvestigatorResult, StopReason
from dataworker.investigator.ledger import MAX_EVIDENCE
from dataworker.orchestrator.fanout import SYNTHETIC_AGENT, AgentContext
from dataworker.planning import StepStatus
from tests.orchestrator.test_fanout import RUN, Harness


def runner_of(reason: StopReason, artifacts: list[str]):
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        return InvestigatorResult(
            stop_reason=reason,
            steps=6,
            tokens_used=25_000,
            artifact_ids=artifacts,
            prompt_version="test",
        )

    return runner


def synthetic(h: Harness):
    return [f for f in h.ledger.list(RUN) if f.agent == SYNTHETIC_AGENT]


def test_budget_exhausted_with_artifacts_cites_them() -> None:
    h = Harness(("s1",), runner_of(StopReason.TOKEN_BUDGET, ["art-a", "art-b"]))
    h.fan.execute(h.state())
    [syn] = synthetic(h)
    assert syn.status == "inconclusive" and syn.step_id == "s1"
    assert syn.evidence_artifact_ids == ["art-a", "art-b"]
    assert "2 query result(s)" in (syn.caveat or "") and "token_budget" in syn.claim
    assert h.step_status("s1") is StepStatus.FAILED  # the step is still not a success


def test_the_citations_are_capped() -> None:
    ids = [f"art-{i}" for i in range(MAX_EVIDENCE + 5)]
    h = Harness(("s1",), runner_of(StopReason.STEP_CAP, ids))
    h.fan.execute(h.state())
    [syn] = synthetic(h)
    assert syn.evidence_artifact_ids == ids[-MAX_EVIDENCE:]


def test_budget_exhausted_without_artifacts_stays_evidence_free() -> None:
    h = Harness(("s1",), runner_of(StopReason.TOKEN_BUDGET, []))
    h.fan.execute(h.state())
    [syn] = synthetic(h)
    assert syn.evidence_artifact_ids == []


def test_a_non_budget_stop_does_not_cite_artifacts() -> None:
    h = Harness(("s1",), runner_of(StopReason.NO_FINDING, ["art-a"]))
    h.fan.execute(h.state())
    [syn] = synthetic(h)
    assert syn.evidence_artifact_ids == []
