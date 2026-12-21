"""Fan-out: hypothesis lifecycle, replan triggers, failure handling and budget pooling.

Fake runners only: no model, no network.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from dataworker.agents import InvestigatorBrief
from dataworker.investigator import InvestigatorResult, StopReason
from dataworker.investigator.ledger import Finding
from dataworker.orchestrator import BudgetConfig, BudgetUsage, GraphState, NodeResult, Verdict
from dataworker.orchestrator.fanout import (
    SYNTHETIC_AGENT,
    AgentContext,
    FanOutConfig,
    carve_sub_budgets,
    share_timeout,
)
from dataworker.planning import (
    Hypothesis,
    PlanStep,
    PlanTree,
    ReplanPolicy,
    StepStatus,
)
from dataworker.planning.models import HypothesisStatus
from dataworker.planning.replan import count_replans
from tests.orchestrator.test_fanout import RUN, Harness, finding_for, ok_runner, sid


def two_hypotheses(deps: dict[str, list[str]] | None = None) -> PlanTree:
    return PlanTree(
        hypotheses=[
            Hypothesis(id="h1", statement="churn drove the drop"),
            Hypothesis(id="h2", statement="pricing drove the drop"),
        ],
        steps=[
            PlanStep(id="s1", hypothesis_id="h1", description="check churn"),
            PlanStep(id="s2", hypothesis_id="h2", description="check pricing"),
        ],
    )


def finding_with(ctx: AgentContext, step: str, **upd: Any) -> InvestigatorResult:
    """Like `finding_for`, with changed fields (status, caveat, follow-ups ...)."""
    f = Finding(
        **{
            "id": f"f-{step}",
            "run_id": ctx.run_id,
            "claim": f"claim {step}",
            "evidence_artifact_ids": [f"art-{step}"],
            "confidence": "medium",
            "agent": "investigator",
            "phase": "execute",
            **upd,
        }
    )
    ctx.ledger.add(f)
    return InvestigatorResult(
        findings=[f.ref()],
        stop_reason=StopReason.FINAL_ANSWER,
        steps=2,
        tokens_used=100,
        final_answer="done",
        prompt_version="test",
    )


def verify_of(h: Harness, inner: Any = None) -> Any:
    return h.fan.wrap_verify(inner or (lambda state: NodeResult()))


def hyp_status(h: Harness, hid: str) -> HypothesisStatus:
    tree = h.plans.get_current(RUN)
    assert tree is not None
    return tree.hypothesis(hid).status


def kinds(h: Harness) -> list[str]:
    return [str(e.payload.get("kind")) for e in h.sink.list_events(RUN)]


def trigger_events(h: Harness) -> list[str]:
    return [
        str(e.payload.get("trigger"))
        for e in h.sink.list_events(RUN)
        if e.payload.get("kind") == "replan_triggered"
    ]


# -- hypothesis lifecycle -------------------------------------------------------------------
def refuting_runner(refuted: set[str], **extra: Any) -> Any:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        step = sid(brief)
        upd = {"status": "refuted" if step in refuted else "supported", **extra}
        return finding_with(ctx, step, **upd)

    return runner


def test_a_verified_refutation_is_a_result_not_a_reason_to_replan() -> None:
    h = Harness(("s1", "s2"), refuting_runner({"s1"}), tree=two_hypotheses())
    state = h.state()
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert hyp_status(h, "h1") is HypothesisStatus.REFUTED
    assert hyp_status(h, "h2") is HypothesisStatus.OPEN  # answered by its own finished step
    assert (out.verdict or Verdict.PASS) is Verdict.PASS  # the run goes on to the report
    assert h.fan.replan_decision(state) is None
    assert trigger_events(h) == [] and "replan_blocked" not in kinds(h)
    assert "hypothesis_refuted" in kinds(h)  # still recorded, with the steps behind it


def test_every_hypothesis_refuted_by_verified_findings_still_finishes_without_a_replan() -> None:
    h = Harness(("s1", "s2"), refuting_runner({"s1", "s2"}), tree=two_hypotheses())
    state = h.state()
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert hyp_status(h, "h1") is HypothesisStatus.REFUTED
    assert hyp_status(h, "h2") is HypothesisStatus.REFUTED
    assert (out.verdict or Verdict.PASS) is Verdict.PASS and trigger_events(h) == []
    assert out.errors == []


def test_a_refutation_beside_an_unanswered_hypothesis_still_replans() -> None:
    h = Harness(("s1",), refuting_runner({"s1"}), tree=two_hypotheses())
    state = h.state()
    h.plans.update_step(RUN, "s2", StepStatus.SKIPPED)  # h2 will never run
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert out.verdict is Verdict.REPLAN
    decision = h.fan.replan_decision(state)
    assert decision is not None and decision.trigger.value == "hypothesis_refuted"
    assert "h1" in decision.reason and "h2" in decision.reason
    assert trigger_events(h) == ["hypothesis_refuted"]


def test_one_supported_finding_keeps_the_hypothesis_open() -> None:
    tree = PlanTree(
        hypotheses=[Hypothesis(id="h1", statement="churn")],
        steps=[
            PlanStep(id="s1", hypothesis_id="h1", description="a"),
            PlanStep(id="s2", hypothesis_id="h1", description="b"),
        ],
    )
    h = Harness(("s1", "s2"), refuting_runner({"s1"}), tree=tree)
    state = h.state()
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert hyp_status(h, "h1") is HypothesisStatus.OPEN
    assert (out.verdict or Verdict.PASS) is Verdict.PASS and trigger_events(h) == []


def test_a_failed_step_does_not_count_as_a_refutation() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s2":
            raise RuntimeError("boom")
        return refuting_runner({"s1"})(brief, ctx)

    tree = PlanTree(
        hypotheses=[Hypothesis(id="h1", statement="churn")],
        steps=[
            PlanStep(id="s1", hypothesis_id="h1", description="a"),
            PlanStep(id="s2", hypothesis_id="h1", description="b"),
        ],
    )
    h = Harness(("s1", "s2"), runner, tree=tree, policy=ReplanPolicy(max_step_attempts=1))
    state = h.state()
    h.fan.execute(state)
    verify_of(h)(state)
    assert hyp_status(h, "h1") is HypothesisStatus.OPEN


def test_verifier_rejected_steps_do_not_refute_their_hypothesis_and_log_the_trigger() -> None:
    h = Harness(("s1", "s2"), refuting_runner(set()), tree=two_hypotheses())
    state = h.state()
    h.fan.execute(state)

    def inner(_state: GraphState) -> NodeResult:  # the real verifier rejects s1's finding
        h.plans.update_step(RUN, "s1", StepStatus.REJECTED, caveat="sum does not match")
        return NodeResult(verdict=Verdict.REPLAN)

    out = verify_of(h, inner)(state)
    assert out.verdict is Verdict.REPLAN  # the verifier's verdict is untouched
    # a rejected finding says its numbers were wrong, not that the hypothesis is false
    assert hyp_status(h, "h1") is HypothesisStatus.OPEN
    assert "hypothesis_refuted" not in kinds(h)
    decision = h.fan.replan_decision(state)
    assert decision is not None and decision.trigger.value == "finding_rejected"
    assert decision.affected_step_ids == ["s1"] and "sum does not match" in decision.reason
    assert not decision.keep_findings
    assert trigger_events(h) == ["finding_rejected"]


def test_a_refuting_finding_the_verifier_rejected_does_not_refute() -> None:
    h = Harness(("s1", "s2"), refuting_runner({"s1"}), tree=two_hypotheses())
    state = h.state()
    h.fan.execute(state)

    def inner(_state: GraphState) -> NodeResult:
        h.plans.update_step(RUN, "s1", StepStatus.REJECTED, caveat="verifier: not reproduced")
        return NodeResult(verdict=Verdict.REPLAN)

    verify_of(h, inner)(state)
    assert hyp_status(h, "h1") is HypothesisStatus.OPEN and "hypothesis_refuted" not in kinds(h)


def test_schema_tagged_finding_triggers_a_logged_replan() -> None:
    runner = refuting_runner(
        set(), caveat="schema_assumption_invalid: orders.state is orders.status"
    )
    h = Harness(("s1",), runner)
    state = h.state()
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert out.verdict is Verdict.REPLAN
    decision = h.fan.replan_decision(state)
    assert decision is not None and decision.trigger.value == "schema_assumption_invalid"
    assert decision.affected_step_ids == ["s1"] and "orders.status" in decision.reason
    assert trigger_events(h) == ["schema_assumption_invalid"]


def test_schema_tag_in_a_followup_counts_and_an_untagged_run_does_not_fire() -> None:
    h = Harness(
        ("s1",),
        refuting_runner(set(), suggested_followups=["schema_assumption_invalid: re-explore"]),
    )
    state = h.state()
    h.fan.execute(state)
    assert verify_of(h)(state).verdict is Verdict.REPLAN

    calm = Harness(("s1",), ok_runner)
    calm.fan.execute(calm.state())
    assert (verify_of(calm)(calm.state()).verdict or Verdict.PASS) is Verdict.PASS
    assert trigger_events(calm) == []


def test_replan_blocked_by_the_limit_is_logged_and_the_run_goes_on() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            raise RuntimeError("no such table")
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2"),
        runner,
        policy=ReplanPolicy(max_replans=0, max_step_attempts=1),
    )
    state = h.state()
    h.fan.execute(state)
    out = verify_of(h)(state)
    assert (out.verdict or Verdict.PASS) is Verdict.PASS
    assert any("replan blocked (replan_limit)" in e for e in out.errors)
    assert "replan_blocked" in kinds(h)


# -- failure handling -----------------------------------------------------------------------
def test_crash_leaves_an_inconclusive_finding_and_a_replan_trigger_after_the_retry() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            raise RuntimeError("no such table")
        return finding_for(ctx, sid(brief))

    h = Harness(("s1", "s2"), runner)  # default policy: two attempts
    state = h.state()
    result = h.fan.execute(state)
    assert result.done_step_ids == ["s2"]  # the sibling is untouched
    [synthetic] = [f for f in h.ledger.list(RUN) if f.agent == SYNTHETIC_AGENT]
    assert synthetic.status == "inconclusive" and synthetic.step_id == "s1"
    assert synthetic.evidence_artifact_ids == [] and "no such table" in (synthetic.caveat or "")
    assert synthetic.id not in [f.id for f in result.findings]  # the verifier never sees it

    first = verify_of(h)(state)
    assert first.verdict is Verdict.RETRY_EXECUTE and trigger_events(h) == []  # retry first
    h.fan.execute(state)
    second = verify_of(h)(state)
    assert second.verdict is Verdict.REPLAN
    assert trigger_events(h) == ["step_failed"]
    assert len([f for f in h.ledger.list(RUN) if f.agent == SYNTHETIC_AGENT]) == 2
    assert hyp_status(h, "h1") is HypothesisStatus.OPEN  # a crash refutes nothing


def test_timeout_leaves_an_inconclusive_finding_and_siblings_finish() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s1":
            while not ctx.should_stop():
                time.sleep(0.005)
            ctx.check()
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2"),
        runner,
        config=FanOutConfig(timeout_s=0.1, poll_interval_s=0.01),
        policy=ReplanPolicy(max_step_attempts=1),
    )
    state = h.state()
    result = h.fan.execute(state)
    assert result.done_step_ids == ["s2"]
    [synthetic] = [f for f in h.ledger.list(RUN) if f.agent == SYNTHETIC_AGENT]
    assert synthetic.status == "inconclusive" and "timed out" in (synthetic.caveat or "")
    assert verify_of(h)(state).verdict is Verdict.REPLAN
    assert trigger_events(h) == ["step_failed"]


def test_an_investigator_that_ran_out_of_budget_keeps_its_finding_and_no_inconclusive_one() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        return finding_for(ctx, sid(brief)).model_copy(update={"stop_reason": StopReason.STEP_CAP})

    h = Harness(("s1",), runner)
    result = h.fan.execute(h.state())
    assert [f.id for f in result.findings] == ["f-s1"]
    statuses = sorted(f.status for f in h.ledger.list(RUN))
    assert statuses == ["supported"]


def test_merged_findings_carry_the_step_and_a_usage_share() -> None:
    h = Harness(("s1", "s2"), ok_runner)
    h.fan.execute(h.state())
    f = h.ledger.get(RUN, "f-s1")
    assert f is not None and f.step_id == "s1"
    assert f.usage is not None and f.usage.tokens == 100 and f.usage.steps == 2


# -- budgets --------------------------------------------------------------------------------
def test_tokens_an_early_finisher_did_not_spend_go_to_the_investigators_still_waiting() -> None:
    grants: list[int] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        grants.append(brief.budget.max_tokens or 0)
        return finding_for(ctx, sid(brief))  # uses 100 of its grant

    h = Harness(
        ("s1", "s2", "s3"),
        runner,
        budgets=BudgetConfig(max_tokens=60_000),
        config=FanOutConfig(
            max_parallel=1,
            reserve_fraction=0.0,
            per_agent_max_tokens=60_000,
            poll_interval_s=0.01,
        ),
    )
    h.fan.execute(h.state())
    assert grants == [20_000, 29_950, 59_800]
    assert sum(r.usage.tokens for r in h.investigators()) == 300


def test_grants_never_exceed_the_pool_even_when_everyone_spends_everything() -> None:
    grants: list[int] = []

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        grants.append(brief.budget.max_tokens or 0)
        used = brief.budget.max_tokens or 0
        return finding_for(ctx, sid(brief)).model_copy(update={"tokens_used": used})

    h = Harness(
        ("s1", "s2", "s3"),
        runner,
        budgets=BudgetConfig(max_tokens=30_000),
        config=FanOutConfig(max_parallel=1, reserve_fraction=0.0, poll_interval_s=0.01),
    )
    result = h.fan.execute(h.state())
    assert grants == [10_000, 10_000, 10_000] and result.tokens_used == 30_000


def test_the_reserve_is_kept_while_a_later_wave_remains_and_released_in_the_last() -> None:
    grants: dict[str, int] = {}

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        grants[sid(brief)] = brief.budget.max_tokens or 0
        return finding_for(ctx, sid(brief))

    h = Harness(
        ("s1", "s2"),
        runner,
        budgets=BudgetConfig(max_tokens=40_000),
        deps={"s2": ["s1"]},
    )
    h.fan.execute(h.state())
    assert grants["s1"] == 30_000  # 40k * 0.75: s2 is still to come
    assert grants["s2"] == 39_900  # last wave: the 25% reserve is released (40k - 100 spent)


def test_release_does_not_start_investigators_the_reserved_budget_could_not_pay_for() -> None:
    cfg = FanOutConfig(min_agent_tokens=2_000)
    budgets = BudgetConfig(max_tokens=100_000)
    low = BudgetUsage(tokens=98_000)  # 2_000 left: 1_500 spendable with the reserve held back
    assert carve_sub_budgets(1, cfg, budgets, low, release_reserve=True).launch == 0
    ok = carve_sub_budgets(2, cfg, budgets, BudgetUsage(tokens=20_000), release_reserve=True)
    assert ok.launch == 2 and ok.pool_tokens == 80_000 and ok.per_agent.max_tokens == 40_000
    held = carve_sub_budgets(2, cfg, budgets, BudgetUsage(tokens=20_000))
    assert held.pool_tokens == 60_000 and held.per_agent.max_tokens == 30_000


def test_timeout_is_a_share_of_the_remaining_time_capped_by_the_configured_value() -> None:
    cfg = FanOutConfig(timeout_s=120.0, max_parallel=3)
    assert share_timeout(1_000, 1, cfg) == 120.0  # plenty of time: the old fixed cap
    assert share_timeout(100, 3, cfg) == 100.0  # one round of three
    assert share_timeout(100, 6, cfg) == 50.0  # two rounds
    assert share_timeout(100, 7, cfg) == pytest.approx(100 / 3)  # three rounds
    assert share_timeout(-5, 2, cfg) == 0.0
    sub = carve_sub_budgets(4, cfg, BudgetConfig(max_seconds=40), BudgetUsage())
    assert sub.timeout_s == pytest.approx(15.0)  # 40s * 0.75 reserve-adjusted / 2 rounds
    assert sub.pool_seconds == pytest.approx(30.0)


def test_each_investigator_gets_its_own_timeout_share() -> None:
    h = Harness(("s1", "s2"), ok_runner, budgets=BudgetConfig(max_seconds=40.0))
    h.fan.execute(h.state())
    started = [
        e.payload for e in h.sink.list_events(RUN) if e.payload.get("kind") == "fan_out_started"
    ]
    assert started and started[0]["timeout_s"] <= 40.0


# -- an investigator that ends without recording a finding ---------------------------------------
def no_finding_runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
    return InvestigatorResult(
        stop_reason=StopReason.NO_FINDING,
        steps=3,
        tokens_used=80,
        final_answer="I looked at the metric definitions.",
        prompt_version="test",
    )


def test_a_stop_with_no_finding_is_a_failed_step_with_an_inconclusive_finding() -> None:
    h = Harness(("s1",), no_finding_runner)
    state = h.state()
    h.fan.execute(state)
    tree = h.plans.get_current(RUN)
    assert tree is not None
    step = next(s for s in tree.steps if s.id == "s1")
    assert step.status is StepStatus.FAILED
    assert step.caveat == "investigator ended without recording a finding"
    [syn] = [f for f in h.ledger.list(RUN) if f.agent == SYNTHETIC_AGENT]
    assert syn.status == "inconclusive" and syn.step_id == "s1"
    assert syn.caveat == "investigator ended without recording a finding"
    assert syn.claim == "step s1 inconclusive: investigator ended without recording a finding"
    finished = [
        e.payload
        for e in h.sink.list_events(RUN)
        if e.payload.get("kind") == "investigator_finished"
    ]
    assert [p["status"] for p in finished] == ["failed"] and finished[0]["findings"] == 0


def test_the_replan_after_no_finding_says_what_happened_not_finding_rejected() -> None:
    h = Harness(("s1",), no_finding_runner, policy=ReplanPolicy(max_step_attempts=1))
    state = h.state()
    h.fan.execute(state)
    # the real verifier has nothing to check and nothing to re-run: it asks for a replan
    out = verify_of(h, lambda _s: NodeResult(verdict=Verdict.REPLAN))(state)
    assert out.verdict is Verdict.REPLAN
    decision = h.fan.replan_decision(state)
    assert decision is not None and decision.trigger.value == "step_failed"
    assert "rejected" not in decision.reason
    assert "s1: investigator ended without recording a finding" in decision.reason
    assert decision.affected_step_ids == ["s1"] and decision.keep_findings
    assert trigger_events(h) == ["step_failed"]


def test_a_step_stopped_on_budget_after_a_finding_never_triggers_step_failed() -> None:
    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        res = finding_for(ctx, sid(brief))
        return res.model_copy(update={"stop_reason": StopReason.TOKEN_BUDGET})

    h = Harness(("s1", "s2"), runner, policy=ReplanPolicy(max_step_attempts=1))
    state = h.state()
    result = h.fan.execute(state)
    assert sorted(result.done_step_ids) == ["s1", "s2"]
    assert verify_of(h)(state).verdict is not Verdict.REPLAN
    assert trigger_events(h) == []
    assert count_replans(h.plans.list_revisions(RUN)) == 0
    tree = h.plans.get_current(RUN)
    assert tree is not None and all(s.status is StepStatus.DONE for s in tree.steps)
    assert all("stopped early: token_budget" in (s.caveat or "") for s in tree.steps)
    stopped = [
        e.payload for e in h.sink.list_events(RUN) if e.payload.get("kind") == "step_stopped_early"
    ]
    assert sorted(p["step_id"] for p in stopped) == ["s1", "s2"]
    assert stopped[0]["stop_reason"] == "token_budget"


def test_a_rejected_parent_is_replanned_together_with_its_waiting_dependents() -> None:
    # b18_4: s2 builds on s1; when s1 is rejected s2 can never run, so it must go to the planner
    # with its parent instead of being reported as "not executed"
    tree = PlanTree(
        hypotheses=[Hypothesis(id="h1", statement="rank gap tracks freight")],
        steps=[
            PlanStep(id="s1", hypothesis_id="h1", description="rank gap per category"),
            PlanStep(id="s2", hypothesis_id="h1", description="correlate gap", depends_on=["s1"]),
            PlanStep(id="s3", hypothesis_id="h1", description="unrelated count"),
        ],
    )

    def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
        if sid(brief) == "s2":
            raise RuntimeError("blocked on its parent")  # never produces a finding
        return refuting_runner(set())(brief, ctx)

    h = Harness(("s1", "s2", "s3"), runner, tree=tree, policy=ReplanPolicy(max_step_attempts=1))
    state = h.state()
    h.fan.execute(state)

    def inner(_state: GraphState) -> NodeResult:
        h.plans.update_step(RUN, "s1", StepStatus.REJECTED, caveat="claimed 5 not in artifact")
        return NodeResult(verdict=Verdict.REPLAN)

    verify_of(h, inner)(state)
    decision = h.fan.replan_decision(state)
    assert decision is not None and decision.trigger.value == "finding_rejected"
    assert decision.affected_step_ids == ["s1", "s2"]
