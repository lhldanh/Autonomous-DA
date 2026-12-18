from __future__ import annotations

from typing import Any, cast

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.orchestrator import BudgetConfig, BudgetUsage, FindingRef, Verdict
from dataworker.planning import (
    BlockReason,
    HypothesisStatus,
    ReplanChoice,
    ReplanDecision,
    ReplanPolicy,
    ReplanTrigger,
    StepFailure,
    StepStatus,
    evaluate_replan,
    mark_hypothesis,
    mark_step,
    to_planner_input,
)
from dataworker.planning.replan import (
    SchemaNote,
    check_finding_rejected,
    check_hypothesis_refuted,
    check_schema_assumption_invalid,
    check_step_failed,
    count_replans,
    describe_reason,
    emit_replan_verdict,
    has_schema_tag,
)
from dataworker.repair import FailureClass, RepairOutcome
from tests.planning.helpers import small_tree

CFG = BudgetConfig(max_steps=40, max_tokens=100_000)
FRESH = BudgetUsage()


def failed_tree(attempts_runs: int = 2):
    t = small_tree()
    for i in range(attempts_runs):
        t = mark_step(t, "s1", StepStatus.RUNNING)
        t = mark_step(t, "s1", StepStatus.FAILED)
        if i < attempts_runs - 1:
            t = mark_step(t, "s1", StepStatus.PENDING)
    return t


def escalate(cls: FailureClass = FailureClass.UNKNOWN_REFERENCE) -> RepairOutcome:
    return RepairOutcome(
        status="escalate",
        reason="column does not exist",
        failure_class=cls,
        suggestions_for_replan=["Re-explore the schema."],
    )


# -- individual triggers --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("runs", "outcome", "fires"),
    [
        (2, escalate(), True),
        (3, escalate(FailureClass.POLICY), True),
        (1, escalate(), False),  # attempts left: retry the step, do not replan
        (2, escalate(FailureClass.SOURCE_UNAVAILABLE), False),  # a new plan cannot fix an outage
        (2, RepairOutcome(status="ok", sql="select 1"), False),
    ],
)
def test_step_failed_trigger(runs, outcome, fires):
    d = check_step_failed(failed_tree(runs), [StepFailure("s1", outcome)], max_step_attempts=2)
    assert (d is not None) is fires
    if d:
        assert d.trigger is ReplanTrigger.STEP_FAILED
        assert d.affected_step_ids == ["s1"]
        assert "unknown_reference" in d.reason or "policy" in d.reason
        assert d.keep_findings


def test_step_failed_requires_the_step_to_be_in_failed_status():
    t = small_tree()  # still pending
    assert check_step_failed(t, [StepFailure("s1", escalate())], 1) is None


@pytest.mark.parametrize(
    ("verdict", "fires"),
    [
        (Verdict.REPLAN, True),
        (Verdict.RETRY_EXECUTE, False),
        (Verdict.PASS, False),
        (None, False),
    ],
)
def test_finding_rejected_trigger(verdict, fires):
    d = check_finding_rejected(verdict, ["s2"], "totals do not reconcile")
    assert (d is not None) is fires
    if d:
        assert d.trigger is ReplanTrigger.FINDING_REJECTED
        assert d.affected_step_ids == ["s2"] and d.keep_findings is False
        assert d.reason == "totals do not reconcile"


def test_hypothesis_refuted_only_when_nothing_open_is_left():
    t = mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED)
    assert check_hypothesis_refuted(t) is None  # h2 is open with a pending step
    t = mark_step(t, "s3", StepStatus.SKIPPED)
    d = check_hypothesis_refuted(t)
    assert d is not None and d.trigger is ReplanTrigger.HYPOTHESIS_REFUTED
    assert d.affected_step_ids == ["s1", "s2"]
    assert "h1" in d.reason
    assert check_hypothesis_refuted(small_tree()) is None


def test_a_refutation_beside_an_answered_hypothesis_is_a_result_not_a_trigger():
    t = mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED)
    t = mark_step(t, "s3", StepStatus.RUNNING)
    t = mark_step(t, "s3", StepStatus.DONE)
    assert check_hypothesis_refuted(t) is None  # h2 is open but answered by its finished step
    assert evaluate(t).choice is ReplanChoice.CONTINUE


def test_every_hypothesis_refuted_and_nothing_unanswered_does_not_replan():
    t = mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED)
    t = mark_hypothesis(t, "h2", HypothesisStatus.REFUTED)
    assert check_hypothesis_refuted(t) is None
    assert evaluate(t).choice is ReplanChoice.CONTINUE


# -- evaluate: ordering and guards ----------------------------------------------------------
DEFAULT_POLICY = ReplanPolicy()


def evaluate(tree=None, *, usage=FRESH, replans_done=0, policy=DEFAULT_POLICY, **kw):
    return evaluate_replan(
        tree or small_tree(),
        policy=policy,
        budget_config=CFG,
        usage=usage,
        replans_done=replans_done,
        **kw,
    )


def test_no_trigger_means_continue():
    v = evaluate()
    assert v.choice is ReplanChoice.CONTINUE and v.decision is None


def test_trigger_priority_step_failure_first():
    v = evaluate(
        failed_tree(2),
        step_failures=[StepFailure("s1", escalate())],
        verdict=Verdict.REPLAN,
    )
    assert v.choice is ReplanChoice.REPLAN
    assert v.decision is not None and v.decision.trigger is ReplanTrigger.STEP_FAILED


def test_verifier_replan_and_refutation_trigger_a_replan():
    assert evaluate(verdict=Verdict.REPLAN).choice is ReplanChoice.REPLAN
    t = mark_step(
        mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED), "s3", StepStatus.SKIPPED
    )
    v = evaluate(t)
    assert v.decision is not None and v.decision.trigger is ReplanTrigger.HYPOTHESIS_REFUTED


@pytest.mark.parametrize(
    ("usage", "replans_done", "policy", "blocked"),
    [
        (FRESH, 0, ReplanPolicy(), None),
        (FRESH, 1, ReplanPolicy(), None),
        (FRESH, 2, ReplanPolicy(), BlockReason.REPLAN_LIMIT),
        (FRESH, 3, ReplanPolicy(), BlockReason.REPLAN_LIMIT),
        (FRESH, 1, ReplanPolicy(max_replans=1), BlockReason.REPLAN_LIMIT),
        (BudgetUsage(steps=36), 0, ReplanPolicy(), None),  # exactly min_remaining_steps left
        (BudgetUsage(steps=37), 0, ReplanPolicy(), BlockReason.LOW_STEP_BUDGET),
        (BudgetUsage(tokens=80_000), 0, ReplanPolicy(), None),  # exactly the threshold left
        (BudgetUsage(tokens=80_001), 0, ReplanPolicy(), BlockReason.LOW_TOKEN_BUDGET),
        (BudgetUsage(steps=37), 2, ReplanPolicy(), BlockReason.REPLAN_LIMIT),  # limit wins
    ],
)
def test_guards_route_to_partial(usage, replans_done, policy, blocked):
    v = evaluate(verdict=Verdict.REPLAN, usage=usage, replans_done=replans_done, policy=policy)
    assert v.blocked_by is blocked
    assert v.choice is (ReplanChoice.PARTIAL if blocked else ReplanChoice.REPLAN)
    assert v.decision is not None  # the trigger is still reported


def test_guards_do_not_fire_without_a_trigger():
    v = evaluate(usage=BudgetUsage(steps=39), replans_done=5)
    assert v.choice is ReplanChoice.CONTINUE and v.blocked_by is None


@pytest.mark.parametrize(("revisions", "expected"), [(0, 0), (1, 0), (2, 1), (4, 3)])
def test_count_replans(revisions, expected):
    assert count_replans(revisions) == expected


# -- adapter --------------------------------------------------------------------------------
def test_to_planner_input_carries_previous_plan_and_reason():
    prev = small_tree()
    d = ReplanDecision(
        trigger=ReplanTrigger.STEP_FAILED, reason="bad column", affected_step_ids=["s1"]
    )
    inp = to_planner_input(
        d,
        prev,
        objective="o",
        metrics_text="m",
        schema_slice="t(a)",
        findings=[FindingRef(id="f1", claim="c")],
    )
    assert inp.previous is prev and inp.rev == 2
    assert inp.replan_reason is not None
    assert "step_failed" in inp.replan_reason and "bad column" in inp.replan_reason
    assert "s1" in inp.replan_reason
    assert [f.id for f in inp.findings] == ["f1"]


def test_rejected_findings_are_dropped_from_the_planner_context():
    prev = small_tree()
    prev = mark_step(prev, "s1", StepStatus.RUNNING)
    prev = mark_step(prev, "s1", StepStatus.DONE, result_summary_id="f-bad")
    d = check_finding_rejected(Verdict.REPLAN, ["s1"], "wrong filter")
    assert d is not None
    inp = to_planner_input(
        d,
        prev,
        objective="o",
        findings=[FindingRef(id="f-bad", claim="x"), FindingRef(id="f-ok", claim="y")],
    )
    assert [f.id for f in inp.findings] == ["f-ok"]
    assert "do not rely on them" in (inp.replan_reason or "")


def test_events_are_emitted_once_and_never_raise():
    sink = InMemoryEventSink()
    d = check_finding_rejected(Verdict.REPLAN, ["s1"], "r")
    assert d is not None
    v = evaluate(verdict=Verdict.REPLAN)
    emit_replan_verdict(sink, "run", v, rev=1)
    emit_replan_verdict(sink, "run", v, rev=1)  # resumed node: deduplicated by key
    blocked = evaluate(verdict=Verdict.REPLAN, replans_done=9)
    emit_replan_verdict(sink, "run", blocked, rev=1)
    emit_replan_verdict(sink, "run", evaluate(), rev=1)  # CONTINUE: nothing
    emit_replan_verdict(None, "run", v, rev=1)
    kinds = [e.payload["kind"] for e in sink.list_events("run")]
    assert kinds == ["replan_triggered", "replan_blocked"]
    first = sink.list_events("run")[0].payload
    assert first["trigger"] == "finding_rejected" and first["from_rev"] == 1

    class Broken:
        def emit(self, *a, **k):
            raise RuntimeError("db down")

    emit_replan_verdict(cast(Any, Broken()), "run", v, rev=1)  # swallowed


# -- schema_assumption_invalid ---------------------------------------------------------------
def test_schema_tag_is_found_in_caveats_and_followups_case_insensitively():
    assert has_schema_tag(None, "orders.state renamed: Schema_Assumption_Invalid")
    assert not has_schema_tag(None, "sampling only", "check refunds")


def test_schema_assumption_invalid_trigger():
    assert check_schema_assumption_invalid([]) is None
    d = check_schema_assumption_invalid(
        [SchemaNote("f1", "s1", "orders.state is now orders.status"), SchemaNote("f2", "s1", "x")]
    )
    assert d is not None and d.trigger is ReplanTrigger.SCHEMA_ASSUMPTION_INVALID
    assert d.affected_step_ids == ["s1"] and "orders.status" in d.reason and d.keep_findings


def test_schema_trigger_is_evaluated_after_the_other_three():
    notes = [SchemaNote("f1", "s1", "renamed")]
    alone = evaluate_replan(
        small_tree(), budget_config=CFG, usage=FRESH, replans_done=0, schema_notes=notes
    )
    assert alone.choice is ReplanChoice.REPLAN and alone.decision is not None
    assert alone.decision.trigger is ReplanTrigger.SCHEMA_ASSUMPTION_INVALID
    both = evaluate_replan(
        small_tree(),
        budget_config=CFG,
        usage=FRESH,
        replans_done=0,
        verdict=Verdict.REPLAN,
        schema_notes=notes,
    )
    assert both.decision is not None and both.decision.trigger is ReplanTrigger.FINDING_REJECTED
    blocked = evaluate_replan(
        small_tree(), budget_config=CFG, usage=FRESH, replans_done=2, schema_notes=notes
    )
    assert blocked.choice is ReplanChoice.PARTIAL and blocked.blocked_by is BlockReason.REPLAN_LIMIT


def test_the_planner_is_told_the_refuted_hypotheses_are_settled_whatever_the_trigger():
    t = mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED)
    t = mark_step(t, "s1", StepStatus.RUNNING)
    t = mark_step(t, "s1", StepStatus.DONE, result_summary_id="f-111")
    d = ReplanDecision(
        trigger=ReplanTrigger.FINDING_REJECTED, reason="r1.s3: not reproduced", keep_findings=False
    )
    text = describe_reason(d, t)
    assert "Settled results" in text and "refuted h1" in text and "evidence f-111" in text
    assert "Do not plan steps to test them again" in text
    plain = describe_reason(d, small_tree())
    assert "Settled results" not in plain
