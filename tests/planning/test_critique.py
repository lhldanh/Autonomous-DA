"""Plan self-critique: each deterministic check (positive and negative), the critic's reply
parsing, the critique rounds, and the replan budget."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.planning import (
    InMemoryPlanRepository,
    Planner,
    PlanStep,
    PlanTree,
    ReplanTrigger,
)
from dataworker.planning.critique import (
    CriticError,
    CritiqueIssue,
    CritiqueReport,
    CritiqueVerdict,
    IssueKind,
    LlmPlanCritic,
    PlanCritiquer,
    Severity,
    check_coverage,
    check_criteria,
    check_dependencies,
    check_duplicates,
    check_fan_in,
    check_refutation,
    critic_messages,
    critique_decision,
    critique_plan,
    deterministic_checks,
    jaccard,
    parse_critic_reply,
    tokens_of,
)
from dataworker.planning.replan import count_replans, to_planner_input
from dataworker.planning.repository import RevisionInfo
from tests.planning.helpers import draft_json, hyp, small_tree, step
from tests.planning.test_planner import model

RUN = "run_crit"
GOOD = "monthly revenue drops by more than ten percent after March"


def kinds(issues: list[CritiqueIssue]) -> set[IssueKind]:
    return {i.kind for i in issues}


def raw_tree(hyps: list[Any], steps: list[Any]) -> PlanTree:
    """A tree that skips validation, to model the plans the validator would have rejected."""
    return PlanTree.model_construct(rev=1, hypotheses=hyps, steps=steps)


def sound_tree() -> PlanTree:
    return PlanTree(
        hypotheses=[
            hyp("h1").model_copy(
                update={"statement": "Revenue fell because delivered orders fell"}
            ),
            hyp("h2").model_copy(update={"statement": "Average basket size shrank in spring"}),
        ],
        steps=[
            step(
                "s1",
                "h1",
                description="Count delivered orders per month",
                expected_evidence="a fall of delivered orders per month after March, else refuted",
            ),
            step(
                "s2",
                "h2",
                description="Average amount per order by month",
                expected_evidence="average amount drops after March; no drop refutes h2",
            ),
        ],
    )


# -- coverage -------------------------------------------------------------------------------
def test_uncovered_hypothesis_is_flagged() -> None:
    tree = raw_tree([hyp("h1"), hyp("h2")], [step("s1", "h1")])
    got = check_coverage(tree)
    assert [(i.kind, i.ref, i.severity) for i in got] == [
        (IssueKind.EVIDENCE_UNCOVERED, "h2", Severity.HIGH)
    ]


def test_every_hypothesis_with_a_step_is_covered() -> None:
    assert check_coverage(small_tree()) == []


def test_a_parent_hypothesis_is_covered_by_its_refinement() -> None:
    tree = PlanTree(hypotheses=[hyp("h1"), hyp("h2", parent="h1")], steps=[step("s1", "h2")])
    assert check_coverage(tree) == []


def test_step_of_an_unknown_hypothesis_is_an_orphan() -> None:
    tree = raw_tree([hyp("h1")], [step("s1", "h1"), step("s2", "hX")])
    got = check_coverage(tree)
    assert [(i.kind, i.ref) for i in got] == [(IssueKind.ORPHAN_STEP, "s2")]


def test_plan_that_ignores_the_objective_is_flagged_and_one_that_uses_it_is_not() -> None:
    tree = sound_tree()
    off = check_coverage(tree, "Compare warehouse shipping latency across regions quarterly")
    assert kinds(off) == {IssueKind.OBJECTIVE_UNCOVERED}
    assert check_coverage(tree, "Why did revenue fall after March?") == []
    assert check_coverage(tree, "too short") == []  # too little to judge


# -- duplicates -----------------------------------------------------------------------------
def test_near_duplicate_steps_and_hypotheses_are_flagged() -> None:
    tree = PlanTree(
        hypotheses=[
            hyp("h1").model_copy(update={"statement": "Late deliveries drove churn this year"}),
            hyp("h2").model_copy(update={"statement": "Late deliveries drove churn this year!"}),
        ],
        steps=[
            step("s1", "h1", description="Count orders per status by month"),
            step("s2", "h2", description="count orders per status, by month"),
        ],
    )
    got = check_duplicates(tree)
    assert kinds(got) == {IssueKind.DUPLICATE_HYPOTHESIS, IssueKind.DUPLICATE_STEP}
    assert {i.ref for i in got} == {"h1~h2", "s1~s2"}


def test_different_steps_are_not_duplicates() -> None:
    assert check_duplicates(sound_tree()) == []
    a, b = tokens_of("count orders per month"), tokens_of("average basket value by region")
    assert jaccard(a, b) < 0.8
    assert jaccard(a, a) == 1.0


def test_duplicate_threshold_is_respected() -> None:
    tree = PlanTree(
        hypotheses=[hyp("h1"), hyp("h2")],
        steps=[
            step("s1", "h1", description="count delivered orders per month in 2017"),
            step("s2", "h2", description="count delivered orders per month in 2018"),
        ],
    )
    assert check_duplicates(tree, 0.9) == []
    assert kinds(check_duplicates(tree, 0.5)) == {IssueKind.DUPLICATE_STEP}


# -- dependencies ---------------------------------------------------------------------------
def test_dependency_cycle_is_flagged() -> None:
    tree = raw_tree(
        [hyp("h1")],
        [step("s1", "h1", deps=["s2"]), step("s2", "h1", deps=["s1"]), step("s3", "h1")],
    )
    got = check_dependencies(tree)
    assert [i.kind for i in got] == [IssueKind.DEPENDENCY_CYCLE]
    assert "s1" in got[0].ref and "s3" not in got[0].ref


def test_dependency_on_a_missing_step_is_flagged() -> None:
    tree = raw_tree([hyp("h1")], [step("s1", "h1", deps=["ghost"])])
    got = check_dependencies(tree)
    assert [(i.kind, i.ref) for i in got] == [(IssueKind.MISSING_DEPENDENCY, "s1")]


def test_a_clean_dag_has_no_dependency_issue() -> None:
    assert check_dependencies(small_tree()) == []


# -- success criteria -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        (None, IssueKind.NO_SUCCESS_CRITERION),
        ("   ", IssueKind.NO_SUCCESS_CRITERION),
        ("some insight", IssueKind.UNTESTABLE_CRITERION),
        ("understand the general picture of orders", IssueKind.UNTESTABLE_CRITERION),
        ("ok", IssueKind.UNTESTABLE_CRITERION),
        (GOOD, None),
    ],
)
def test_success_criterion(evidence: str | None, expected: IssueKind | None) -> None:
    tree = PlanTree(hypotheses=[hyp("h1")], steps=[step("s1", "h1", expected_evidence=evidence)])
    got = check_criteria(tree)
    assert [i.kind for i in got] == ([expected] if expected else [])


# -- fan-in ---------------------------------------------------------------------------------
def test_fan_in_beyond_the_wave_is_flagged() -> None:
    steps = [step(f"s{i}", "h1") for i in range(1, 5)] + [
        step("s5", "h1", deps=["s1", "s2", "s3", "s4"])
    ]
    tree = PlanTree(hypotheses=[hyp("h1")], steps=steps)
    got = check_fan_in(tree, max_fan_in=3)
    assert [(i.kind, i.ref) for i in got] == [(IssueKind.FAN_IN_OVER_BUDGET, "s5")]
    assert check_fan_in(tree, max_fan_in=4) == []


# -- refutation -----------------------------------------------------------------------------
def test_hypothesis_without_a_refutation_condition_is_flagged_as_advice() -> None:
    tree = PlanTree(
        hypotheses=[hyp("h1"), hyp("h2")],
        steps=[
            step("s1", "h1", expected_evidence="share of late orders is above ten percent"),
            step("s2", "h2", expected_evidence="share is flat, which would refute the claim"),
        ],
    )
    got = check_refutation(tree)
    assert [(i.kind, i.ref, i.severity) for i in got] == [
        (IssueKind.NO_REFUTATION, "h1", Severity.LOW)
    ]


def test_refutation_may_live_in_the_statement() -> None:
    tree = PlanTree(
        hypotheses=[
            hyp("h1").model_copy(update={"statement": "Churn rose; no change would refute it"})
        ],
        steps=[step("s1", "h1", expected_evidence="monthly churn rate")],
    )
    assert check_refutation(tree) == []


# -- the combined pass ----------------------------------------------------------------------
def test_sound_plan_is_ok_and_advisory_issues_alone_do_not_revise() -> None:
    report = critique_plan(sound_tree(), "Why did revenue fall after March?")
    assert report.issues == [] and report.verdict is CritiqueVerdict.OK
    assert report.critic == "skipped"
    advisory = PlanTree(hypotheses=[hyp("h1")], steps=[step("s1", "h1", expected_evidence=GOOD)])
    rep = critique_plan(advisory, "")
    assert kinds(rep.issues) == {IssueKind.NO_REFUTATION}
    assert rep.verdict is CritiqueVerdict.OK


def test_issues_are_sorted_most_severe_first_and_the_verdict_revises() -> None:
    tree = raw_tree([hyp("h1"), hyp("h2")], [step("s1", "h1")])
    issues = deterministic_checks(tree)
    ranks = [list(Severity).index(i.severity) for i in issues]
    assert ranks == sorted(ranks) and issues[0].kind is IssueKind.EVIDENCE_UNCOVERED
    assert critique_plan(tree, "").verdict is CritiqueVerdict.REVISE


# -- the critic -----------------------------------------------------------------------------
class FakeCritic(LlmPlanCritic):
    def __init__(self, reply: str | Exception) -> None:
        self.reply, self.seen = reply, []  # type: ignore[assignment]

    def critique(self, objective, tree, schema_summary=""):  # type: ignore[override]
        self.seen.append((objective, tree.rev, schema_summary))
        if isinstance(self.reply, Exception):
            raise self.reply
        issues, verdict = parse_critic_reply(self.reply)
        return issues, verdict, 7


def reply(verdict: str, *issues: dict[str, Any]) -> str:
    return json.dumps({"issues": list(issues), "verdict": verdict})


def test_critic_reply_is_parsed_and_unknown_values_are_tolerated() -> None:
    text = reply(
        "revise",
        {"kind": "duplicate_step", "ref": "s1~s2", "severity": "high", "suggestion": "merge"},
        {"kind": "weird", "ref": "s3", "severity": "huge", "suggestion": "fix"},
        {"nonsense": 1},
    )
    issues, verdict = parse_critic_reply(f"```json\n{text}\n```")
    assert verdict is CritiqueVerdict.REVISE
    assert [(i.kind, i.severity) for i in issues] == [
        (IssueKind.DUPLICATE_STEP, Severity.HIGH),
        (IssueKind.OTHER, Severity.MEDIUM),
    ]


@pytest.mark.parametrize(
    "bad", ["no json", '{"issues": 3, "verdict": "ok"}', '{"issues": []}', "[1]"]
)
def test_unusable_critic_replies_raise(bad: str) -> None:
    with pytest.raises(CriticError):
        parse_critic_reply(bad)


def test_critic_context_holds_only_objective_plan_and_schema() -> None:
    tree = small_tree()
    msgs = critic_messages("why did revenue fall?", tree, "orders(order_id, amount)")
    user = str(msgs[1].content)
    assert len(msgs) == 2
    assert "<objective>" in user and "<plan>" in user and "<schema_summary>" in user
    assert "<findings>" not in user and "<metric" not in user and "memory" not in user.lower()
    assert "orders(order_id, amount)" in user and "S s1" in user


def test_llm_critic_calls_the_model_once_and_counts_tokens() -> None:
    m = model(reply("ok"))
    issues, verdict, tokens = LlmPlanCritic(m).critique("obj", small_tree(), "orders(a)")
    assert (issues, verdict) == ([], CritiqueVerdict.OK) and tokens > 0
    assert len(m.prompts) == 1


def test_critic_revise_merges_with_deterministic_issues() -> None:
    critic = FakeCritic(
        reply(
            "revise",
            {"kind": "other", "ref": "s1", "severity": "low", "suggestion": "use the orders table"},
        )
    )
    rep = critique_plan(sound_tree(), "Why did revenue fall after March?", critic=critic)
    assert rep.critic == "ok" and rep.verdict is CritiqueVerdict.REVISE
    assert [i.ref for i in rep.issues] == ["s1"] and rep.tokens == 7
    assert critic.seen[0][0].startswith("Why did revenue")


def test_critic_failure_keeps_the_deterministic_result() -> None:
    rep = critique_plan(sound_tree(), "", critic=FakeCritic(RuntimeError("provider down")))
    assert rep.critic == "error" and "provider down" in (rep.error or "")
    assert rep.verdict is CritiqueVerdict.OK


def test_cancellation_is_not_swallowed() -> None:
    from dataworker.events import RunCancelled

    with pytest.raises(RunCancelled):
        critique_plan(sound_tree(), "", critic=FakeCritic(RunCancelled(RUN)))


# -- decision and planner input -------------------------------------------------------------
def test_decision_names_the_steps_and_the_planner_input_carries_the_issues() -> None:
    tree = small_tree()
    report = CritiqueReport(
        [CritiqueIssue(IssueKind.DUPLICATE_STEP, "s1~s3", Severity.MEDIUM, "keep one")],
        CritiqueVerdict.REVISE,
    )
    d = critique_decision(report, tree)
    assert d.trigger is ReplanTrigger.PLAN_CRITIQUE and d.affected_step_ids == ["s1", "s3"]
    inp = to_planner_input(d, tree, objective="o")
    assert inp.replan_reason is not None
    assert inp.replan_reason.startswith("Trigger: plan_critique.")
    assert "Nothing has run yet" in inp.replan_reason


# -- rounds ---------------------------------------------------------------------------------
def duplicate_plan(n_steps: int = 2) -> str:
    """A plan whose steps repeat each other (a medium issue: revise)."""
    body = {
        "hypotheses": [{"id": "h1", "statement": "Revenue fell because orders fell"}],
        "steps": [
            {
                "id": f"s{i}",
                "hypothesis_id": "h1",
                "description": "count delivered orders per month",
                "expected_evidence": GOOD,
            }
            for i in range(1, n_steps + 1)
        ],
    }
    return json.dumps(body)


def good_plan() -> str:
    body = {
        "hypotheses": [{"id": "h1", "statement": "Revenue fell because orders fell"}],
        "steps": [
            {
                "id": "s1",
                "hypothesis_id": "h1",
                "description": "count delivered orders per month",
                "expected_evidence": GOOD,
            },
            {
                "id": "s2",
                "hypothesis_id": "h1",
                "description": "average basket value by region",
                "expected_evidence": GOOD,
            },
        ],
    }
    return json.dumps(body)


def first_tree(repo: InMemoryPlanRepository, planner_reply: str) -> PlanTree:
    tree = Planner(model(planner_reply)).plan(_inp()).tree
    repo.save_revision(RUN, tree, reason=None, prompt_version="t")
    return tree


def _inp():
    from dataworker.planning import PlannerInput

    return PlannerInput(objective="why did revenue fall?")


def run_rounds(rounds: int, replies: list[str], critic=None):
    repo, sink = InMemoryPlanRepository(), InMemoryEventSink()
    tree = first_tree(repo, duplicate_plan())
    m = model(*replies)
    crit = PlanCritiquer(Planner(m), repo, RUN, rounds=rounds, critic=critic, sink=sink)
    out = crit.run(tree, "why did revenue fall?")
    return out, repo, sink, m


def critique_events(sink: InMemoryEventSink) -> list[dict[str, Any]]:
    return [e.payload for e in sink.list_events(RUN) if e.payload.get("kind") == "plan_critique"]


def test_a_revise_round_saves_a_new_revision_and_logs_like_a_replan() -> None:
    out, repo, sink, m = run_rounds(1, [good_plan()])
    assert out.revisions == 1 and out.tree.rev == 2
    assert repo.get_current(RUN) is not None and repo.get_current(RUN).rev == 2  # type: ignore[union-attr]
    info = repo.list_revisions(RUN)
    assert [r.rev for r in info] == [1, 2]
    assert info[1].reason is not None and info[1].reason.startswith("Trigger: plan_critique.")
    assert "duplicate_step" in info[1].reason  # the issues went to the planner
    assert "duplicate_step" in str(m.prompts[0][1].content)
    events = [e.payload for e in sink.list_events(RUN)]
    trig = [p for p in events if p.get("kind") == "replan_triggered"]
    assert [p["trigger"] for p in trig] == ["plan_critique"]
    saved = [p for p in events if p.get("kind") == "plan_saved"]
    assert saved[-1]["rev"] == 2 and saved[-1]["replan"]["trigger"] == "plan_critique"
    ev = critique_events(sink)
    assert len(ev) == 1 and ev[0]["round"] == 1 and ev[0]["verdict"] == "revise"
    assert ev[0]["rev"] == 1 and ev[0]["by_kind"]["duplicate_step"] == 1
    assert ev[0]["issues"][0]["kind"] == "duplicate_step"


def test_ok_plan_makes_no_revision() -> None:
    repo, sink = InMemoryPlanRepository(), InMemoryEventSink()
    tree = first_tree(repo, good_plan())
    m = model()
    out = PlanCritiquer(Planner(m), repo, RUN, rounds=2, sink=sink).run(
        tree, "why did revenue fall?"
    )
    assert out.revisions == 0 and out.rounds_run == 1 and out.tree.rev == 1
    assert len(repo.list_revisions(RUN)) == 1 and not m.prompts
    assert [e["verdict"] for e in critique_events(sink)] == ["ok"]


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_rounds_cap_holds_when_the_planner_keeps_producing_bad_plans(rounds: int) -> None:
    out, repo, sink, m = run_rounds(rounds, [duplicate_plan()] * 5)
    assert out.rounds_run == rounds and out.revisions == rounds
    assert len(m.prompts) == rounds  # one planner call per round, no more
    assert len(repo.list_revisions(RUN)) == 1 + rounds
    assert len(critique_events(sink)) == rounds
    assert out.tree.rev == 1 + rounds  # proceeds with the latest plan


def test_second_round_stops_when_the_revised_plan_is_ok() -> None:
    out, _repo, sink, _ = run_rounds(3, [good_plan()])
    assert out.revisions == 1 and out.rounds_run == 2
    assert [e["verdict"] for e in critique_events(sink)] == ["revise", "ok"]


def test_critic_error_does_not_block_and_the_deterministic_pass_still_revises() -> None:
    out, _, sink, _ = run_rounds(1, [good_plan()], critic=FakeCritic(RuntimeError("boom")))
    assert out.revisions == 1
    ev = critique_events(sink)[0]
    assert ev["critic"] == "error" and "boom" in ev["critic_error"]


def test_a_planner_that_cannot_revise_keeps_the_current_plan() -> None:
    out, repo, sink, _ = run_rounds(2, ["nope", "still nope"])
    assert out.revisions == 0 and out.tree.rev == 1 and out.rounds_run == 1
    assert len(repo.list_revisions(RUN)) == 1
    assert [e["verdict"] for e in critique_events(sink)] == ["revise", "revise_failed"]


def test_events_failures_never_break_the_stage() -> None:
    class Broken(InMemoryEventSink):
        def emit(self, *a: Any, **k: Any):
            raise RuntimeError("sink down")

    repo = InMemoryPlanRepository()
    tree = first_tree(repo, duplicate_plan())
    crit = PlanCritiquer(Planner(model(good_plan())), repo, RUN, sink=Broken())
    assert crit.run(tree, "why?").revisions == 1


# -- the replan budget ----------------------------------------------------------------------
def info(rev: int, reason: str | None) -> RevisionInfo:
    return RevisionInfo(rev=rev, reason=reason, prompt_version="t", superseded=True)


def test_critique_revisions_do_not_consume_the_replan_budget() -> None:
    crit = "Trigger: plan_critique. plan self-critique found problems"
    revs = [info(1, None), info(2, crit), info(3, crit)]
    assert count_replans(revs) == 0
    assert count_replans([*revs, info(4, "Trigger: step_failed. boom")]) == 1
    assert count_replans([info(1, None)]) == 0 and count_replans([]) == 0


def test_count_replans_still_accepts_a_plain_count() -> None:
    assert [count_replans(n) for n in (0, 1, 2, 4)] == [0, 0, 1, 3]


def test_critique_revision_is_a_valid_plan_step_chain() -> None:
    out, *_ = run_rounds(1, [good_plan()])
    assert all(isinstance(s, PlanStep) for s in out.tree.steps)
    assert not set(out.tree.step_ids) & {"r1.s1", "r1.s2"}  # ids are namespaced by revision


def test_draft_json_helper_plans_are_not_flagged_as_cycles() -> None:
    tree = Planner(model(draft_json(3))).plan(_inp()).tree
    assert check_dependencies(tree) == []


# -- model step and known findings --------------------------------------------------------------
MODEL_OBJ = (
    "Fit a simple model that predicts whether an order gets review score 1 or 2 from delay, "
    "freight, price, items; report which factors matter most"
)


def test_model_requested_without_a_model_step_is_flagged_high() -> None:
    from dataworker.planning.critique import check_model_step

    tree = sound_tree()  # SQL counts only
    [issue] = check_model_step(tree, MODEL_OBJ)
    assert issue.kind is IssueKind.MODEL_REQUESTED_BUT_NO_MODEL_STEP
    assert issue.severity is Severity.HIGH and "logistic_regression" in issue.suggestion
    assert critique_plan(tree, MODEL_OBJ).verdict is CritiqueVerdict.REVISE


@pytest.mark.parametrize(
    "objective",
    [
        "Why did revenue fall after March?",
        "What drives order cancellations?",
        "Average review score by state",
        "Do late deliveries lower customer review scores? Quantify the effect and check whether "
        "it differs by product category.",
    ],
)
def test_model_check_ignores_objectives_that_ask_for_no_model(objective: str) -> None:
    from dataworker.planning.critique import check_model_step

    assert check_model_step(sound_tree(), objective) == []


def test_model_check_passes_when_a_step_names_a_model() -> None:
    from dataworker.planning.critique import check_model_step

    tree = sound_tree().model_copy(
        update={
            "steps": [
                *sound_tree().steps,
                step("s3", "h2", description="Fit logistic_regression of low review on delay"),
            ]
        }
    )
    assert check_model_step(tree, MODEL_OBJ) == []


def _hyp_tree(statement: str) -> PlanTree:
    return PlanTree(
        rev=2,
        hypotheses=[hyp("r2.h1").model_copy(update={"statement": statement})],
        steps=[step("r2.s1", "r2.h1")],
    )


def test_hypothesis_repeating_a_recorded_finding_is_flagged() -> None:
    from dataworker.orchestrator.state import FindingRef
    from dataworker.planning.critique import check_known_findings

    found = [FindingRef(id="f-1", claim="Supported: cancellation rates vary across categories")]
    [issue] = check_known_findings(
        _hyp_tree("Cancellation rates differ by product category"), found
    )
    assert issue.kind is IssueKind.DUPLICATE_HYPOTHESIS and issue.ref == "r2.h1~f-1"
    assert "f-1" in issue.suggestion


def test_new_topic_and_inconclusive_findings_are_not_flagged() -> None:
    from dataworker.orchestrator.state import FindingRef
    from dataworker.planning.critique import check_known_findings

    found = [FindingRef(id="f-1", claim="Supported: cancellation rates vary across categories")]
    assert check_known_findings(_hyp_tree("Seller state explains late deliveries"), found) == []
    weak = [FindingRef(id="f-2", claim="Inconclusive: cancellation rates vary across categories")]
    assert check_known_findings(_hyp_tree("Cancellation rates differ by category"), weak) == []


def test_replan_duplicates_include_hypotheses_of_the_same_round() -> None:
    from dataworker.planning.critique import replan_duplicates

    tree = PlanTree(
        rev=2,
        hypotheses=[
            hyp("r2.h1").model_copy(update={"statement": "Freight price drives low review score"}),
            hyp("r2.h2").model_copy(update={"statement": "Freight price drives low review score"}),
        ],
        steps=[step("r2.s1", "r2.h1"), step("r2.s2", "r2.h2")],
    )
    assert [i.ref for i in replan_duplicates(tree, [])] == ["r2.h1~r2.h2"]


def test_llm_critic_prompt_does_not_push_for_causal_designs_or_models() -> None:
    from dataworker.planning.critique import critic_messages

    system = str(critic_messages("o", sound_tree(), "orders(order_id)")[0].content)
    assert "Do not ask for a causal design" in system and "quantify" in system
    assert "never report one as missing" in system
