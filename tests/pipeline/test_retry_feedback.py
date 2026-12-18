"""A rejected step is retried or replanned WITH the reason, and an identical failing query is not
run again (b18_4 / b17_3: three rounds spent on the same defect)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from dataworker.agents import AgentBudget
from dataworker.agents.brief import InvestigatorBrief
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.pipeline.config import PipelineConfig
from dataworker.pipeline.fanout_wiring import BriefAssembler
from dataworker.pipeline.retry_feedback import RetryFeedback, sql_hash
from dataworker.planning import PlanStep, PlanTree, StepStatus
from dataworker.planning.models import Hypothesis
from dataworker.planning.replan import dependents_of

SQL = "SELECT corr(a, b) FROM t"


def test_the_sql_hash_ignores_case_whitespace_and_a_trailing_semicolon() -> None:
    assert sql_hash("select  1\nfrom t;") == sql_hash("SELECT 1 FROM t")
    assert sql_hash("SELECT 1 FROM t") != sql_hash("SELECT 2 FROM t")


def test_a_repeated_rejected_query_is_detected_per_step() -> None:
    fb = RetryFeedback()
    assert fb.record("r1.s2", "Correlate the gap with freight", "negative corr", [SQL]) is False
    assert fb.record("r1.s2", "Correlate the gap with freight", "negative corr", [SQL]) is True
    # another query for the step, or the same one for another step, is not a repeat
    assert fb.record("r1.s2", "Correlate the gap with freight", "x", ["SELECT 2"]) is False
    assert fb.record("r1.s3", "Something else", "x", [SQL]) is False
    assert fb.record("r1.s4", "No sql known", "x", []) is False  # nothing to compare


def test_lines_for_a_retried_step_carry_the_reason_and_the_rejected_query() -> None:
    fb = RetryFeedback()
    fb.record("r1.s2", "Correlate the rank gap with freight", "claimed 5 not in artifact", [SQL])
    lines = fb.lines_for("r1.s2", "Correlate the rank gap with freight")
    assert any("claimed 5 not in artifact" in x for x in lines)
    assert any(SQL in x for x in lines) and all(len(x) <= 200 for x in lines)
    assert fb.lines_for("r1.s9", "Count orders by month") == []


def test_a_replanned_step_gets_the_reason_through_its_description() -> None:
    fb = RetryFeedback()
    fb.record(
        "r3.s1", "Compare mean order value by payment type with Welch ANOVA", "no test", [SQL]
    )
    same = fb.lines_for("r4.s1", "Compare mean order value by payment type using Welch ANOVA")
    assert any("no test" in x for x in same)
    assert fb.lines_for("r4.s2", "List the ten largest sellers by revenue") == []


def _step(sid: str, deps: list[str] | None = None, status=StepStatus.PENDING) -> PlanStep:
    return PlanStep(
        id=sid,
        hypothesis_id="r1.h1",
        description=f"step {sid}",
        depends_on=deps or [],
        status=status,
    )


def test_dependents_of_a_rejected_step_are_replanned_with_it() -> None:
    tree = PlanTree(
        rev=1,
        hypotheses=[Hypothesis(id="r1.h1", statement="h")],
        steps=[
            _step("r1.s1", status=StepStatus.REJECTED),
            _step("r1.s2", ["r1.s1"]),
            _step("r1.s3", ["r1.s2"]),
            _step("r1.s4"),
            _step("r1.s5", ["r1.s1"], status=StepStatus.DONE),
        ],
    )
    assert dependents_of(tree, ["r1.s1"]) == ["r1.s1", "r1.s2", "r1.s3"]


def test_the_brief_of_a_retried_step_names_the_rejection() -> None:
    fb = RetryFeedback()
    fb.record("r1.s2", "Correlate the rank gap with freight", "claimed 5 not in artifact", [SQL])
    parts = SimpleNamespace(
        run_id="r",
        ledger=InMemoryFindingsLedger(),
        semantic=None,
        linker=None,
        memory=None,
        memory_workspace_id=None,
        retry_feedback=fb,
    )
    step = _step("r1.s2").model_copy(update={"description": "Correlate the rank gap with freight"})
    tree = PlanTree(rev=1, hypotheses=[Hypothesis(id="r1.h1", statement="h")], steps=[step])
    brief = BriefAssembler(parts, PipelineConfig())(  # type: ignore[arg-type]
        step, tree, "objective", AgentBudget(max_steps=5, max_tokens=1000)
    )
    assert isinstance(brief, InvestigatorBrief)
    assert any("claimed 5 not in artifact" in c for c in brief.constraints)
    assert len(brief.constraints) <= 10


def _fake_nodes(sqls: dict[str, str]):
    from dataworker.investigator.ledger import Finding

    ledger = InMemoryFindingsLedger()
    for fid, art in (("f-1", "a1"), ("f-2", "a2")):
        ledger.add(
            Finding(
                id=fid,
                run_id="r",
                claim="c",
                evidence_artifact_ids=[art],
                confidence="medium",
                agent="inv",
                phase="execute",
            )
        )
    store = SimpleNamespace(read_provenance=lambda aid: SimpleNamespace(normalized_sql=sqls[aid]))
    parts = SimpleNamespace(run_id="r", ledger=ledger, store=store, retry_feedback=RetryFeedback())
    return SimpleNamespace(p=parts)


def test_verify_flags_a_retry_that_reran_the_rejected_query() -> None:
    from dataworker.pipeline.nodes import PipelineNodes

    fake = _fake_nodes({"a1": SQL, "a2": SQL.upper()})
    step = _step("r1.s2")
    tree = PlanTree(rev=1, hypotheses=[Hypothesis(id="r1.h1", statement="h")], steps=[step])
    first = PipelineNodes._record_rejections(
        cast(Any, fake), {"r1.s2": "numeric_sanity: negative"}, {"r1.s2": ["f-1"]}, tree
    )
    assert first == set()
    again = PipelineNodes._record_rejections(
        cast(Any, fake), {"r1.s2": "numeric_sanity: negative"}, {"r1.s2": ["f-2"]}, tree
    )
    assert again == {"r1.s2"}  # same statement up to case: the retry changed nothing


def test_the_report_does_not_call_a_retried_rejected_step_not_executed() -> None:
    from dataworker.pipeline.report import step_caveats

    rejected = _step("r1.s2").model_copy(
        update={
            "attempts": 3,
            "caveat": "the first result was rejected by verification (negative corr); re-run",
        }
    )
    waiting = _step("r1.s3", ["r1.s2"])
    never = _step("r1.s4")
    tree = PlanTree(
        rev=1,
        hypotheses=[Hypothesis(id="r1.h1", statement="h")],
        steps=[rejected, waiting, never],
    )
    notes = step_caveats(tree, [], [])
    assert "was not executed" not in notes[0] and "rejected by verification" in notes[0]
    assert "3" in notes[0]
    assert "r1.s2" in notes[1] and "was not executed" in notes[1]  # names the blocking parent
    assert notes[2].endswith("was not executed.")
