from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataworker.planning import (
    HypothesisStatus,
    IllegalTransition,
    PlanTree,
    StepStatus,
    UnknownStep,
    mark_hypothesis,
    mark_step,
    next_ready_steps,
    render_for_prompt,
)
from dataworker.planning.models import MAX_STEPS
from tests.planning.helpers import hyp, small_tree, step


def test_valid_tree_lookups():
    t = small_tree()
    assert t.step_ids == ["s1", "s2", "s3"]
    assert [s.id for s in t.steps_for("h1")] == ["s1", "s2"]
    with pytest.raises(UnknownStep):
        t.step("nope")


@pytest.mark.parametrize(
    ("hyps", "steps", "msg"),
    [
        ([hyp("h1"), hyp("h1")], [step("s1")], "duplicate hypothesis"),
        ([hyp("h1")], [step("s1"), step("s1")], "duplicate step"),
        ([hyp("h1")], [step("s1", "hX")], "unknown hypothesis"),
        ([hyp("h1")], [step("s1", deps=["zz"])], "unknown step"),
        ([hyp("h1")], [step("s1", deps=["s2"]), step("s2", deps=["s1"])], "cycle"),
        ([hyp("h1")], [step("s1", deps=["s1"])], "cycle"),
        ([hyp("h1", parent="h2"), hyp("h2", parent="h1")], [step("s1")], "cycle"),
        ([hyp("h1", parent="ghost")], [step("s1")], "unknown parent"),
        ([hyp("h1")], [step("s1"), step("s2", deps=["s1", "s1"])], "twice"),
    ],
)
def test_structure_validators(hyps, steps, msg):
    with pytest.raises(ValidationError, match=msg):
        PlanTree(hypotheses=hyps, steps=steps)


def test_size_and_text_caps():
    too_many = [step(f"s{i}") for i in range(MAX_STEPS + 1)]
    with pytest.raises(ValidationError):
        PlanTree(hypotheses=[hyp()], steps=too_many)
    with pytest.raises(ValidationError):
        PlanTree(hypotheses=[hyp()], steps=[step("s1", description="x" * 301)])
    with pytest.raises(ValidationError):
        hyp(confidence=1.5)
    with pytest.raises(ValidationError):
        step("bad id with spaces")
    with pytest.raises(ValidationError):
        PlanTree(hypotheses=[], steps=[step("s1")])


def test_next_ready_steps_respects_dependencies():
    t = small_tree()
    assert [s.id for s in next_ready_steps(t)] == ["s1", "s3"]
    t = mark_step(t, "s1", StepStatus.RUNNING)
    assert [s.id for s in next_ready_steps(t)] == ["s3"]  # running is not offered again
    t = mark_step(t, "s1", StepStatus.DONE)
    assert [s.id for s in next_ready_steps(t)] == ["s2", "s3"]


def test_failed_dependency_blocks_and_refuted_hypothesis_is_not_offered():
    t = mark_step(small_tree(), "s1", StepStatus.RUNNING)
    t = mark_step(t, "s1", StepStatus.FAILED)
    assert [s.id for s in next_ready_steps(t)] == ["s3"]
    t = mark_hypothesis(t, "h2", HypothesisStatus.REFUTED)
    assert next_ready_steps(t) == []


@pytest.mark.parametrize(
    ("path", "ok"),
    [
        ([StepStatus.RUNNING, StepStatus.DONE], True),
        ([StepStatus.RUNNING, StepStatus.DONE, StepStatus.REJECTED, StepStatus.PENDING], True),
        ([StepStatus.RUNNING, StepStatus.FAILED, StepStatus.PENDING, StepStatus.RUNNING], True),
        ([StepStatus.SKIPPED], True),
        ([StepStatus.DONE], False),  # must run first
        ([StepStatus.FAILED], False),
        ([StepStatus.RUNNING, StepStatus.DONE, StepStatus.RUNNING], False),
        ([StepStatus.SKIPPED, StepStatus.PENDING], False),  # skipped is terminal
        ([StepStatus.REJECTED], False),
    ],
)
def test_step_transitions(path, ok):
    t = small_tree()
    if ok:
        for status in path:
            t = mark_step(t, "s3", status)
    else:
        with pytest.raises(IllegalTransition):
            for status in path:
                t = mark_step(t, "s3", status)


def test_attempts_count_runs_and_same_status_is_idempotent():
    t = small_tree()
    t = mark_step(t, "s3", StepStatus.RUNNING)
    t = mark_step(t, "s3", StepStatus.RUNNING)  # a resumed node re-marks: still one attempt
    t = mark_step(t, "s3", StepStatus.FAILED, caveat="timeout")
    t = mark_step(t, "s3", StepStatus.PENDING)
    t = mark_step(t, "s3", StepStatus.RUNNING)
    s = t.step("s3")
    assert (s.attempts, s.caveat) == (2, "timeout")


def test_running_requires_done_dependencies():
    with pytest.raises(IllegalTransition, match="blocked"):
        mark_step(small_tree(), "s2", StepStatus.RUNNING)


def test_mark_step_sets_result_fields_and_does_not_mutate_input():
    t = small_tree()
    t2 = mark_step(t, "s3", StepStatus.RUNNING, assigned_to="inv-1")
    t2 = mark_step(
        t2, "s3", StepStatus.DONE, result_summary_id="f-9", artifact_ids=["a1", "a2"], caveat="n=3"
    )
    s = t2.step("s3")
    assert (s.result_summary_id, s.artifact_ids, s.caveat, s.assigned_to) == (
        "f-9",
        ["a1", "a2"],
        "n=3",
        "inv-1",
    )
    assert t.step("s3").status is StepStatus.PENDING


@pytest.mark.parametrize(
    ("src", "dst", "ok"),
    [
        (HypothesisStatus.OPEN, HypothesisStatus.REFUTED, True),
        (HypothesisStatus.OPEN, HypothesisStatus.SUPPORTED, True),
        (HypothesisStatus.REFUTED, HypothesisStatus.OPEN, True),
        (HypothesisStatus.REFUTED, HypothesisStatus.SUPPORTED, False),
        (HypothesisStatus.SUPPORTED, HypothesisStatus.INCONCLUSIVE, False),
    ],
)
def test_hypothesis_transitions(src, dst, ok):
    t = small_tree()
    if src is not HypothesisStatus.OPEN:
        t = mark_hypothesis(t, "h1", src)
    if ok:
        assert mark_hypothesis(t, "h1", dst, confidence=0.9).hypothesis("h1").status is dst
    else:
        with pytest.raises(IllegalTransition):
            mark_hypothesis(t, "h1", dst)


def test_render_is_compact_and_never_includes_raw_results():
    t = small_tree()
    t = mark_step(t, "s3", StepStatus.RUNNING)
    t = mark_step(
        t,
        "s3",
        StepStatus.DONE,
        result_summary_id="finding-1",
        artifact_ids=["art-secret-id"],
        caveat="small sample",
    )
    out = render_for_prompt(t)
    assert "H h1 [open conf=0.60]" in out
    assert "S s3 [done]" in out
    assert "caveat: small sample" in out
    assert "after s1" in out
    assert "art-secret-id" not in out  # artifact ids are not shown at all


@pytest.mark.parametrize("budget", [40, 120, 300, 600, 5000])
def test_render_respects_budget(budget):
    hyps = [hyp(f"h{i}") for i in range(3)]
    steps = [step(f"s{i}", f"h{i % 3}", expected_evidence="e" * 200) for i in range(30)]
    t = PlanTree(hypotheses=hyps, steps=steps)
    out = render_for_prompt(t, budget)
    assert len(out) <= budget
    if budget < 600:
        assert "omitted" in out
