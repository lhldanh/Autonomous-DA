"""One contract, two repositories (memory always; Postgres via the `integration` mark)."""

from __future__ import annotations

import pytest

from dataworker.planning import (
    HypothesisStatus,
    IllegalTransition,
    PlanRevisionConflict,
    StepStatus,
    UnknownHypothesis,
    UnknownStep,
)
from tests.planning.helpers import small_tree


def test_empty_run(backend):
    repo, new_run = backend
    rid = new_run()
    assert repo.get_current(rid) is None
    assert repo.get_revision(rid, 1) is None
    assert repo.list_revisions(rid) == []


def test_save_and_roundtrip_preserves_everything(backend):
    repo, new_run = backend
    rid = new_run()
    tree = small_tree()
    repo.save_revision(rid, tree, reason=None, prompt_version="plan-v1")
    assert repo.get_current(rid) == tree
    assert repo.get_revision(rid, 1) == tree
    [info] = repo.list_revisions(rid)
    assert (info.rev, info.prompt_version, info.superseded) == (1, "plan-v1", False)


def test_update_step_applies_the_shared_rules(backend):
    repo, new_run = backend
    rid = new_run()
    repo.save_revision(rid, small_tree())
    s = repo.update_step(rid, "s1", StepStatus.RUNNING, assigned_to="inv-1")
    assert (s.status, s.attempts, s.assigned_to) == (StepStatus.RUNNING, 1, "inv-1")
    s = repo.update_step(
        rid,
        "s1",
        StepStatus.DONE,
        result_summary_id="f-1",
        artifact_ids=["a1", "a2"],
        caveat="partial month",
    )
    assert (s.result_summary_id, s.artifact_ids, s.caveat) == ("f-1", ["a1", "a2"], "partial month")
    cur = repo.get_current(rid)
    assert cur is not None and cur.step("s1") == s
    assert cur.step("s2").status is StepStatus.PENDING


def test_a_pending_step_can_be_cancelled_and_stays_cancelled(backend):
    repo, new_run = backend
    rid = new_run()
    tree = small_tree()
    repo.save_revision(rid, tree)
    first = tree.steps[0].id
    repo.update_step(rid, first, StepStatus.CANCELLED, caveat="not needed")
    current = repo.get_current(rid)
    assert current is not None
    assert current.step(first).status is StepStatus.CANCELLED
    assert current.step(first).caveat == "not needed"
    for status in (StepStatus.PENDING, StepStatus.RUNNING, StepStatus.DONE):
        with pytest.raises(IllegalTransition):
            repo.update_step(rid, first, status)


def test_illegal_and_unknown_updates_change_nothing(backend):
    repo, new_run = backend
    rid = new_run()
    repo.save_revision(rid, small_tree())
    before = repo.get_current(rid)
    with pytest.raises(IllegalTransition):
        repo.update_step(rid, "s1", StepStatus.DONE)  # not running yet
    with pytest.raises(IllegalTransition):
        repo.update_step(rid, "s2", StepStatus.RUNNING)  # blocked by s1
    with pytest.raises(UnknownStep):
        repo.update_step(rid, "nope", StepStatus.RUNNING)
    with pytest.raises(UnknownHypothesis):
        repo.update_hypothesis(rid, "nope", HypothesisStatus.REFUTED)
    with pytest.raises(UnknownStep):
        repo.update_step(new_run(), "s1", StepStatus.RUNNING)  # a run without a plan
    assert repo.get_current(rid) == before


def test_update_hypothesis(backend):
    repo, new_run = backend
    rid = new_run()
    repo.save_revision(rid, small_tree())
    h = repo.update_hypothesis(rid, "h1", HypothesisStatus.REFUTED, confidence=0.1)
    assert (h.status, h.confidence) == (HypothesisStatus.REFUTED, 0.1)
    cur = repo.get_current(rid)
    assert cur is not None and cur.hypothesis("h1") == h
    with pytest.raises(IllegalTransition):
        repo.update_hypothesis(rid, "h1", HypothesisStatus.SUPPORTED)


def test_replan_writes_a_new_revision_and_keeps_history(backend):
    repo, new_run = backend
    rid = new_run()
    first = small_tree()
    repo.save_revision(rid, first, prompt_version="plan-v1")
    repo.update_step(rid, "s1", StepStatus.RUNNING)
    repo.update_step(rid, "s1", StepStatus.DONE, result_summary_id="f-1")
    old = repo.get_current(rid)

    second = small_tree(rev=2, prefix="r2.")
    repo.save_revision(rid, second, reason="refuted", prompt_version="plan-v1")

    assert repo.get_current(rid) == second
    assert repo.get_revision(rid, 1) == old  # history intact, progress included
    assert [(i.rev, i.reason, i.superseded) for i in repo.list_revisions(rid)] == [
        (1, None, True),
        (2, "refuted", False),
    ]
    # updates only reach the current revision
    with pytest.raises(UnknownStep):
        repo.update_step(rid, "s2", StepStatus.RUNNING)
    repo.update_step(rid, "r2.s1", StepStatus.RUNNING)
    assert repo.get_revision(rid, 1) == old


@pytest.mark.parametrize("rev", [1, 3])
def test_revision_numbers_must_be_consecutive(backend, rev):
    repo, new_run = backend
    rid = new_run()
    repo.save_revision(rid, small_tree())
    with pytest.raises(PlanRevisionConflict):
        repo.save_revision(rid, small_tree(rev=rev, prefix="x."))
    assert [i.rev for i in repo.list_revisions(rid)] == [1]


def test_runs_are_isolated(backend):
    repo, new_run = backend
    a, b = new_run(), new_run()
    repo.save_revision(a, small_tree())
    repo.save_revision(b, small_tree())
    repo.update_step(a, "s3", StepStatus.RUNNING)
    cur_b = repo.get_current(b)
    assert cur_b is not None and cur_b.step("s3").status is StepStatus.PENDING
