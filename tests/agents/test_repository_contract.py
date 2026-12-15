"""One contract, two repositories (memory always; Postgres via the `integration` mark)."""

from __future__ import annotations

import pytest

from dataworker.agents import (
    AgentBudget,
    AgentRole,
    AgentStatus,
    AgentUsage,
    IllegalAgentTransition,
    UnknownAgentRun,
    agent_run_id,
)
from dataworker.agents.models import MAX_BRIEF_BYTES


def test_create_is_pending_and_idempotent(backend):
    repo, new_run = backend
    rid = new_run()
    budget = AgentBudget(max_tokens=1000, max_steps=5, max_sql_calls=3)
    root = repo.create(rid, AgentRole.ORCHESTRATOR, id="a-root")
    assert (root.status, root.parent_agent_run_id, root.run_id) == (AgentStatus.PENDING, None, rid)
    child = repo.create(
        rid,
        AgentRole.INVESTIGATOR,
        id="a-1",
        parent_agent_run_id="a-root",
        brief={"question": "why?"},
        budget=budget,
    )
    assert child.brief == {"question": "why?"} and child.budget == budget
    assert child.created_at is not None and child.usage == AgentUsage()
    again = repo.create(rid, AgentRole.VERIFIER, id="a-1", brief={"question": "other"})
    assert again == child  # same id: the existing row, nothing overwritten
    assert repo.get("a-1") == child and repo.get("nope") is None


def test_lifecycle_and_usage(backend):
    repo, new_run = backend
    rid = new_run()
    repo.create(rid, AgentRole.INVESTIGATOR, id="a1", budget=AgentBudget(max_steps=2))
    started = repo.start("a1")
    assert started.status is AgentStatus.RUNNING and started.started_at is not None
    assert repo.start("a1") == started  # no-op
    repo.add_usage("a1", AgentUsage(tokens=10, steps=1, sql_calls=1))
    row = repo.add_usage("a1", AgentUsage(tokens=5, steps=1))
    assert row.usage == AgentUsage(tokens=15, steps=2, sql_calls=1) and row.over_budget
    done = repo.finish(
        "a1", AgentStatus.BUDGET_EXHAUSTED, result_summary="partial", findings_count=2, error="cap"
    )
    assert done.status is AgentStatus.BUDGET_EXHAUSTED and done.finished_at is not None
    assert (done.result_summary, done.findings_count, done.error) == ("partial", 2, "cap")
    assert done.usage.tokens == 15  # no final usage given: the accumulated one stays


def test_finish_with_final_usage_replaces_totals(backend):
    repo, new_run = backend
    rid = new_run()
    repo.create(rid, AgentRole.INVESTIGATOR, id="a1")
    repo.start("a1")
    repo.add_usage("a1", AgentUsage(tokens=1))
    done = repo.finish("a1", AgentStatus.SUCCEEDED, usage=AgentUsage(tokens=40, steps=3))
    assert done.usage == AgentUsage(tokens=40, steps=3)


def test_illegal_transitions_change_nothing(backend):
    repo, new_run = backend
    rid = new_run()
    repo.create(rid, AgentRole.INVESTIGATOR, id="a1")
    with pytest.raises(IllegalAgentTransition):
        repo.finish("a1", AgentStatus.SUCCEEDED)  # pending cannot succeed
    repo.finish("a1", AgentStatus.CANCELLED)  # pending can be cancelled
    for call in (
        lambda: repo.start("a1"),
        lambda: repo.finish("a1", AgentStatus.FAILED),
        lambda: repo.add_usage("a1", AgentUsage(tokens=1)),
    ):
        with pytest.raises(IllegalAgentTransition):
            call()
    row = repo.get("a1")
    assert row is not None and row.status is AgentStatus.CANCELLED and row.usage == AgentUsage()
    with pytest.raises(UnknownAgentRun):
        repo.start("nope")


def test_parent_and_run_validation(backend):
    repo, new_run = backend
    r1, r2 = new_run(), new_run()
    repo.create(r1, AgentRole.ORCHESTRATOR, id="root")
    with pytest.raises(LookupError):
        repo.create(r1, AgentRole.INVESTIGATOR, id="x", parent_agent_run_id="missing")
    with pytest.raises(ValueError, match="different run"):
        repo.create(r2, AgentRole.INVESTIGATOR, id="y", parent_agent_run_id="root")
    with pytest.raises(ValueError, match="brief"):
        repo.create(r1, AgentRole.INVESTIGATOR, id="z", brief={"x": "a" * (MAX_BRIEF_BYTES + 1)})
    assert [a.id for a in repo.list(r1)] == ["root"] and repo.list(r2) == []


def test_children_and_tree(backend):
    repo, new_run = backend
    rid, other = new_run(), new_run()
    repo.create(rid, AgentRole.ORCHESTRATOR, id="root")
    for i in range(3):
        repo.create(rid, AgentRole.INVESTIGATOR, id=f"inv{i}", parent_agent_run_id="root")
    repo.create(rid, AgentRole.CRITIC, id="crit", parent_agent_run_id="inv1")
    repo.create(other, AgentRole.ORCHESTRATOR, id="other-root")

    assert [c.id for c in repo.children("root")] == ["inv0", "inv1", "inv2"]  # creation order
    assert [c.id for c in repo.children("inv1")] == ["crit"] and repo.children("inv0") == []
    [root] = repo.tree(rid)
    assert root.run.id == "root" and [c.run.id for c in root.children] == ["inv0", "inv1", "inv2"]
    assert [r.id for r in root.walk()] == ["root", "inv0", "inv1", "crit", "inv2"]
    assert [n.run.id for n in repo.tree(other)] == ["other-root"]
    assert repo.tree("empty") == []


def test_deterministic_ids():
    a = agent_run_id("run1", "root", "h1")
    assert a == agent_run_id("run1", "root", "h1") and a != agent_run_id("run1", "root", "h2")
    assert len(a) <= 64
