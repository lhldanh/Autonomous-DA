"""ADA-297: the role x action x kind matrix, table-driven, against the policy and the manager."""

from __future__ import annotations

import itertools

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.memory import (
    DEFAULT_POLICY,
    MemoryAccessDenied,
    MemoryAction,
    MemoryActor,
    MemoryKind,
    MemoryManager,
    MemoryRole,
    MemoryStatus,
    Outcome,
    Reason,
    WriteContext,
)
from tests.memory.helpers import cand, ctx, known

R, K, A = MemoryRole, MemoryKind, MemoryAction
ALL = set(K)
# Written out by hand on purpose: the test must not derive its expectations from the policy.
READ = {
    R.ORCHESTRATOR: ALL,
    R.PLANNER: ALL,
    R.REFLECTOR: ALL,
    R.HUMAN_REVIEWER: ALL,
    R.INVESTIGATOR: {K.SCHEMA_FACT, K.DATA_QUIRK, K.QUERY_PATTERN, K.METRIC_DEFINITION},
    R.VERIFIER: {K.CAVEAT, K.METRIC_DEFINITION},
    R.CRITIC: {K.CAVEAT, K.METRIC_DEFINITION},
    R.SYSTEM: set(),
}
PROPOSE = {
    R.REFLECTOR: ALL,
    R.ORCHESTRATOR: {K.USER_PREFERENCE, K.CAVEAT, K.DATA_QUIRK, K.SCHEMA_FACT},
}
ROLE_ONLY = {
    A.APPROVE: {R.HUMAN_REVIEWER},
    A.REJECT: {R.HUMAN_REVIEWER},
    A.EDIT: {R.HUMAN_REVIEWER},
    A.DELETE: {R.HUMAN_REVIEWER},
    A.SUPERSEDE: {R.HUMAN_REVIEWER},
    A.REVALIDATE: {R.HUMAN_REVIEWER},
    A.REVIEW: {R.HUMAN_REVIEWER},
    A.MARK_STALE: {R.HUMAN_REVIEWER, R.SYSTEM},
    A.FEEDBACK: {R.VERIFIER, R.ORCHESTRATOR, R.SYSTEM},
}


def expected(role: MemoryRole, action: MemoryAction, kind: MemoryKind) -> bool:
    if action is A.READ:
        return kind in READ[role]
    if action is A.PROPOSE:
        return kind in PROPOSE.get(role, set())
    return role in ROLE_ONLY[action]


@pytest.mark.parametrize(
    ("role", "action", "kind"), list(itertools.product(R, A, K)), ids=lambda v: str(v)
)
def test_policy_matrix(role, action, kind):
    assert DEFAULT_POLICY.allows(role, action, kind) is expected(role, action, kind)


def test_every_action_is_covered_by_the_table():
    assert set(A) == {A.READ, A.PROPOSE, *ROLE_ONLY}


def test_only_the_human_reviewer_may_approve_edit_or_delete():
    for role in R:
        for action in (A.APPROVE, A.EDIT, A.DELETE, A.REJECT):
            assert DEFAULT_POLICY.allows(role, action) is (role is R.HUMAN_REVIEWER)


def test_unknown_action_or_role_is_denied_by_default():
    from dataworker.memory import MemoryAccessPolicy

    empty = MemoryAccessPolicy(read={}, propose={}, actions={})
    assert not any(empty.allows(r, a, k) for r, a, k in itertools.product(R, A, K))


# -- enforcement in the manager ----------------------------------------------------------------


def actor(ws: str, role: MemoryRole, **kw) -> MemoryActor:
    return MemoryActor(role=role, workspace_id=ws, **kw)


@pytest.fixture
def seeded(make_manager, evidence, ws):
    """A manager with one approved memory of each kind (keys named after the kind)."""
    sink = InMemoryEventSink()
    m: MemoryManager = make_manager(sink=sink)
    ids: dict[MemoryKind, str] = {}
    for kind in K:
        run = f"run_{kind.value}"
        known(evidence, run, "f1")
        d = m.propose(
            cand(
                ws,
                run=run,
                key=f"{kind.value}_k",
                kind=kind,
                content=f"alpha {kind.value} fact beta",
            ),
            ctx(ws, run=run),
        )
        assert d.memory_id
        m.approve(ws, d.memory_id, actor="seed")
        ids[kind] = d.memory_id
    return m, ids, sink


@pytest.mark.parametrize("role", list(R))
def test_retrieve_serves_exactly_the_readable_kinds(seeded, ws, role):
    m, _ids, _ = seeded
    got = {r.memory.kind for r in m.retrieve(ws, "alpha fact beta", k=20, actor=actor(ws, role))}
    assert got == READ[role]


@pytest.mark.parametrize(("role", "kind"), list(itertools.product(R, K)))
def test_retrieve_with_an_explicit_kind(seeded, ws, role, kind):
    m, _, _ = seeded
    got = m.retrieve(ws, "alpha fact beta", kinds=[kind], actor=actor(ws, role))
    assert bool(got) is (kind in READ[role])


def test_denied_read_emits_an_event_and_is_audited(seeded, ws):
    m, _, sink = seeded
    a = actor(ws, R.VERIFIER, run_id="run_9")
    assert m.retrieve(ws, "alpha", kinds=[K.QUERY_PATTERN], actor=a) == []
    ev = [e for e in sink.list_events("run_9") if e.payload.get("reason") == "access_denied"]
    assert len(ev) == 1
    assert ev[0].payload["action"] == "read" and ev[0].payload["actor"] == "verifier"
    assert ev[0].payload["memory_kind"] == "query_pattern"
    assert m.denials[-1]["role"] == "verifier"


def test_default_actor_keeps_existing_call_sites_working(seeded, ws):
    m, _, _ = seeded
    assert {r.memory.kind for r in m.retrieve(ws, "alpha fact beta", k=20)} == ALL
    assert not m.denials


@pytest.mark.parametrize(("role", "kind"), list(itertools.product(R, K)))
def test_propose_by_role_and_kind(make_manager, evidence, ws, role, kind):
    known(evidence)
    sink = InMemoryEventSink()
    m = make_manager(sink=sink)
    c = cand(ws, kind=kind, key="a_key", content="orders have a delivery date column")
    d = m.propose(c, ctx(ws), actor=actor(ws, role, run_id="run_1"))
    if kind in PROPOSE.get(role, set()):
        assert d.outcome in (Outcome.CANDIDATE, Outcome.REVIEW)
        assert m.list(ws)[0].status is MemoryStatus.CANDIDATE
    else:
        assert d.outcome is Outcome.REJECTED and d.reason is Reason.ACCESS_DENIED
        assert m.list(ws) == []  # nothing stored
        assert any(e.payload.get("reason") == "access_denied" for e in sink.list_events("run_1"))


HUMAN_CALLS = {
    A.APPROVE: lambda m, ws, i, a: m.approve(ws, i, actor=a),
    A.REJECT: lambda m, ws, i, a: m.reject(ws, i, actor=a),
    A.EDIT: lambda m, ws, i, a: m.edit(ws, i, content="edited text here", actor=a),
    A.DELETE: lambda m, ws, i, a: m.delete(ws, i, actor=a),
    A.REVIEW: lambda m, ws, i, a: m.list(ws, actor=a),
    A.MARK_STALE: lambda m, ws, i, a: m.mark_stale(ws, i, actor=a),
    A.FEEDBACK: lambda m, ws, i, a: m.record_negative_feedback(ws, i, actor=a),
    A.REVALIDATE: lambda m, ws, i, a: m.revalidate(ws, i, actor=a),
}


@pytest.mark.parametrize(("role", "action"), list(itertools.product(R, HUMAN_CALLS)))
def test_lifecycle_actions_by_role(make_manager, evidence, ws, role, action):
    known(evidence)
    m = make_manager()
    d = m.propose(cand(ws), ctx(ws))
    mid = d.memory_id
    assert mid
    if action in (A.FEEDBACK, A.MARK_STALE, A.EDIT):
        m.approve(ws, mid, actor="seed")
    if action is A.REVALIDATE:
        m.approve(ws, mid, actor="seed")
        m.mark_stale(ws, mid, actor="seed")
    a = actor(ws, role)
    if role in ROLE_ONLY[action]:
        HUMAN_CALLS[action](m, ws, mid, a)  # allowed: must not raise
    else:
        before = [(r.id, r.status, r.version) for r in m.list(ws)]
        with pytest.raises(MemoryAccessDenied):
            HUMAN_CALLS[action](m, ws, mid, a)
        assert [(r.id, r.status, r.version) for r in m.list(ws)] == before
        assert m.denials[-1]["action"] == action.value


def test_supersede_is_human_only(make_manager, evidence, ws):
    known(evidence)
    m = make_manager()
    d = m.propose(cand(ws), ctx(ws))
    assert d.memory_id
    m.approve(ws, d.memory_id, actor="h")
    new = cand(ws, content="Revenue now includes freight for all delivered orders.")
    with pytest.raises(MemoryAccessDenied):
        m.supersede(ws, d.memory_id, new, ctx(ws), actor=actor(ws, R.REFLECTOR))
    out = m.supersede(ws, d.memory_id, new, ctx(ws), actor=actor(ws, R.HUMAN_REVIEWER))
    assert out.outcome is Outcome.APPROVED


# -- workspaces --------------------------------------------------------------------------------


@pytest.mark.parametrize("role", list(R))
def test_no_role_reaches_another_workspace(make_manager, evidence, ws, role):
    known(evidence)
    sink = InMemoryEventSink()
    m = make_manager(sink=sink)
    d = m.propose(cand(ws), ctx(ws))
    assert d.memory_id
    m.approve(ws, d.memory_id, actor="h")
    other = actor("ws_other", role, run_id="run_x")
    assert m.retrieve(ws, "revenue definition", actor=other) == []
    assert m.propose(cand(ws), ctx(ws), actor=other).reason is Reason.ACCESS_DENIED
    for call in HUMAN_CALLS.values():
        with pytest.raises(MemoryAccessDenied):
            call(m, ws, d.memory_id, other)
    assert len(m.denials) >= 2 + len(HUMAN_CALLS)
    assert all(x["actor_workspace_id"] == "ws_other" for x in m.denials)
    assert any(e.payload.get("reason") == "access_denied" for e in sink.list_events("run_x"))
    # the memory is untouched
    assert m.list(ws)[0].status is MemoryStatus.APPROVED


def test_proposal_for_a_foreign_workspace_is_still_rejected_by_the_gate(make_manager, ws):
    m = make_manager()
    c = cand("ws_other")
    d = m.propose(c, WriteContext(workspace_id=ws, run_id="run_1"))
    assert d.reason is Reason.WORKSPACE_MISMATCH
