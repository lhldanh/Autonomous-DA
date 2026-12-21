"""One contract, two stores (memory always; Postgres via the `integration` mark)."""

from __future__ import annotations

import pytest

from dataworker.memory import (
    EvidenceRef,
    IllegalMemoryTransition,
    Memory,
    MemoryConflict,
    MemoryKind,
    MemoryNotFound,
    MemoryStatus,
    content_sha256,
)
from tests.memory.conftest import T0, Clock


def mem(
    ws: str,
    id: str,
    *,
    key: str = "k",
    status: MemoryStatus = MemoryStatus.CANDIDATE,
    version: int = 1,
    kind: MemoryKind = MemoryKind.DATA_QUIRK,
    run: str | None = "run_1",
    content: str = "some content",
) -> Memory:
    return Memory(
        id=id,
        workspace_id=ws,
        kind=kind,
        key=key,
        version=version,
        status=status,
        content=content,
        structured={"a": [1, {"b": "c"}]},
        content_sha256=content_sha256(kind, content),
        source_run_id=run,
        source_agent_run_id="agent_1",
        source_finding_id="f1",
        source_step_id="s1",
        evidence=(EvidenceRef(kind="finding", id="f1", run_id="run_1"),),
        confidence=0.7,
        dataset_hash="h1",
        created_at=T0,
        updated_at=T0,
        expires_at=T0,
    )


def test_roundtrip_preserves_every_field(store, ws):
    m = mem(ws, f"{ws}-a")
    store.insert(m)
    assert store.get(ws, m.id) == m


def test_other_workspace_cannot_see_or_touch_a_row(store, ws):
    other = ws + "x"
    m = mem(ws, f"{ws}-a")
    store.insert(m)
    assert store.get(other, m.id) is None
    assert store.list(other) == []
    assert store.history(other, m.kind, m.key) == []
    assert store.count_from_run(other, "run_1") == 0
    now = T0
    with pytest.raises(MemoryNotFound):
        store.update_status(other, m.id, MemoryStatus.REJECTED, reason="x", now=now)
    with pytest.raises(MemoryNotFound):
        store.approve(other, m.id, reason="x", now=now)
    assert store.delete_lineage(other, m.kind, m.key) == 0
    store.record_hits(other, [m.id], now)
    assert store.get(ws, m.id) == m  # untouched


def test_one_pending_candidate_and_one_live_row_per_key(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    store.insert(mem(ws, f"{ws}-b", status=MemoryStatus.CANDIDATE, version=2))  # may wait beside
    with pytest.raises(MemoryConflict):
        store.insert(mem(ws, f"{ws}-c", status=MemoryStatus.CANDIDATE, version=3))
    with pytest.raises(MemoryConflict):
        store.insert(mem(ws, f"{ws}-d", status=MemoryStatus.APPROVED, version=4))
    with pytest.raises(MemoryConflict):  # same version number
        store.insert(mem(ws, f"{ws}-e", status=MemoryStatus.REJECTED, version=2))
    store.insert(mem(ws, f"{ws}-f", status=MemoryStatus.REJECTED, version=5))  # history is free
    store.insert(mem(ws, f"{ws}-g", status=MemoryStatus.APPROVED, key="other"))  # other key
    store.insert(
        mem(ws, f"{ws}-h", status=MemoryStatus.APPROVED, kind=MemoryKind.CAVEAT)
    )  # other kind


def test_same_key_in_two_workspaces_is_fine(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    store.insert(mem(ws + "2", f"{ws}-b", status=MemoryStatus.APPROVED))


def test_replace_supersedes_and_keeps_history(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    new = mem(ws, f"{ws}-b", status=MemoryStatus.APPROVED, version=2, content="newer")
    store.replace(ws, f"{ws}-a", new, now=T0)
    old = store.get(ws, f"{ws}-a")
    assert old is not None
    assert (old.status, old.superseded_by) == (MemoryStatus.SUPERSEDED, new.id)
    hist = store.history(ws, new.kind, new.key)
    assert [(h.version, h.status) for h in hist] == [
        (1, MemoryStatus.SUPERSEDED),
        (2, MemoryStatus.APPROVED),
    ]


def test_replace_is_atomic_when_the_insert_fails(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    with pytest.raises(MemoryConflict):  # version 1 is taken
        store.replace(ws, f"{ws}-a", mem(ws, f"{ws}-b", status=MemoryStatus.APPROVED), now=T0)
    a = store.get(ws, f"{ws}-a")
    assert a is not None and a.status is MemoryStatus.APPROVED and store.get(ws, f"{ws}-b") is None


def test_status_transitions_are_checked(store, ws):
    store.insert(mem(ws, f"{ws}-a"))
    with pytest.raises(IllegalMemoryTransition):
        store.update_status(ws, f"{ws}-a", MemoryStatus.STALE, reason="x", now=T0)
    r = store.update_status(ws, f"{ws}-a", MemoryStatus.REJECTED, reason="human_rejected", now=T0)
    assert (r.status, r.status_reason) == (MemoryStatus.REJECTED, "human_rejected")
    with pytest.raises(IllegalMemoryTransition):  # rejected is final
        store.update_status(ws, f"{ws}-a", MemoryStatus.APPROVED, reason="x", now=T0)
    with pytest.raises(MemoryNotFound):
        store.update_status(ws, "nope", MemoryStatus.REJECTED, reason="x", now=T0)


def test_approve_takes_over_from_the_approved_row_of_the_same_key(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    cand = mem(ws, f"{ws}-b", version=2, content="newer").model_copy(
        update={"conflicts_with": f"{ws}-a"}
    )
    store.insert(cand)
    out = store.approve(ws, cand.id, reason="human_approved", now=T0)
    assert out.status is MemoryStatus.APPROVED and out.conflicts_with is None
    old = store.get(ws, f"{ws}-a")
    assert old is not None
    assert (old.status, old.superseded_by) == (MemoryStatus.SUPERSEDED, cand.id)
    approved = store.list(ws, statuses=[MemoryStatus.APPROVED])
    assert [m.id for m in approved] == [cand.id]


def test_hits_and_run_counts(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED, key="a"))
    store.insert(mem(ws, f"{ws}-b", status=MemoryStatus.APPROVED, key="b", run="run_2"))
    assert store.count_from_run(ws, "run_1") == 1 and store.count_from_run(ws, "run_2") == 1
    clock = Clock()
    t = clock()
    store.record_hits(ws, [f"{ws}-a", f"{ws}-a-missing"], t)
    store.record_hits(ws, [f"{ws}-a"], t)
    a, b = store.get(ws, f"{ws}-a"), store.get(ws, f"{ws}-b")
    assert a is not None and b is not None
    assert (a.hit_count, a.last_used_at) == (2, t)
    assert (b.hit_count, b.last_used_at) == (0, None)


def test_list_filters_order_and_limit(store, ws):
    clock = Clock()
    for i, (kind, status) in enumerate(
        [
            (MemoryKind.CAVEAT, MemoryStatus.APPROVED),
            (MemoryKind.CAVEAT, MemoryStatus.REJECTED),
            (MemoryKind.DATA_QUIRK, MemoryStatus.APPROVED),
        ]
    ):
        t = clock()
        store.insert(
            mem(ws, f"{ws}-{i}", key=f"k{i}", kind=kind, status=status).model_copy(
                update={"created_at": t, "updated_at": t}
            )
        )
    ids = lambda ms: [m.id.removeprefix(ws + "-") for m in ms]  # noqa: E731
    assert ids(store.list(ws)) == ["2", "1", "0"]
    assert ids(store.list(ws, kinds=[MemoryKind.CAVEAT])) == ["1", "0"]
    assert ids(store.list(ws, statuses=[MemoryStatus.APPROVED])) == ["2", "0"]
    assert ids(store.list(ws, limit=1)) == ["2"]
    assert store.list(ws, kinds=[], statuses=[]) == []


def test_delete_lineage_removes_every_version_of_one_key_only(store, ws):
    store.insert(mem(ws, f"{ws}-a", status=MemoryStatus.APPROVED))
    store.replace(
        ws, f"{ws}-a", mem(ws, f"{ws}-b", status=MemoryStatus.APPROVED, version=2), now=T0
    )
    store.insert(mem(ws, f"{ws}-c", key="other", status=MemoryStatus.APPROVED))
    assert store.delete_lineage(ws, MemoryKind.DATA_QUIRK, "k") == 2
    assert store.get(ws, f"{ws}-a") is None and store.get(ws, f"{ws}-b") is None
    assert store.get(ws, f"{ws}-c") is not None
    assert store.delete_lineage(ws, MemoryKind.DATA_QUIRK, "k") == 0


def test_bump_feedback_counts_without_changing_status_or_version(store, ws):
    store.insert(mem(ws, "a", status=MemoryStatus.APPROVED))
    one = store.bump_feedback(ws, "a")
    two = store.bump_feedback(ws, "a")
    assert one.structured["negative_feedback"] == 1 and two.structured["negative_feedback"] == 2
    got = store.get(ws, "a")
    assert got is not None and got.status is MemoryStatus.APPROVED and got.version == 1
    assert got.structured["a"] == [1, {"b": "c"}]  # the rest of structured is kept
    with pytest.raises(MemoryNotFound):
        store.bump_feedback(ws, "nope")
    with pytest.raises(MemoryNotFound):
        store.bump_feedback(ws + "_other", "a")


def test_bump_occurrence_counts_without_changing_status_or_version(store, ws):
    store.insert(mem(ws, "occ_a", status=MemoryStatus.APPROVED))
    one = store.bump_occurrence(ws, "occ_a")
    two = store.bump_occurrence(ws, "occ_a")
    assert one.structured["occurrences"] == 1 and two.structured["occurrences"] == 2
    got = store.get(ws, "occ_a")
    assert got is not None and got.status is MemoryStatus.APPROVED and got.version == 1
    assert got.structured["a"] == [1, {"b": "c"}]
    with pytest.raises(MemoryNotFound):
        store.bump_occurrence(ws + "_other", "occ_a")
