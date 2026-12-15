"""ADA-302: staleness rules wired into the manager, with an injectable clock."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from dataworker.catalog.profile import ProfileStore, TableProfile
from dataworker.memory import (
    IllegalMemoryTransition,
    MemoryAccessDenied,
    MemoryActor,
    MemoryKind,
    MemoryRole,
    MemoryStatus,
    StalenessContext,
    StalenessSweeper,
    catalog_context,
    olist_dataset_hash,
)
from tests.memory.helpers import cand, ctx, known


def approved(m, evidence, ws, *, key="revenue_definition", content=None, run="run_1", **over):
    known(evidence, run, "f1")
    kw = {"content": content} if content else {}
    d = m.propose(cand(ws, key=key, run=run, **kw, **over), ctx(ws, run=run))
    assert d.memory_id, d
    m.approve(ws, d.memory_id, actor="human")
    return d.memory_id


def status(m, ws, mid):
    return next(r for r in m.list(ws) if r.id == mid).status


def test_expiry_uses_the_injected_clock(make_manager, evidence, clock, ws):
    m = make_manager()
    mid = approved(m, evidence, ws, expires_at=clock.now + timedelta(days=1))
    assert m.sweep_stale(ws) == []
    clock.now += timedelta(days=2)
    swept = m.sweep_stale(ws)
    assert [(x.id, x.status_reason) for x in swept] == [(mid, "expired")]
    assert m.retrieve(ws, "revenue") == []


def test_dataset_hash_change_via_context(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws, dataset_hash="h1")
    assert m.sweep_stale(ws, StalenessContext(dataset_hash="h1")) == []
    swept = m.sweep_stale(ws, StalenessContext(dataset_hash="h2"))
    assert [(x.id, x.status_reason) for x in swept] == [(mid, "dataset_changed")]


def test_schema_fingerprint_change(make_manager, evidence, ws):
    m = make_manager()
    fact = {"table": "Orders", "schema_fingerprint": "fp1"}
    mid = approved(
        m,
        evidence,
        ws,
        key="orders_cols",
        kind=MemoryKind.SCHEMA_FACT,
        content="orders has a status column",
        structured=fact,
    )
    other = approved(
        m,
        evidence,
        ws,
        key="items_cols",
        kind=MemoryKind.SCHEMA_FACT,
        run="run_2",
        content="items has a price column",
        structured={"table": "items", "schema_fingerprint": "x"},
    )
    same = StalenessContext(schema_fingerprints={"orders": "fp1", "items": "x"})
    assert m.sweep_stale(ws, same) == []
    unknown_table = StalenessContext(schema_fingerprints={"customers": "zzz"})
    assert m.sweep_stale(ws, unknown_table) == []
    swept = m.sweep_stale(ws, StalenessContext(schema_fingerprints={"orders": "fp2"}))
    assert [(x.id, x.status_reason) for x in swept] == [(mid, "schema_changed")]
    assert status(m, ws, other) is MemoryStatus.APPROVED


def test_contradiction_by_a_newer_approved_memory(make_manager, evidence, ws):
    m = make_manager()
    old = approved(
        m,
        evidence,
        ws,
        key="gmv_a",
        content="GMV counts delivered orders only",
        structured={"subject": "GMV"},
    )
    assert m.sweep_stale(ws) == []
    new = approved(
        m,
        evidence,
        ws,
        key="gmv_b",
        content="GMV counts every non cancelled order",
        run="run_2",
        structured={"subject": "gmv "},
    )
    swept = m.sweep_stale(ws)
    assert [(x.id, x.status_reason) for x in swept] == [(old, "contradicted")]
    assert status(m, ws, new) is MemoryStatus.APPROVED


def test_same_text_or_other_subject_is_not_a_contradiction(make_manager, evidence, ws):
    m = make_manager()
    approved(m, evidence, ws, key="a", content="alpha beta gamma", structured={"subject": "x"})
    approved(
        m,
        evidence,
        ws,
        key="b",
        content="delta epsilon zeta",
        run="run_2",
        structured={"subject": "y"},
    )
    assert m.sweep_stale(ws) == []


def test_repeated_negative_feedback_marks_stale(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws)
    verifier = MemoryActor(role=MemoryRole.VERIFIER, workspace_id=ws)
    for n in (1, 2):
        out = m.record_negative_feedback(ws, mid, actor=verifier)
        assert out.structured["negative_feedback"] == n and out.status is MemoryStatus.APPROVED
    assert [r.memory.id for r in m.retrieve(ws, "revenue")] == [mid]  # still served
    out = m.record_negative_feedback(ws, mid, actor=verifier)
    assert (out.status, out.status_reason) == (MemoryStatus.STALE, "negative_feedback")
    assert m.retrieve(ws, "revenue") == []
    with pytest.raises(IllegalMemoryTransition):
        m.record_negative_feedback(ws, mid, actor=verifier)


def test_sweep_also_catches_feedback_over_a_lower_threshold(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws)
    verifier = MemoryActor(role=MemoryRole.VERIFIER, workspace_id=ws)
    m.record_negative_feedback(ws, mid, actor=verifier)
    swept = m.sweep_stale(ws, StalenessContext(negative_threshold=1))
    assert [(x.id, x.status_reason) for x in swept] == [(mid, "negative_feedback")]


def test_feedback_counter_cannot_be_proposed_or_edited(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws, structured={"negative_feedback": 99, "origin": "x"})
    row = next(r for r in m.list(ws))
    assert row.structured == {"origin": "x"}
    m.record_negative_feedback(
        ws, mid, actor=MemoryActor(role=MemoryRole.ORCHESTRATOR, workspace_id=ws)
    )
    edited = m.edit(ws, mid, content="Revenue excludes freight and tax.", actor="human")
    assert "negative_feedback" not in edited.structured  # an edit starts a clean version
    forced = m.edit(
        ws,
        edited.id,
        content="Revenue excludes freight.",
        structured={"negative_feedback": 7},
        actor="h",
    )
    assert forced.structured == {}


def test_feedback_is_not_for_every_role(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws)
    with pytest.raises(MemoryAccessDenied):
        m.record_negative_feedback(
            ws, mid, actor=MemoryActor(role=MemoryRole.INVESTIGATOR, workspace_id=ws)
        )


def test_revalidate_unstales_with_a_fresh_snapshot(make_manager, evidence, clock, ws):
    m = make_manager()
    mid = approved(m, evidence, ws, dataset_hash="h1", expires_at=clock.now + timedelta(days=1))
    clock.now += timedelta(days=2)
    ctx2 = StalenessContext(dataset_hash="h2")
    assert [x.id for x in m.sweep_stale(ws, ctx2)] == [mid]
    out = m.revalidate(ws, mid, actor="human", context=ctx2)
    assert out.status is MemoryStatus.APPROVED and out.version == 2 and out.id != mid
    assert (out.dataset_hash, out.expires_at, out.status_reason) == ("h2", None, "revalidated")
    assert m.sweep_stale(ws, ctx2) == []  # stays fresh
    assert [r.memory.id for r in m.retrieve(ws, "revenue")] == [out.id]
    old = next(r for r in m.list(ws) if r.id == mid)
    assert old.status is MemoryStatus.SUPERSEDED  # history kept


def test_revalidate_a_negative_feedback_memory_resets_the_counter(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws)
    v = MemoryActor(role=MemoryRole.VERIFIER, workspace_id=ws)
    for _ in range(3):
        m.record_negative_feedback(ws, mid, actor=v)
    out = m.revalidate(ws, mid, actor="human")
    assert out.structured == {} and out.status is MemoryStatus.APPROVED


def test_revalidate_only_stale_and_only_human(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws)
    with pytest.raises(IllegalMemoryTransition):
        m.revalidate(ws, mid, actor="human")
    m.mark_stale(ws, mid)
    with pytest.raises(MemoryAccessDenied):
        m.revalidate(ws, mid, actor=MemoryActor(role=MemoryRole.SYSTEM, workspace_id=ws))


def test_revalidate_refreshes_a_schema_fingerprint(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(
        m,
        evidence,
        ws,
        kind=MemoryKind.SCHEMA_FACT,
        content="orders has status",
        structured={"table": "orders", "schema_fingerprint": "fp1"},
    )
    c2 = StalenessContext(schema_fingerprints={"orders": "fp2"})
    assert m.sweep_stale(ws, c2)
    out = m.revalidate(ws, mid, actor="human", context=c2)
    assert out.structured["schema_fingerprint"] == "fp2"
    assert m.sweep_stale(ws, c2) == []


def test_provider_context_and_actor_rules_for_sweeps(make_manager, evidence, ws):
    m = make_manager()
    mid = approved(m, evidence, ws, dataset_hash="h1")
    with pytest.raises(MemoryAccessDenied):
        m.sweep_stale(ws, actor=MemoryActor(role=MemoryRole.REFLECTOR, workspace_id=ws))
    swept = m.sweep_stale(
        ws, actor=MemoryActor(role=MemoryRole.SYSTEM, workspace_id=ws), current_dataset_hash="h9"
    )
    assert [x.id for x in swept] == [mid]


def test_sweeper_callable_covers_workspaces_and_survives_a_failure(
    make_manager, evidence, ws, clock
):
    m = make_manager()
    mid = approved(m, evidence, ws, expires_at=clock.now + timedelta(hours=1))
    other = f"{ws}_b"

    def ctxs(w: str) -> StalenessContext | None:
        if w == "boom":
            raise RuntimeError("catalog unavailable")
        return None

    sweeper = StalenessSweeper(m, [other, "boom", ws], ctxs)
    assert sweeper() == {other: [], "boom": [], ws: []}
    clock.now += timedelta(hours=2)
    got = sweeper()
    assert [x.id for x in got[ws]] == [mid] and got["boom"] == []
    assert sweeper()[ws] == []  # idempotent


def test_manager_context_provider_is_used_by_default(store, evidence, clock, ws):
    from dataworker.memory import MemoryManager

    m = MemoryManager(
        store,
        evidence=evidence,
        clock=clock,
        staleness_context=lambda w: StalenessContext(dataset_hash="new"),
    )
    mid = approved(m, evidence, ws, dataset_hash="old")
    assert [x.id for x in m.sweep_stale(ws)] == [mid]


# -- where the snapshot comes from ------------------------------------------------------------


def test_olist_dataset_hash_tracks_the_expected_counts_file(tmp_path: Path):
    p = tmp_path / "counts.json"
    p.write_text(json.dumps({"orders": 1}))
    a = olist_dataset_hash(p)
    assert olist_dataset_hash(p) == a
    p.write_text(json.dumps({"orders": 2}))
    assert olist_dataset_hash(p) != a
    assert len(olist_dataset_hash()) == 64  # the repository's own file


def test_catalog_context_from_profile_store(tmp_path: Path):
    store = ProfileStore(tmp_path)
    assert catalog_context(store).dataset_hash is None  # no profiles: unknown, not "changed"

    def prof(table: str, fp: str, rows: int) -> TableProfile:
        return TableProfile(
            table=table,
            row_count=rows,
            sample_rows=rows,
            sampled=False,
            schema_fingerprint=fp,
            created_at="2026-01-01T00:00:00Z",
            columns=[],
        )

    store.save(prof("Orders", "fpo", 10))
    store.save(prof("items", "fpi", 5))
    c1 = catalog_context(store)
    assert c1.schema_fingerprints == {"orders": "fpo", "items": "fpi"}
    store.save(prof("Orders", "fpo", 11))  # content changed
    c2 = catalog_context(store)
    assert c2.dataset_hash != c1.dataset_hash
    assert catalog_context(store, dataset_hash="pinned").dataset_hash == "pinned"
