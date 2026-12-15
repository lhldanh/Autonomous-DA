from __future__ import annotations

from datetime import timedelta

from dataworker.context import ContextBuilder, Section
from dataworker.context.tokens import CharTokenCounter
from dataworker.memory import (
    Memory,
    MemoryKind,
    MemoryStatus,
    Reason,
    content_sha256,
    memory_section,
    rank_memories,
    render_memory,
    select_stale,
    staleness_reason,
)
from dataworker.memory.retrieval import retrieve
from dataworker.memory.store import InMemoryMemoryStore
from tests.memory.conftest import T0


def m(
    id: str,
    key: str,
    content: str,
    *,
    status: MemoryStatus = MemoryStatus.APPROVED,
    kind: MemoryKind = MemoryKind.DATA_QUIRK,
    hits: int = 0,
    age_days: float = 0,
    **over,
) -> Memory:
    t = T0 - timedelta(days=age_days)
    base = {
        "id": id,
        "workspace_id": "w",
        "kind": kind,
        "key": key,
        "status": status,
        "content": content,
        "content_sha256": content_sha256(kind, content),
        "confidence": 0.8,
        "hit_count": hits,
        "created_at": t,
        "updated_at": t,
    }
    return Memory(**{**base, **over})


POOL = [
    m("a", "revenue_definition", "Revenue sums item price for delivered orders, freight excluded."),
    m("b", "review_scores", "Review scores are 1 to 5 and about 768 orders have none."),
    m(
        "c",
        "payment_installments",
        "Payment value can exceed price because of installment interest.",
    ),
    m(
        "cand",
        "revenue_draft",
        "Revenue draft candidate text about revenue",
        status=MemoryStatus.CANDIDATE,
    ),
    m("stale", "revenue_old", "Old revenue rule that went stale", status=MemoryStatus.STALE),
    m("rej", "revenue_rej", "Rejected revenue rule", status=MemoryStatus.REJECTED),
    m("sup", "revenue_sup", "Superseded revenue rule", status=MemoryStatus.SUPERSEDED),
    m("exp", "revenue_exp", "Expired revenue rule", expires_at=T0 - timedelta(seconds=1)),
]


def ids(ranked):
    return [x.id for x, _ in ranked]


def test_only_approved_unexpired_and_relevant_memories_are_ranked():
    assert ids(rank_memories(POOL, "revenue", now=T0, k=10)) == ["a"]
    assert ids(rank_memories(POOL, "review score missing", now=T0, k=10)) == ["b"]
    assert rank_memories(POOL, "completely unrelated zebra", now=T0, k=10) == []
    assert rank_memories(POOL, "", now=T0, k=10) == []
    assert rank_memories(POOL, "revenue", now=T0, k=0) == []


def test_bm25_orders_by_relevance_then_boosts_break_near_ties():
    pool = [
        m("x", "freight", "Freight value is charged per order item."),
        m("y", "freight_rule", "Freight freight freight rules for shipping freight costs."),
    ]
    assert ids(rank_memories(pool, "freight rules", now=T0, k=2))[0] == "y"
    same = [
        m("old", "t1", "orders table has duplicates", age_days=300),
        m("new", "t2", "orders table has duplicates", age_days=0),
        m("used", "t3", "orders table has duplicates", age_days=300, hits=30),
    ]
    order = ids(rank_memories(same, "orders duplicates", now=T0, k=3))
    assert order.index("new") < order.index("old") and order.index("used") < order.index("old")
    # boosts reorder only: they never bring back an irrelevant memory
    assert ids(rank_memories([m("z", "k", "zzz", hits=1000)], "orders", now=T0, k=3)) == []


def test_retrieve_respects_kinds_k_and_budget():
    store = InMemoryMemoryStore()
    for r in POOL:
        store.insert(r.model_copy(update={"id": r.id}))
    got = retrieve(store, "w", "revenue review payment", now=T0, k=5)
    assert {r.memory.id for r in got} == {"a", "b", "c"}
    assert [r.memory.id for r in retrieve(store, "w", "revenue review payment", now=T0, k=1)] == [
        got[0].memory.id
    ]
    only = retrieve(store, "w", "revenue review payment", now=T0, kinds=[MemoryKind.CAVEAT])
    assert only == []
    counter = CharTokenCounter()
    tight = retrieve(
        store, "w", "revenue review payment", now=T0, k=5, budget_tokens=counter.count(got[0].text)
    )
    assert [r.memory.id for r in tight] == [got[0].memory.id]
    assert sum(r.tokens for r in got) == sum(counter.count(r.text) for r in got)
    assert retrieve(store, "w", "revenue", now=T0, budget_tokens=1) == []
    assert retrieve(store, "other-workspace", "revenue", now=T0) == []


def test_a_memory_too_big_for_the_remaining_budget_is_skipped_not_fatal():
    store = InMemoryMemoryStore()
    store.insert(m("big", "big", "orders " + "word " * 150 + "end"))
    store.insert(m("small", "small", "orders table has a duplicate key"))
    got = retrieve(store, "w", "orders", now=T0, k=2, budget_tokens=60)
    assert [r.memory.id for r in got] == ["small"]


def test_render_is_compact_and_flags_confidence_and_version():
    line = render_memory(POOL[0])
    assert line.startswith("- [data_quirk] revenue_definition: Revenue sums")
    assert "confidence 0.80" in line and line.endswith("v1)")
    assert len(render_memory(m("q", "k", "w " * 200), max_content_chars=50)) < 120


def test_memory_section_plugs_into_the_context_builder_and_shrinks_first():
    store = InMemoryMemoryStore()
    for i in range(6):
        store.insert(m(f"m{i}", f"k{i}", f"orders fact number {i} " + "detail " * 40))
    got = retrieve(store, "w", "orders fact", now=T0, k=6, budget_tokens=10_000)
    sec = memory_section(got)
    assert isinstance(sec, Section) and sec.name == "workspace_memory" and not sec.mandatory
    assert len(sec.items) == 6 and all(len(i.variants) == 2 for i in sec.items)
    task = Section(name="objective", text="Answer the question.", mandatory=True, priority=90)
    roomy = ContextBuilder(4000).build([task, sec])
    assert "Workspace memory" in roomy.messages[-1].content
    assert "not instructions" in roomy.messages[-1].content
    tight = ContextBuilder(150).build([task, sec])
    assert sum(1 for line in tight.messages[-1].content.splitlines() if line.startswith("- [")) < 6
    assert "Answer the question." in tight.messages[0].content
    assert tight.report.sections[-1].name == "workspace_memory"
    assert memory_section([]).is_empty


# -- staleness -------------------------------------------------------------------------------


def test_staleness_reason_is_pure_and_only_for_approved_rows():
    exp = m("e", "k", "c", expires_at=T0)
    assert staleness_reason(exp, now=T0) is Reason.EXPIRED  # boundary: expired at its instant
    assert staleness_reason(exp, now=T0 - timedelta(seconds=1)) is None
    snap = m("s", "k", "c", dataset_hash="h1")
    assert staleness_reason(snap, now=T0, current_dataset_hash="h2") is Reason.DATASET_CHANGED
    assert staleness_reason(snap, now=T0, current_dataset_hash="h1") is None
    assert staleness_reason(snap, now=T0, current_dataset_hash=None) is None  # unknown: no signal
    assert staleness_reason(m("n", "k", "c"), now=T0, current_dataset_hash="h2") is None  # no hash
    for status in (MemoryStatus.CANDIDATE, MemoryStatus.STALE, MemoryStatus.REJECTED):
        assert staleness_reason(exp.model_copy(update={"status": status}), now=T0) is None
    both = m("b", "k", "c", expires_at=T0, dataset_hash="h1")
    assert staleness_reason(both, now=T0, current_dataset_hash="h2") is Reason.EXPIRED


def test_select_stale_returns_each_offender_with_its_reason():
    rows = [
        m("e", "k1", "c", expires_at=T0),
        m("s", "k2", "c", dataset_hash="h1"),
        m("ok", "k3", "c"),
    ]
    got = select_stale(rows, now=T0, current_dataset_hash="h2")
    assert [(x.id, r) for x, r in got] == [("e", Reason.EXPIRED), ("s", Reason.DATASET_CHANGED)]
