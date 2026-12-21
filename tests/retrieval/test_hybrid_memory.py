from __future__ import annotations

from datetime import timedelta

from dataworker.memory import MemoryKind, MemoryStatus, content_sha256
from dataworker.memory.models import Memory
from dataworker.memory.retrieval import rank_memories, retrieve
from dataworker.memory.store import InMemoryMemoryStore
from dataworker.retrieval import (
    FakeEmbedder,
    InMemoryVectorIndex,
    MemoryVectorRanker,
    VectorRanker,
    make_hybrid,
)
from dataworker.retrieval.memory import NAMESPACE
from tests.memory.conftest import T0

WS = "w"


def mem(id: str, key: str, content: str, *, status=MemoryStatus.APPROVED, **over) -> Memory:
    kind = over.pop("kind", MemoryKind.DATA_QUIRK)
    base = {
        "id": id,
        "workspace_id": WS,
        "kind": kind,
        "key": key,
        "status": status,
        "content": content,
        "content_sha256": content_sha256(kind, content),
        "confidence": 0.8,
        "created_at": T0,
        "updated_at": T0,
    }
    return Memory(**{**base, **over})


def setup():
    emb = FakeEmbedder(dim=256, aliases={"turnover": "revenue", "income": "revenue"})
    index = InMemoryVectorIndex()
    ranker = MemoryVectorRanker(VectorRanker(emb, index))
    store = InMemoryMemoryStore()
    for m in (
        mem("m1", "revenue_definition", "Revenue sums item prices of delivered orders."),
        mem("m2", "late_orders", "A late order is delivered after the estimated date."),
        mem("m3", "city_names", "Seller city values are lower case and unaccented."),
    ):
        store.insert(m)
    return emb, index, ranker, store


def ids(got) -> list[str]:
    return [r.memory.id for r in got]


def test_keyword_mode_cannot_find_a_paraphrase_hybrid_can() -> None:
    _emb, _ix, ranker, store = setup()
    assert retrieve(store, WS, "total turnover", now=T0) == []  # no lexical overlap
    got = retrieve(store, WS, "total turnover", now=T0, hybrid=ranker)
    assert ids(got)[0] == "m1"


def test_hybrid_still_returns_lexical_matches() -> None:
    _emb, _ix, ranker, store = setup()
    got = retrieve(store, WS, "late delivered orders", now=T0, hybrid=ranker)
    assert ids(got)[0] == "m2"


def test_only_approved_unexpired_memories_are_embedded_and_returned() -> None:
    _emb, ix, ranker, store = setup()
    store.insert(mem("c1", "k_c", "revenue turnover candidate", status=MemoryStatus.CANDIDATE))
    store.insert(mem("e1", "k_e", "revenue turnover expired", expires_at=T0 - timedelta(days=1)))
    got = retrieve(store, WS, "turnover", now=T0, hybrid=ranker)
    assert set(ix.fingerprints(WS, NAMESPACE)) == {"m1", "m2", "m3"}
    assert set(ids(got)) <= {"m1", "m2", "m3"}


def test_rank_memories_ignores_vector_ids_outside_the_approved_pool() -> None:
    pool = [mem("m1", "revenue", "revenue"), mem("x", "k", "revenue", status=MemoryStatus.REJECTED)]
    ranked = rank_memories(pool, "revenue", now=T0, k=5, semantic=["x", "ghost", "m1"])
    assert [m.id for m, _ in ranked] == ["m1"]


def test_deprecated_memory_drops_out_of_the_index() -> None:
    _emb, ix, ranker, store = setup()
    retrieve(store, WS, "turnover", now=T0, hybrid=ranker)
    assert "m1" in ix.fingerprints(WS, NAMESPACE)
    store.update_status(WS, "m1", MemoryStatus.STALE, reason="stale", now=T0)
    got = retrieve(store, WS, "turnover", now=T0, hybrid=ranker)
    assert "m1" not in ids(got)
    assert set(ix.fingerprints(WS, NAMESPACE)) == {"m2", "m3"}


def test_kind_filter_does_not_evict_other_kinds_from_the_index() -> None:
    emb, ix, ranker, store = setup()
    store.insert(mem("q1", "pattern", "revenue per month", kind=MemoryKind.QUERY_PATTERN))
    retrieve(store, WS, "revenue", now=T0, hybrid=ranker, kinds=[MemoryKind.QUERY_PATTERN])
    assert set(ix.fingerprints(WS, NAMESPACE)) == {"m1", "m2", "m3", "q1"}
    calls = list(emb.calls)
    retrieve(store, WS, "revenue", now=T0, hybrid=ranker, kinds=[MemoryKind.DATA_QUIRK])
    assert emb.calls[len(calls) :] == [1]  # only the query was embedded


def test_workspaces_do_not_share_an_index() -> None:
    _emb, ix, ranker, store = setup()
    retrieve(store, WS, "turnover", now=T0, hybrid=ranker)
    assert ix.fingerprints("other", NAMESPACE) == {}
    assert retrieve(store, "other", "turnover", now=T0, hybrid=ranker) == []


def test_embedder_outage_falls_back_to_keyword() -> None:
    class Down:
        model, dim = "down", 4

        def embed(self, texts):
            raise ConnectionError("offline")

    _e, _ix, _r, store = setup()
    ranker = MemoryVectorRanker(VectorRanker(Down(), InMemoryVectorIndex()))
    got = retrieve(store, WS, "late orders", now=T0, hybrid=ranker)
    assert ids(got) == ids(retrieve(store, WS, "late orders", now=T0))  # same as keyword mode


def test_make_hybrid_builds_both_rankers_from_injected_parts() -> None:
    h = make_hybrid(embedder=FakeEmbedder(), index=InMemoryVectorIndex())
    assert h.memory is not None and h.schema is not None
