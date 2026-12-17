from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from dataworker.retrieval import (
    FakeEmbedder,
    HybridConfig,
    InMemoryVectorIndex,
    LabelledQuery,
    OpenAIEmbedder,
    VectorRanker,
    compare_retrievers,
    recall_at_k,
    reciprocal_rank_fusion,
)
from dataworker.retrieval.embedder import EmbeddingError
from dataworker.retrieval.vector import VectorRecord, cosine

# -- embedders ---------------------------------------------------------------------------------


def test_fake_embedder_is_deterministic_and_normalised() -> None:
    e = FakeEmbedder(dim=32)
    a, b = e.embed(["average order value", "average order value"])
    assert a == b
    assert sum(x * x for x in a) == pytest.approx(1.0)
    assert e.embed([""]) == [[0.0] * 32]


def test_fake_embedder_similarity_follows_shared_tokens() -> None:
    e = FakeEmbedder(dim=256, aliases={"income": "payment"})
    q, near, far = e.embed(["order payments", "payment per order", "seller city"])
    assert cosine(q, near) > 0.8 > cosine(q, far)
    assert cosine(*e.embed(["income", "payment"])) == pytest.approx(1.0)


class _Client:
    def __init__(self, fail_on: int | None = None) -> None:
        self.batches: list[list[str]] = []
        self.kwargs: list[dict] = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.kwargs.append(kw)
        self.batches.append(kw["input"])
        # answer out of order: the embedder must restore the input order
        rows = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 0.0, 1.0])
            for i, t in enumerate(kw["input"])
        ]
        return SimpleNamespace(data=list(reversed(rows)))


def test_openai_embedder_batches_and_keeps_order() -> None:
    client = _Client()
    e = OpenAIEmbedder(model="text-embedding-3-small", dim=3, batch_size=2, client=client)
    out = e.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(b) for b in client.batches] == [2, 2, 1]
    assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert client.kwargs[0]["dimensions"] == 3 and client.kwargs[0]["model"] == e.model


def test_openai_embedder_needs_a_key_and_never_shows_it(caplog) -> None:
    with pytest.raises(EmbeddingError):
        OpenAIEmbedder(api_key=None)
    secret = "sk-secret-value"
    e = OpenAIEmbedder(client=_Client(), api_key=secret)
    assert secret not in repr(e)


def test_openai_embedder_rejects_short_response() -> None:
    client = _Client()
    client.embeddings = SimpleNamespace(
        create=lambda **kw: SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])])
    )
    with pytest.raises(EmbeddingError):
        OpenAIEmbedder(client=client).embed(["a", "b"])


# -- vector index ------------------------------------------------------------------------------


def test_in_memory_index_cosine_scope_and_allowlist() -> None:
    ix = InMemoryVectorIndex()
    ix.upsert("w1", "n", [VectorRecord("x", [1, 0], "f"), VectorRecord("y", [0.6, 0.8], "f")])
    ix.upsert("w2", "n", [VectorRecord("z", [1, 0], "f")])
    assert [h.id for h in ix.query("w1", "n", [1, 0], 5)] == ["x", "y"]  # workspace scoped
    assert [h.id for h in ix.query("w1", "n", [1, 0], 5, ids=["y"])] == ["y"]
    assert ix.query("w1", "other", [1, 0], 5) == []
    ix.delete("w1", "n", ["x"])
    assert ix.fingerprints("w1", "n") == {"y": "f"}


# -- fusion ------------------------------------------------------------------------------------


def test_rrf_rewards_agreement_and_keeps_single_list_hits() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d"]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == "c"  # rank 3 + rank 1 beats rank 1 alone
    assert set(ids) == {"a", "b", "c", "d"}
    assert dict(fused)["a"] == pytest.approx(1 / 61)


def test_rrf_weights_and_duplicates() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a"], ["b"]], weights=[1.0, 2.0], k=10))
    assert fused["a"] == pytest.approx(1 / 11) and fused["b"] == pytest.approx(2 / 11)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 1.0])


# -- VectorRanker ------------------------------------------------------------------------------


def test_ranker_embeds_only_what_changed_and_evicts_the_rest() -> None:
    emb = FakeEmbedder(dim=128)
    ix = InMemoryVectorIndex()
    r = VectorRanker(emb, ix)
    r.sync("w", "n", {"a": "orders table", "b": "sellers table"})
    assert emb.calls == [2]
    r.sync("w", "n", {"a": "orders table", "b": "sellers table"})
    assert emb.calls == [2]  # nothing new
    r.sync("w", "n", {"a": "orders table", "c": "payments table"})
    assert emb.calls == [2, 1]
    assert set(ix.fingerprints("w", "n")) == {"a", "c"}  # b evicted


def test_ranker_applies_threshold_and_allowlist() -> None:
    r = VectorRanker(FakeEmbedder(dim=256), InMemoryVectorIndex(), HybridConfig(min_similarity=0.3))
    r.sync("w", "n", {"a": "order payment", "b": "seller city", "c": "payment type"})
    assert r.rank("w", "n", "payment") == ["a", "c"] or r.rank("w", "n", "payment") == ["c", "a"]
    assert "a" not in r.rank("w", "n", "payment", allowed=["b", "c"])


def test_ranker_degrades_to_empty_when_embedder_fails(caplog) -> None:
    class Boom:
        model, dim = "boom", 4

        def embed(self, texts):
            raise RuntimeError("secret sk-123 in message")

    r = VectorRanker(Boom(), InMemoryVectorIndex())
    with caplog.at_level(logging.WARNING):
        assert r.rank("w", "n", "q") == []
    assert "sk-123" not in caplog.text and "RuntimeError" in caplog.text


# -- recall@K ----------------------------------------------------------------------------------

LABELS = [
    LabelledQuery.of("q1", ["a", "b"]),
    LabelledQuery.of("q2", ["c"]),
    LabelledQuery.of("none", []),  # unlabeled queries are skipped
]


def test_recall_at_k() -> None:
    answers = {"q1": ["a", "x", "b"], "q2": ["x", "y", "c"]}

    def retrieve(q: str, k: int) -> list[str]:
        return answers.get(q, [])[:k]

    r1 = recall_at_k(retrieve, LABELS, 1)
    assert (r1.recall, r1.hit_rate, r1.n) == (0.25, 0.5, 2)
    r3 = recall_at_k(retrieve, LABELS, 3)
    assert (r3.recall, r3.hit_rate) == (1.0, 1.0) and r3.per_query == {"q1": 1.0, "q2": 1.0}
    with pytest.raises(ValueError):
        recall_at_k(retrieve, LABELS, 0)


def test_compare_retrievers_reports_each_at_every_k() -> None:
    good = lambda q, k: {"q1": ["a", "b"], "q2": ["c"]}.get(q, [])[:k]  # noqa: E731
    bad = lambda q, k: []  # noqa: E731
    rep = compare_retrievers({"keyword": bad, "hybrid": good}, LABELS, ks=(1, 2))
    assert rep["hybrid"][2].recall == 1.0 and rep["keyword"][2].recall == 0.0
    assert set(rep["hybrid"]) == {1, 2}
