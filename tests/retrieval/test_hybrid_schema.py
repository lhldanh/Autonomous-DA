from __future__ import annotations

from dataworker.pipeline.config import PipelineConfig
from dataworker.retrieval import (
    FakeEmbedder,
    InMemoryVectorIndex,
    SchemaVectorRanker,
    VectorRanker,
    make_hybrid,
)
from dataworker.text2sql import SchemaLinker
from dataworker.text2sql.linking import CatalogDescriptions, SchemaIndex
from dataworker.text2sql.retrieval_v2 import make_linker

# made-up words: no synonym or lexical match anywhere; the fake embedder maps them to schema words
ALIASES = {"zorp": "payment", "gizmo": "seller"}
QUESTION = "zorp by gizmo"


def ranker() -> SchemaVectorRanker:
    return SchemaVectorRanker(
        VectorRanker(FakeEmbedder(dim=512, aliases=ALIASES), InMemoryVectorIndex())
    )


def test_default_is_keyword_only() -> None:
    assert PipelineConfig().retrieval_mode == "keyword"
    assert SchemaLinker.for_olist().hybrid is None
    assert make_linker("v2").hybrid is None  # type: ignore[union-attr]


def test_pipeline_config_reads_the_mode_from_env(monkeypatch) -> None:
    monkeypatch.setenv("PIPELINE_RETRIEVAL_MODE", "hybrid")
    assert PipelineConfig().retrieval_mode == "hybrid"


def test_v1_hybrid_adds_tables_keyword_search_cannot_find() -> None:
    base = SchemaLinker.for_olist()
    hyb = SchemaLinker(SchemaIndex(CatalogDescriptions.olist()), hybrid=ranker())
    assert "order_payments" not in base.link(QUESTION).table_names
    got = hyb.link(QUESTION)
    assert "order_payments" in got.table_names
    assert any(t.reason.startswith("rrf=") for t in got.tables)


def test_v1_hybrid_keeps_lexical_hits() -> None:
    hyb = SchemaLinker(SchemaIndex(CatalogDescriptions.olist()), hybrid=ranker())
    got = hyb.link("number of orders per customer state")
    assert {"orders", "customers"} <= set(got.table_names)


def test_v1_hybrid_embeds_the_schema_once() -> None:
    emb = FakeEmbedder(dim=64, aliases=ALIASES)
    r = SchemaVectorRanker(VectorRanker(emb, InMemoryVectorIndex()))
    hyb = SchemaLinker(SchemaIndex(CatalogDescriptions.olist()), hybrid=r)
    hyb.link(QUESTION)
    n = len(emb.calls)
    hyb.link("average payment value")
    assert emb.calls[n:] == [1, 1]  # one query embedding per rank call, no re-indexing


def test_v2_hybrid_fills_seed_slots_with_vector_tables() -> None:
    base = make_linker("v2")
    hyb = make_linker("v2", hybrid=ranker())
    assert "order_payments" not in base.link(QUESTION).table_names
    assert "order_payments" in hyb.link(QUESTION).table_names


def test_v2_hybrid_never_removes_keyword_seeds() -> None:
    base = make_linker("v2")
    hyb = make_linker("v2", hybrid=ranker())
    q = "average review score per product category"
    assert set(base.link(q).table_names) <= set(hyb.link(q).table_names)


def test_a_dead_embedder_leaves_the_keyword_slice_unchanged() -> None:
    class Down:
        model, dim = "down", 4

        def embed(self, texts):
            raise ConnectionError

    dead = SchemaVectorRanker(VectorRanker(Down(), InMemoryVectorIndex()))
    q = "number of orders per customer state"
    assert (
        SchemaLinker(SchemaIndex(CatalogDescriptions.olist()), hybrid=dead).link(q).table_names
        == SchemaLinker.for_olist().link(q).table_names
    )


def test_make_hybrid_ranker_plugs_into_a_linker() -> None:
    h = make_hybrid(embedder=FakeEmbedder(dim=512, aliases=ALIASES), index=InMemoryVectorIndex())
    linker = SchemaLinker(SchemaIndex(CatalogDescriptions.olist()), hybrid=h.schema)
    assert "order_payments" in linker.link(QUESTION).table_names


def test_a_ranker_resyncs_when_another_one_rewrote_the_shared_scope() -> None:
    """Two datasources share the default `schema` scope and a table name. The first ranker must
    not trust its own 'already synced' note after the second one replaced the rows."""
    emb = FakeEmbedder(dim=128, aliases={"zorp": "payment", "gizmo": "seller"})
    index = InMemoryVectorIndex()
    a = SchemaVectorRanker(VectorRanker(emb, index))
    b = SchemaVectorRanker(VectorRanker(emb, index))
    docs_a = {"t": "payment amounts", "u": "customer address"}
    docs_b = {"t": "seller warehouse stock", "v": "shipping"}
    assert a.rank("table", docs_a, "zorp")[:1] == ["t"]
    b.rank("table", docs_b, "gizmo")  # replaces the scope: `t` now holds b's text, `u` is gone
    assert a.rank("table", docs_a, "zorp")[:1] == ["t"]  # a's own text again, not b's
    assert a.rank("table", docs_a, "customer address")[:1] == ["u"]
