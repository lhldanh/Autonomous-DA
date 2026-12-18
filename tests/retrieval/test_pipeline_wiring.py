from __future__ import annotations

from pathlib import Path

from dataworker.eval.offline import SimConnector, SimModel
from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.retrieval import FakeEmbedder, InMemoryVectorIndex, make_hybrid
from dataworker.text2sql import SchemaLinker


def _build(tmp_path: Path, config: PipelineConfig, **kw):
    return build_pipeline(
        run_id="r",
        connector=SimConnector(),
        chat_model_factory=lambda _c: SimModel(),
        artifact_store=LocalArtifactStore(tmp_path),
        config=config,
        **kw,
    )


def test_keyword_mode_leaves_the_linker_alone(tmp_path: Path) -> None:
    linker = SchemaLinker.for_olist()
    _build(tmp_path, PipelineConfig(llm_max_concurrency=0), linker=linker)
    assert linker.hybrid is None


def test_hybrid_mode_hands_the_schema_ranker_to_the_linker(tmp_path: Path) -> None:
    retrieval = make_hybrid(embedder=FakeEmbedder(), index=InMemoryVectorIndex())
    linker = SchemaLinker.for_olist()
    _build(
        tmp_path,
        PipelineConfig(retrieval_mode="hybrid", llm_max_concurrency=0),
        linker=linker,
        retrieval=retrieval,
    )
    assert linker.hybrid is not None
    assert linker.hybrid.scope.startswith("schema:")  # one scope per datasource


def test_an_explicit_linker_ranker_wins(tmp_path: Path) -> None:
    mine = make_hybrid(embedder=FakeEmbedder(), index=InMemoryVectorIndex()).schema
    linker = SchemaLinker.for_olist()
    linker.hybrid = mine
    other = make_hybrid(embedder=FakeEmbedder(), index=InMemoryVectorIndex())
    _build(
        tmp_path,
        PipelineConfig(retrieval_mode="hybrid", llm_max_concurrency=0),
        linker=linker,
        retrieval=other,
    )
    assert linker.hybrid is mine
