from __future__ import annotations

import pytest

from dataworker.pipeline.config import PipelineConfig


def test_tool_retrieval_is_off_by_default() -> None:
    c = PipelineConfig()
    assert c.tool_retrieval is False and c.tool_retrieval_k == 8
    assert c.describe()["tool_retrieval"] is False


def test_tool_retrieval_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_TOOL_RETRIEVAL", "1")
    monkeypatch.setenv("PIPELINE_TOOL_RETRIEVAL_K", "5")
    c = PipelineConfig()
    assert c.tool_retrieval is True and c.tool_retrieval_k == 5


def test_tool_retrieval_k_is_validated() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(tool_retrieval_k=0)
