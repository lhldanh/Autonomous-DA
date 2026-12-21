from __future__ import annotations

import pytest

from dataworker.context import DEFAULT_BUDGETS
from dataworker.pipeline.config import PipelineConfig


def test_default_pipeline_config_gives_the_default_budgets() -> None:
    assert PipelineConfig().context_budgets() == DEFAULT_BUDGETS


def test_every_section_budget_is_configurable_in_code_and_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_CONTEXT_SCHEMA_TOKENS", "123")
    cfg = PipelineConfig(context_findings_tokens=77, context_last_k_tool_results=2)
    b = cfg.context_budgets()
    assert (b.schema, b.findings, b.last_k_tool_results) == (123, 77, 2)
    assert b.objective == DEFAULT_BUDGETS.objective


def test_budgets_are_validated() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(context_objective_tokens=0)
