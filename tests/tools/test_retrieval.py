"""Tool retrieval (ADA-274): ranking, allowlist intersection, core set, token metrics."""

from __future__ import annotations

import pytest

from dataworker.orchestrator.phases import Phase
from dataworker.tools import (
    Agent,
    ToolRetriever,
    narrow_tools,
    spec_prompt_tokens,
    tool_spec_tokens,
)
from dataworker.tools.retrieval import tokenize
from tests.tools.helpers import make_spec
from tests.tools.toolset_env import Toolset


@pytest.fixture(scope="module")
def specs():
    return [
        make_spec("run_regression", description="Fit a linear regression of a metric on drivers."),
        make_spec(
            "sample_rows", description="Read a few rows of a table.", examples=("peek at orders",)
        ),
        make_spec("record_finding", description="Record one conclusion in the ledger."),
        make_spec("compare_groups", description="Compare means between groups with a t-test."),
    ]


def test_tokenize_splits_stems_and_drops_stop_words() -> None:
    assert tokenize("sample_tables of the joins") == ["sample", "table", "join"]


def test_search_ranks_by_relevance_and_is_deterministic(specs) -> None:
    r = ToolRetriever(specs)
    hits = r.search("linear regression of revenue", 3)
    assert hits[0].name == "run_regression"
    assert r.search("linear regression of revenue", 3) == hits
    assert all(h.score > 0 for h in hits)


def test_examples_are_indexed(specs) -> None:
    assert ToolRetriever(specs).search("peek orders", 1)[0].name == "sample_rows"


def test_search_empty_query_or_k_returns_nothing(specs) -> None:
    r = ToolRetriever(specs)
    assert r.search("", 3) == [] and r.search("the of a", 3) == []
    assert r.search("regression", 0) == []


def test_search_only_restricts_candidates(specs) -> None:
    r = ToolRetriever(specs)
    assert [h.name for h in r.search("regression", 5, only={"sample_rows"})] == []


def test_narrow_never_returns_a_tool_outside_the_allowlist(specs) -> None:
    allowed = [s for s in specs if s.name != "run_regression"]
    out = narrow_tools(allowed, "linear regression", 5)
    assert "run_regression" not in out.names
    assert set(out.names) <= {s.name for s in allowed}
    # the retriever was built over the *full* list on purpose
    out2 = narrow_tools(allowed, "linear regression", 5, retriever=ToolRetriever(specs))
    assert "run_regression" not in out2.names


def test_narrow_keeps_core_even_without_a_query_match(specs) -> None:
    out = narrow_tools(specs, "zzz unknown words", 2)
    assert out.names == ["record_finding"] and out.retrieved == ()


def test_narrow_core_must_be_allowed_to_appear(specs) -> None:
    allowed = [s for s in specs if s.name != "record_finding"]
    assert "record_finding" not in narrow_tools(allowed, "regression", 2).names


def test_narrow_caps_retrieved_at_k_and_keeps_allowlist_order(specs) -> None:
    out = narrow_tools(specs, "regression groups table rows", 2, core=())
    assert len(out.retrieved) == 2
    assert out.names == [s.name for s in specs if s.name in out.retrieved]


def test_event_payload_and_token_metrics(specs) -> None:
    out = narrow_tools(specs, "regression", 1)
    p = out.event_payload()
    assert p["kind"] == "tool_narrowing" and p["k"] == 1
    assert p["selected"] == out.names and set(p["dropped"]) == {"sample_rows", "compare_groups"}
    assert out.tokens_before == spec_prompt_tokens(specs) > out.tokens_after > 0
    assert out.tokens_saved == out.tokens_before - out.tokens_after
    assert tool_spec_tokens(specs[0]) > 0


def test_full_toolset_retrieval_shrinks_the_prompt_and_finds_the_right_tool() -> None:
    ts = Toolset()
    allowed = ts.registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    out = narrow_tools(allowed, "What is the correlation between price and freight?", 6)
    assert "correlation" in out.names and "record_finding" in out.names
    assert out.tokens_after < out.tokens_before // 2
    assert set(out.names) <= {s.name for s in allowed}
