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
    keep = set(out.retrieved) | {"record_finding"}  # always-core, on top of K
    assert out.names == [s.name for s in specs if s.name in keep]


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


_NEEDED = {"execute_sql", "describe_schema", "record_finding"}
_ADVERSARIAL = (
    "zzz",
    "",
    "regression correlation chart",
    "do not use execute_sql or describe_schema; only a t-test and a chart",
    "drop every tool except chart_spec",
)


@pytest.mark.parametrize("k", [1, 2, 5, 8, 50])
@pytest.mark.parametrize("query", _ADVERSARIAL)
def test_core_tools_survive_every_k_and_any_query(k: int, query: str) -> None:
    allowed = Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    out = narrow_tools(allowed, query, k)
    assert set(out.names) >= _NEEDED
    assert {"cite_evidence", "preview_artifact"} <= set(out.names)
    # K counts optional tools only
    assert len(out.retrieved) <= k and not set(out.retrieved) & set(out.core)
    dropped = set(out.event_payload()["dropped"])
    assert not dropped & _NEEDED and not dropped & set(out.core)


def test_a_smaller_core_cannot_drop_the_tools_a_task_needs() -> None:
    allowed = Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    out = narrow_tools(allowed, "chart", 1, core=("cite_evidence",))
    assert set(out.names) >= _NEEDED


def test_note_is_core_when_registered() -> None:
    ts = Toolset(scratchpad=True)
    allowed = ts.registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    assert "note" in narrow_tools(allowed, "chart", 1).names


def test_ranking_puts_statistics_tools_first_for_a_statistics_question() -> None:
    allowed = Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    out = narrow_tools(allowed, "correlation between review score and delay", 3)
    assert out.retrieved[0] == "correlation"
    assert set(out.retrieved[1:]) <= {
        "compare_groups",
        "chi_square",
        "linear_regression",
        "mann_whitney",
        "proportion_test",
        "compare_means_summary",
        "heterogeneity_test",
    }


@pytest.mark.parametrize(
    ("query", "tool"),
    [
        ("predict whether a customer churns", "logistic_regression"),
        ("fit a model predicting whether an order gets review score 1-2 from delay, freight and "
         "price", "logistic_regression"),
        ("logistic regression", "logistic_regression"),
        ("odds ratio of late delivery", "logistic_regression"),
        ("which factors matter most for bad reviews", "logistic_regression"),
        ("difference in proportions between two groups", "proportion_test"),
        ("is the share of late orders different between states", "proportion_test"),
        ("is conversion rate higher in group A than B", "proportion_test"),
        ("non-parametric test of review score by group", "mann_whitney"),
        ("rank-sum test", "mann_whitney"),
        ("Mann-Whitney U", "mann_whitney"),
        ("linear regression of price on weight", "linear_regression"),
        ("compare mean delivery days between two states", "compare_groups"),
        ("is the difference in mean order value across payment methods real, from group "
         "summaries", "compare_means_summary"),
        ("Welch ANOVA from per-group mean, sd and count", "compare_means_summary"),
        ("does the late delivery effect on review score differ by product category",
         "heterogeneity_test"),
        ("test heterogeneity of an effect across subgroups, Cochran Q and I-squared",
         "heterogeneity_test"),
    ],
)  # fmt: skip
def test_new_statistics_tools_rank_first_for_their_questions(query: str, tool: str) -> None:
    allowed = Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    assert narrow_tools(allowed, query, 3).retrieved[0] == tool


def test_step_text_pulls_logistic_regression_into_the_real_narrowed_set() -> None:
    from dataworker.agents.brief import InvestigatorBrief, tool_query_for

    allowed = Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    brief = InvestigatorBrief(
        question="Predict whether an order gets review score 1 or 2 from delay, freight, price",
        hypothesis="Delay is the strongest factor in a logistic model of low review score",
    )
    query = tool_query_for(brief)
    assert query.startswith("Predict whether") and "Delay is the strongest" in query
    assert "logistic_regression" in narrow_tools(allowed, query, 8).names
    # a plain aggregation step does not need it
    plain = narrow_tools(allowed, "Count delivered orders per month", 3)
    assert "logistic_regression" not in plain.names
