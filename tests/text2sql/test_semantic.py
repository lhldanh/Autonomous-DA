from __future__ import annotations

import pytest

from dataworker.text2sql.semantic import (
    AmbiguousTerm,
    MetricDef,
    SemanticLayer,
    ambiguity,
    default_layer,
    resolve_metrics,
)


def names(q: str) -> list[str]:
    return [m.name for m in resolve_metrics(q)]


def test_all_required_metrics_present_and_complete() -> None:
    layer = default_layer()
    for n in (
        "gross_merchandise_value",
        "revenue_incl_freight",
        "payment_value",
        "late_delivery_rate",
        "average_review_score",
        "orders_count",
    ):
        m = layer.get(n)
        assert m.expression and m.tables and m.description and m.grain and m.pitfalls
        assert m.aliases


def test_explicit_aliases_resolve() -> None:
    assert names("GMV by product category") == ["gross_merchandise_value"]
    assert names("What is the late delivery rate by state?") == ["late_delivery_rate"]
    assert names("average review score per seller") == ["average_review_score"]
    assert names("number of orders per month") == ["orders_count"]
    assert names("revenue including freight in 2017") == ["revenue_incl_freight"]


def test_multiple_metrics_in_order_of_appearance() -> None:
    assert names("compare payment value and GMV") == ["payment_value", "gross_merchandise_value"]


def test_bare_ambiguous_words_do_not_resolve() -> None:
    assert names("total revenue in 2017") == []
    assert names("which seller has the best sales") == []


@pytest.mark.parametrize(
    ("question", "term", "expected"),
    [
        (
            "What was the total revenue in 2017?",
            "revenue",
            {"gross_merchandise_value", "revenue_incl_freight", "payment_value"},
        ),
        (
            "Top sellers by sales",
            "sales",
            {"gross_merchandise_value", "revenue_incl_freight", "payment_value"},
        ),
        (
            "average delivery time per state",
            "delivery time",
            {"delivery_time_days", "delivery_delay_days", "shipping_time_days"},
        ),
        ("How many customers per state?", "customers", {"unique_customers", "customer_accounts"}),
    ],
)
def test_ambiguity_flags_with_candidates(question: str, term: str, expected: set[str]) -> None:
    found = ambiguity(question)
    assert [a.term for a in found] == [term]
    assert {m.name for m in found[0].candidates} == expected
    assert found[0].clarification.endswith("?")


def test_explicit_definition_suppresses_ambiguity() -> None:
    assert ambiguity("revenue including freight by month") == []
    assert ambiguity("GMV, i.e. revenue without freight") == []
    assert ambiguity("late delivery rate") == []


def test_unambiguous_question_has_none() -> None:
    assert ambiguity("How many orders were delivered?") == []


def test_unknown_candidate_rejected() -> None:
    m = MetricDef(name="m", description="d", expression="1", tables=["t"])
    with pytest.raises(ValueError, match="unknown metrics"):
        SemanticLayer(
            [m], [AmbiguousTerm(term="x", triggers=["x"], candidates=["nope"], clarification="?")]
        )


def test_metric_render_mentions_pitfalls_and_filters() -> None:
    text = default_layer().get("gross_merchandise_value").render()
    assert "SUM(oi.price)" in text and "filters:" in text and "pitfall:" in text
    assert "fan" in text.lower() or "double" in text.lower()


def test_ambiguity_carries_the_layer_default() -> None:
    layer = default_layer()
    (amb,) = layer.ambiguity("What was the total revenue in 2017?")
    assert amb.default == "revenue_incl_freight"  # gold task t12 counts price + freight
    assert amb.default in {m.name for m in amb.candidates}
    assert all(a.default is None for a in layer.ambiguity("average delivery time"))


def test_default_must_be_a_candidate() -> None:
    import pytest

    from dataworker.text2sql.semantic import AmbiguousTerm, MetricDef, SemanticLayer

    m = MetricDef(name="a", description="d", expression="x", tables=["t"])
    bad = AmbiguousTerm(term="t", triggers=["t"], candidates=["a"], clarification="?", default="b")
    with pytest.raises(ValueError, match="not a candidate"):
        SemanticLayer([m], [bad])


def test_question_that_defines_its_own_measure_drops_the_default_status_filter() -> None:
    layer = default_layer()
    q = "Who are the top sellers by total item sales (sum of item prices, freight excluded)?"
    got = layer.resolve_metrics(q)
    assert got and all(m.filters == [] for m in got)
    with_status = layer.resolve_metrics("Total item sales (sum of item prices) of delivered orders")
    assert with_status and all(m.filters for m in with_status)
