"""The builder driven by the real text2sql prompt builders and findings/observations."""

from __future__ import annotations

import json

import pytest

from dataworker.context import (
    ContextBuilder,
    ContextInputs,
    LedgerEntry,
    compact_table,
    standard_sections,
)
from dataworker.context.adapters import text2sql_inputs
from dataworker.context.layout import SECTION_ORDER
from dataworker.text2sql.fewshot import FewShotStore
from dataworker.text2sql.linking import SchemaLinker
from dataworker.text2sql.prompts import SYSTEM_PROMPT, ErrorContext, build_messages
from dataworker.text2sql.semantic import default_layer

QUESTION = "What was the average review score of late delivered orders by customer state?"
ART = "art-0123456789abcdef0123"


@pytest.fixture(scope="module")
def parts():  # type: ignore[no-untyped-def]
    schema = SchemaLinker.for_olist().link(QUESTION)
    metrics = default_layer().resolve_metrics("average review score and late delivery rate")
    examples = FewShotStore.load().select(QUESTION, n=3)
    err = ErrorContext(
        "SELECT avg(review_scor) FROM order_reviews", "no such column", "unknown_column"
    )
    return schema, metrics, examples, err


def test_roomy_budget_keeps_everything_and_matches_system_prompt(parts) -> None:  # type: ignore[no-untyped-def]
    schema, metrics, examples, err = parts
    inputs = text2sql_inputs(QUESTION, schema, metrics=metrics, examples=examples, error=err)
    built = ContextBuilder(50_000).build(standard_sections(inputs))
    msgs = built.as_chat_messages()
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT.strip()
    user = msgs[1]["content"]
    assert QUESTION in user
    for t in schema.table_names:
        assert f"CREATE TABLE {t}" in user
    for m in metrics:
        assert m.name in user
    for e in examples:
        assert e.sql in user
    assert "review_scor" in user and "unknown_column" in user
    assert built.report.dropped == () and built.report.compacted == ()
    # same ingredients as the unbudgeted builder
    ref = build_messages(QUESTION, schema, metrics=metrics, examples=examples, error=err)
    assert ref[0]["content"].strip() == msgs[0]["content"]
    assert len(user) <= len(ref[1]["content"]) + 200


@pytest.mark.parametrize("budget", [1800, 2500, 3500, 6000])
def test_tight_budgets_hold_and_shed_low_value_first(budget: int, parts) -> None:  # type: ignore[no-untyped-def]
    schema, metrics, examples, err = parts
    inputs = text2sql_inputs(QUESTION, schema, metrics=metrics, examples=examples, error=err)
    inputs.findings = [LedgerEntry(f"finding {i} " * 10, (ART,), id=f"f{i}") for i in range(12)]
    inputs.tool_results = [
        compact_table(["a", "b"], [(i, i * 2)] * 30, artifact_ids=[f"art-{i:020x}"])
        for i in range(8)
    ]
    inputs.plan_outline = "plan rev 1\n" + "H h1 [open] check late orders\n" * 40
    b = ContextBuilder(budget)
    built = b.build(standard_sections(inputs))
    assert built.report.total_tokens <= budget
    real = sum(b.counter.count(m.content) + b.message_overhead for m in built.messages)
    assert real == built.report.total_tokens
    names = [s.name for s in built.report.sections]
    assert tuple(names) == SECTION_ORDER
    status = {s.name: s.status for s in built.report.sections}
    assert status["system_rules"] == "kept" and status["objective"] != "dropped"
    assert status["schema"] != "dropped"
    assert status["error_context"] != "dropped"  # a repair attempt keeps its error
    if budget <= 2500:
        assert status["few_shot"] in ("compacted", "dropped")
    json.dumps(built.report.to_event())


def test_overflow_when_system_prompt_alone_does_not_fit(parts) -> None:  # type: ignore[no-untyped-def]
    from dataworker.context import ContextOverflow

    schema, *_ = parts
    sections = standard_sections(text2sql_inputs(QUESTION, schema))
    with pytest.raises(ContextOverflow, match="system_rules"):
        ContextBuilder(300).build(sections)


def test_pre_rendered_schema_text_is_elided(parts) -> None:  # type: ignore[no-untyped-def]
    schema, *_ = parts
    inputs = ContextInputs(system_rules="rules", objective="q", schema=schema.render())
    built = ContextBuilder(400).build(standard_sections(inputs))
    assert built.report.total_tokens <= 400
    assert "elided" in built.messages[1].content
