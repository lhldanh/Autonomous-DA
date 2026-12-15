from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from dataworker.text2sql.fewshot import FewShotStore
from dataworker.text2sql.linking import SchemaLinker
from dataworker.text2sql.prompts import (
    ERROR_TEMPLATE,
    EXAMPLES_TEMPLATE,
    METRICS_TEMPLATE,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    SYSTEM_TEMPLATE,
    USER_TEMPLATE,
    ErrorContext,
    build_messages,
    build_system_prompt,
    build_user_prompt,
    fill,
    parse_response,
    placeholders,
)
from dataworker.text2sql.semantic import default_layer

GOLDEN = Path(__file__).parent / "golden"
QUESTION = "What was the average review score of late delivered orders by customer state?"


def check_golden(name: str, text: str) -> None:
    path = GOLDEN / name
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(text, encoding="utf-8")
    assert path.read_text(encoding="utf-8") == text, (
        f"{name} differs; if intended bump PROMPT_VERSION and run UPDATE_GOLDEN=1 pytest"
    )


@pytest.fixture(scope="module")
def basic_prompt() -> str:
    schema = SchemaLinker.for_olist().link(QUESTION)
    return build_user_prompt(QUESTION, schema)


@pytest.fixture(scope="module")
def full_prompt() -> str:
    schema = SchemaLinker.for_olist().link(QUESTION)
    metrics = default_layer().resolve_metrics("average review score and late delivery rate")
    examples = FewShotStore.load().select(QUESTION, n=2)
    err = ErrorContext(
        previous_sql="SELECT avg(review_scor) FROM order_reviews",
        message="column review_scor not found",
        code="unknown_column",
        hint="Did you mean review_score?",
    )
    return build_user_prompt(QUESTION, schema, metrics=metrics, examples=examples, error=err)


def test_version_is_pinned() -> None:
    assert re.fullmatch(r"t2s-spark-v\d+", PROMPT_VERSION)


def test_system_prompt_golden() -> None:
    check_golden("system_prompt.txt", f"# {PROMPT_VERSION}\n{SYSTEM_PROMPT}")


def test_user_prompt_golden(basic_prompt: str, full_prompt: str) -> None:
    check_golden("user_basic.txt", f"# {PROMPT_VERSION}\n{basic_prompt}")
    check_golden("user_full.txt", f"# {PROMPT_VERSION}\n{full_prompt}")


def test_system_prompt_covers_spark_guidance() -> None:
    for needle in (
        "date_trunc",
        "datediff",
        "to_date",
        "date_format",
        "try_divide",
        "backtick",
        "LIMIT",
        "Never write INSERT",
        "ONLY the tables and columns",
        "```sql",
        "Rationale:",
        "fan-out",
    ):
        assert needle in SYSTEM_PROMPT, needle


def test_no_unresolved_placeholders(basic_prompt: str, full_prompt: str) -> None:
    for text in (SYSTEM_PROMPT, basic_prompt, full_prompt):
        assert "{{" not in text and "}}" not in text


def test_template_placeholders_are_all_supplied() -> None:
    assert placeholders(SYSTEM_TEMPLATE) == {"default_limit"}
    assert placeholders(USER_TEMPLATE) == {
        "question",
        "schema",
        "metrics_section",
        "examples_section",
        "error_section",
    }
    assert placeholders(METRICS_TEMPLATE) == {"metrics"}
    assert placeholders(EXAMPLES_TEMPLATE) == {"examples"}
    assert placeholders(ERROR_TEMPLATE) == {
        "previous_sql",
        "error_code",
        "error_message",
        "hint_line",
    }


def test_fill_raises_on_missing_and_does_not_rescan_values() -> None:
    with pytest.raises(KeyError):
        fill("hello {{name}}", {})
    assert fill("{{a}}", {"a": "{{b}}"}) == "{{b}}"


def test_optional_sections_omitted(basic_prompt: str) -> None:
    assert "Metric definitions" not in basic_prompt
    assert "Examples of correct" not in basic_prompt
    assert "Previous attempt failed" not in basic_prompt
    assert QUESTION in basic_prompt and "CREATE TABLE orders" in basic_prompt


def test_full_prompt_has_all_sections(full_prompt: str) -> None:
    assert "## Metric definitions" in full_prompt
    assert "late_delivery_rate" in full_prompt
    assert "## Examples of correct Spark SQL" in full_prompt
    assert "Hint: Did you mean review_score?" in full_prompt
    assert full_prompt.index("Schema") < full_prompt.index("Metric") < full_prompt.index("Examples")


def test_default_limit_is_configurable() -> None:
    assert "default 25 rows" in build_system_prompt(default_limit=25)


def test_build_messages_roles() -> None:
    msgs = build_messages("q", "CREATE TABLE t (a INT);")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "CREATE TABLE t" in msgs[1]["content"]


def test_parse_response_follows_contract() -> None:
    sql, why = parse_response("```sql\nSELECT 1;\n```\nRationale: trivially one.")
    assert sql == "SELECT 1" and why == "trivially one."
    assert parse_response("no code here") == (None, None)
