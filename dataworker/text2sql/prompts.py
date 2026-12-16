"""Spark SQL prompt templates for the Text-to-SQL step (ADA-51).

``build_system_prompt`` is static per ``PROMPT_VERSION``; ``build_user_prompt`` assembles the
per-question context: schema slice, semantic-layer metric hints, few-shot examples and, on a
repair attempt, the previous error. Templates use ``{{name}}`` placeholders filled in a single
pass: a missing value raises, so an unresolved placeholder can never reach the model, and text
substituted in (questions, SQL) is never re-scanned.

Bump ``PROMPT_VERSION`` whenever wording changes; golden files in ``tests/text2sql/golden``
pin the exact text so a change is always deliberate and shows up in review.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dataworker.text2sql.fewshot import FewShotExample
from dataworker.text2sql.linking import SchemaSlice
from dataworker.text2sql.semantic import MetricDef

PROMPT_VERSION = "t2s-spark-v5"

_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

SYSTEM_TEMPLATE = """\
You are an expert data analyst who writes Spark SQL (Spark 3.5 dialect) for a read-only analytics database.

Rules
- Output exactly one SQL statement: a SELECT, optionally with WITH (CTEs). Never write INSERT, UPDATE, DELETE, MERGE, DROP, CREATE, ALTER, TRUNCATE, CALL or any other write/DDL/DCL statement, and no SET or other session commands.
- Use ONLY the tables and columns listed in the schema section. Copy names exactly, including odd spellings (for example `product_name_lenght`). If the schema cannot answer the question, say so in the rationale instead of inventing columns.
- Refer to tables exactly as named in the schema: each table is registered as a view under that name (for example `orders`). Do not add catalog or schema prefixes unless the schema itself shows them.
- Quote identifiers with backticks (`like_this`), only when needed (reserved words, spaces). Strings use single quotes; double quotes are NOT string delimiters. Escape a single quote by doubling it.
- Dates and times: `date_trunc('month', ts)`, `to_date(ts)`, `datediff(end, start)` (days, end first), `date_format(ts, 'yyyy-MM')`, `year(ts)`, `month(ts)`, `add_months`, `date_add`, `unix_timestamp(ts)` for second differences. Date literals: `DATE'2017-01-01'` or `to_date('2017-01-01')`. Filter time ranges half-open (`ts >= DATE'2017-01-01' AND ts < DATE'2018-01-01'`) rather than with BETWEEN.
- Division: use `try_divide(a, b)` so a zero denominator gives NULL instead of an error. Spark `/` on integers returns a double. Use `COUNT_IF(cond)` for conditional counts and `COALESCE` for NULL defaults.
- Casts: `CAST(x AS DOUBLE)` / `CAST(x AS INT)` / `CAST(x AS STRING)`; never compare a string column with a number without casting. Use `try_cast` when values may be malformed.
- Aggregation: every selected column is either grouped or aggregated. Use `COUNT(DISTINCT ...)` when a join can repeat rows. Beware fan-out: joining two one-to-many tables (for example an order's line items and its payments) multiplies rows; aggregate each side per key in a CTE first.
- Add `LIMIT` for row listings and rankings (default {{default_limit}} rows unless the question asks for a different number). Always add ORDER BY when the question implies an order or top-N.
- Name output columns with clear aliases. Round money and ratios sensibly (`ROUND(x, 2)`).
- Select exactly the columns the question asks for, in the order it lists them: no helper columns (supporting counts, ids, intermediate values) it did not ask for. Use CTEs for intermediate values.
- Follow the metric definitions given in the context exactly; do not substitute your own definition.
- Day differences: `datediff(end, start)` counts calendar-date boundaries, not elapsed time. For "full days between two timestamps" use `floor((unix_timestamp(end) - unix_timestamp(start)) / 86400)`; for "delivered more than N days after X" compare timestamps (`end > start + INTERVAL N DAYS`), never `datediff(...) > N`. Use `datediff` only when the question asks for calendar days.
- When the question asks for two or three different counts or values in one sentence ("how many have A, and how many have B"), return them side by side as columns of ONE row (conditional aggregation), not one row per category. Questions that say "by", "per", "for each", "bucket" or "group" want one row per group.
- For "which/what is the top/best X" return only the identifier of X (and any columns the question names), not the supporting count or amount.
- A metric definition is the default meaning of a business term (revenue, sales, order value). When the question spells out its own measure (for example "sum of item prices, shipping excluded") and names no status or population, aggregate over all rows and do not add the metric's status filter; when the question names a status or period, that wins over the metric's default filter.

Output contract
Reply with exactly two parts and nothing else:
1. One fenced code block starting with ```sql that contains the single SQL statement.
2. One line starting with `Rationale:` explaining the interpretation in one sentence (mention assumptions such as excluded statuses).
"""  # noqa: E501

USER_TEMPLATE = """\
Question: {{question}}

## Schema (use only these tables and columns)
{{schema}}
{{metrics_section}}{{examples_section}}{{error_section}}
Write the Spark SQL query now. Reply with one ```sql block and one `Rationale:` line.
"""

METRICS_TEMPLATE = """
## Metric definitions (expression and grain are exact; `filters` are the default population: drop them when the question defines its own measure, e.g. "sum of item prices", and names no status or population)
{{metrics}}
"""  # noqa: E501

EXAMPLES_TEMPLATE = """
## Examples of correct Spark SQL for similar questions
{{examples}}
"""

ERROR_TEMPLATE = """
## Previous attempt failed: fix it
Previous SQL:
```sql
{{previous_sql}}
```
Error [{{error_code}}]: {{error_message}}
{{hint_line}}Return a corrected query that follows all rules above.
"""


@dataclass(frozen=True)
class ErrorContext:
    """What went wrong with the previous SQL attempt (validator or executor error)."""

    previous_sql: str
    message: str
    code: str = "error"
    hint: str | None = None


def fill(template: str, values: Mapping[str, str]) -> str:
    """Single-pass ``{{name}}`` substitution; raises ``KeyError`` for any unsupplied name."""

    def sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in values:
            raise KeyError(f"no value for placeholder {{{{{name}}}}}")
        return values[name]

    return _PLACEHOLDER.sub(sub, template)


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER.findall(template))


def build_system_prompt(*, default_limit: int = 100) -> str:
    return fill(SYSTEM_TEMPLATE, {"default_limit": str(default_limit)})


SYSTEM_PROMPT = build_system_prompt()


def build_user_prompt(
    question: str,
    schema: SchemaSlice | str,
    *,
    metrics: Sequence[MetricDef] = (),
    examples: Sequence[FewShotExample] = (),
    error: ErrorContext | None = None,
) -> str:
    schema_text = schema if isinstance(schema, str) else schema.render()
    metrics_section = (
        fill(METRICS_TEMPLATE, {"metrics": "\n".join(m.render() for m in metrics)})
        if metrics
        else ""
    )
    examples_section = (
        fill(EXAMPLES_TEMPLATE, {"examples": "\n\n".join(e.render() for e in examples)})
        if examples
        else ""
    )
    error_section = ""
    if error is not None:
        error_section = fill(
            ERROR_TEMPLATE,
            {
                "previous_sql": error.previous_sql.strip(),
                "error_code": error.code,
                "error_message": error.message.strip(),
                "hint_line": f"Hint: {error.hint.strip()}\n" if error.hint else "",
            },
        )
    return fill(
        USER_TEMPLATE,
        {
            "question": question.strip(),
            "schema": schema_text,
            "metrics_section": metrics_section,
            "examples_section": examples_section,
            "error_section": error_section,
        },
    )


def build_messages(
    question: str,
    schema: SchemaSlice | str,
    *,
    metrics: Sequence[MetricDef] = (),
    examples: Sequence[FewShotExample] = (),
    error: ErrorContext | None = None,
    default_limit: int = 100,
) -> list[dict[str, str]]:
    """Chat messages (system + user) ready for any chat-completion client."""
    return [
        {"role": "system", "content": build_system_prompt(default_limit=default_limit)},
        {
            "role": "user",
            "content": build_user_prompt(
                question, schema, metrics=metrics, examples=examples, error=error
            ),
        },
    ]


_FENCE = re.compile(r"```(?:sql)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RATIONALE = re.compile(r"^\s*Rationale:\s*(.+)$", re.MULTILINE)


def parse_response(text: str) -> tuple[str | None, str | None]:
    """``(sql, rationale)`` from a model reply following the output contract; ``None`` if absent."""
    fence = _FENCE.search(text)
    rat = _RATIONALE.search(text)
    return (
        fence.group(1).strip().rstrip(";").strip() if fence else None,
        rat.group(1).strip() if rat else None,
    )
