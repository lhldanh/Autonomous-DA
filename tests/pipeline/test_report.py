from __future__ import annotations

from decimal import Decimal

from dataworker.pipeline.report import (
    claims_text,
    format_value,
    llm_latency_lines,
    summarize_result,
)


def test_format_value():
    assert format_value(1234567) == "1,234,567"
    assert format_value(4.29512) == "4.30" and format_value(0.123456) == "0.1235"
    assert format_value(12.0) == "12" and format_value(None) == ""
    assert format_value(Decimal("1234.5")) == "1,234.50" and format_value(98.7654) == "98.77"
    # strings are never read as numbers: typing happens once, in the executor (declared type)
    assert format_value("007") == "007" and format_value("SP") == "SP"
    assert format_value("1310") == "1310" and format_value("98.7654") == "98.7654"


def test_summary_carries_columns_and_rows_within_the_cap():
    cols = ["state", "avg_score"]
    head = [["SP", 4.2951], ["RJ", 3.9], ["MG", 4.1], ["BA", 3.8], ["RS", 4.0], ["PR", 4.5]]
    s = summarize_result(cols, head[:5], 27)
    assert (
        s
        == "27 rows [state, avg_score]: (SP, 4.30); (RJ, 3.90); (MG, 4.10); (BA, 3.80); (RS, 4) ..."
    )
    assert summarize_result(cols, head, 6, max_chars=60).endswith(" ...")  # whole rows only
    assert len(summarize_result(cols, head, 6, max_chars=60)) <= 60
    assert summarize_result(cols, [["SP", 4.2951]], 1) == "state=SP, avg_score=4.30"
    assert summarize_result(cols, [], 0) == "no rows"


def test_claims_text_drops_plan_wording_sql_and_run_sections():
    md = (
        "# Report: last 30 days\n\n## Findings\n\n1. **Top 5 states** - 3 rows (`r1.s1`)\n\n"
        "## Hypotheses investigated\n\n- H with 99 in it\n\n## SQL used\n\n### s\n\n"
        "```sql\nSELECT 1\n```\n_12 ms_\n\n## Caveats\n\n- 77\n\n## Run\n\n- tokens: 500\n"
    )
    text = claims_text(md)
    assert "3 rows" in text
    for gone in ("30", "Top 5", "99", "12 ms", "77", "500"):
        assert gone not in text


def test_latency_lines_group_by_caller():
    lines = llm_latency_lines([("plan", 129_400), ("text2sql", 4_100), ("text2sql", 3_900)])
    assert lines == [
        "LLM latency, plan: 1 call(s), 129.4 s",
        "LLM latency, text2sql: 2 call(s), 4.1 s, 3.9 s",
    ]
