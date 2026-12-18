from __future__ import annotations

from decimal import Decimal

from dataworker.pipeline.report import (
    build_markdown_report,
    claims_text,
    format_value,
    llm_latency_lines,
    refuted_lines,
    summarize_result,
)
from dataworker.planning import HypothesisStatus, StepStatus, mark_hypothesis, mark_step
from tests.planning.helpers import small_tree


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


# -- the report's "Key results" preview ------------------------------------------------------
def _report_for(rows: int) -> str:
    import polars as pl

    from dataworker.pipeline.report import build_markdown_report, load_evidence
    from dataworker.planning import Hypothesis, PlanStep, PlanTree, StepStatus

    class Prov:
        normalized_sql = "SELECT 1"
        row_count = rows
        truncated = False
        elapsed_ms = 1

    class Store:
        def read_provenance(self, aid):
            return Prov()

        def read_table(self, aid):
            return pl.DataFrame(
                {"month": [f"2023-{i:02d}" for i in range(1, rows + 1)], "n": range(rows)}
            )

    step = PlanStep(
        id="s1",
        hypothesis_id="h1",
        description="monthly",
        status=StepStatus.DONE,
        artifact_ids=["a1"],
    )
    tree = PlanTree(rev=1, hypotheses=[Hypothesis(id="h1", statement="x")], steps=[step])
    evidence, _ = load_evidence(tree, Store())  # type: ignore[arg-type]
    return build_markdown_report("q", tree, evidence)


def test_a_table_of_up_to_15_rows_is_shown_whole():
    md = _report_for(12)
    assert "| 2023-12 | 11 |" in md and "showing" not in md and "first ones" not in md


def test_a_larger_table_is_capped_and_says_how_many_rows_are_shown():
    md = _report_for(40)
    assert "| 2023-05 | 4 |" in md and "| 2023-06 |" not in md
    assert "(showing 5 of 40 rows)" in md


def refuted_tree():
    t = mark_hypothesis(small_tree(), "h1", HypothesisStatus.REFUTED)
    t = mark_step(t, "s1", StepStatus.RUNNING)
    return mark_step(t, "s1", StepStatus.DONE, result_summary_id="f-abc123")


def test_a_refuted_hypothesis_is_reported_as_a_result_with_its_evidence():
    text = build_markdown_report("o", refuted_tree(), [])
    assert "- Refuted: statement of h1 (evidence f-abc123) [" in text
    assert "- statement of h2 [" in text  # open ones are listed as before
    assert refuted_lines(refuted_tree()) == ["Refuted: statement of h1 (evidence f-abc123)"]
    assert refuted_lines(small_tree()) == [] and refuted_lines(None) == []
