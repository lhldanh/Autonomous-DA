"""The partial report names the real stop cause, lists every successful SQL call, merges
duplicate error lines and prints no empty section."""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore, Provenance
from dataworker.orchestrator import BudgetReason, GraphState
from dataworker.orchestrator.report import build_partial_report, merge_errors, stop_headline
from dataworker.pipeline.events import emit
from dataworker.pipeline.report import build_sql_section, load_sql_calls


def test_retries_headline_follows_the_real_cause() -> None:
    rejected = ["finding f-1: grounding: number 9 not in the evidence"]
    assert "rejected by verification" in stop_headline(BudgetReason.RETRIES, rejected)
    stopped = ["investigator stopped early: token_budget"]
    text = stop_headline(BudgetReason.RETRIES, stopped, ["s2 (orders by month)"])
    assert "failed to produce findings" in text and "s2 (orders by month)" in text
    assert "verification kept failing" not in text
    assert stop_headline(BudgetReason.TOKENS) == "the token budget was used up"
    assert stop_headline(BudgetReason.TIME) == "the wall-clock budget was used up"
    assert "cost_budget_exhausted" in stop_headline(BudgetReason.COST)
    assert stop_headline(BudgetReason.TOKENS, cancelled=True) == "the run was cancelled"


def test_errors_merge_into_one_line_per_cause() -> None:
    assert merge_errors(
        ["investigator stopped early: token_budget", "investigator recorded no findings"]
    ) == ["investigator stopped early: token_budget"]
    merged = merge_errors(["no findings to verify", "no new findings since the rejected ones"])
    assert len(merged) == 1
    assert merge_errors(["a", "a", "b"]) == ["a", "b"]


def test_no_empty_headings() -> None:
    state = GraphState(objective="o", errors=["x", "x"])
    text = build_partial_report(state, BudgetReason.TOKENS)
    assert "No findings were recorded." in text
    for heading in ("## Findings so far", "## Usage"):
        assert heading not in text
    assert text.count("- x") == 1
    assert "## Not done" in text  # phases were never completed


def _prov(sql: str) -> Provenance:
    return Provenance(
        normalized_sql=sql,
        original_sql_sha256=str(abs(hash(sql))),
        connector_kind="duckdb",
        dialect="duckdb",
        tables=["t"],
        columns=["n"],
        started_at="2026-01-01T00:00:00Z",
        elapsed_ms=3,
        row_count=1,
        row_cap=100,
        truncated=False,
        limit_enforced=None,
        executor_version="t",
        query_id="q",
    )


def test_sql_section_lists_every_successful_data_reading_call(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = LocalArtifactStore(tmp_path)
    sink = InMemoryEventSink()
    ids = {}
    for tool, sql in (("execute_sql", "SELECT 1 AS n"), ("materialize_rollup", "SELECT 2 AS n")):
        ref = store.put(pl.DataFrame({"n": [1]}), _prov(sql))
        ids[tool] = ref.artifact_id
        emit(
            sink,
            "r",
            EventType.TOOL_RESULT,
            "investigator",
            {"tool": tool, "artifact_ids": [ref.artifact_id]},
        )
    emit(sink, "r", EventType.TOOL_RESULT, "investigator", {"tool": "other", "artifact_ids": ["x"]})
    calls = load_sql_calls(sink.list_events("r"), store)
    assert [c.tool for c in calls] == ["execute_sql", "materialize_rollup"]
    text = "\n".join(build_sql_section([], calls))
    assert "SELECT 1 AS n" in text and "SELECT 2 AS n" in text
    assert "No SQL was executed" not in text
    assert load_sql_calls(sink.list_events("r"), store, skip={ids["execute_sql"]})[0].tool == (
        "materialize_rollup"
    )
    assert "No SQL was executed successfully." in "\n".join(build_sql_section([], []))
    _ = SimpleNamespace


def test_trace_renders_the_stop_and_nudge_events() -> None:
    from dataworker.cli.trace import _KIND_RENDERERS

    for kind in ("finalize_nudge", "wrap_up_hint", "step_stopped_early", "finding_deduplicated"):
        detail, _ = _KIND_RENDERERS[kind](
            {"agent": "inv", "step": 2, "step_id": "s1", "dropped": "a", "kept": "b"}
        )
        assert detail and "None" not in detail


def test_headline_names_at_most_three_failed_steps_with_short_descriptions() -> None:
    from dataworker.pipeline.nodes import FAILED_STEP_DESC, _clip  # pyright: ignore

    long = "Group all orders by order_status; count orders and calculate each status share of all."
    steps = [f"r2.s{i} ({_clip(long, FAILED_STEP_DESC)})" for i in range(1, 6)]
    text = stop_headline(BudgetReason.COST, [], steps)
    assert text.count("r2.s") == 3 and "and 2 more" in text and "r2.s4" not in text
    assert all(len(x) <= len("r2.s1 ()") + FAILED_STEP_DESC for x in steps)
    assert len(text) < 260
    assert " more" not in stop_headline(BudgetReason.COST, [], steps[:3])


def test_refuted_hypotheses_are_results_listed_apart_from_what_went_wrong() -> None:
    state = GraphState(objective="o")
    lines = ["Refuted: late delivery lowers the score (evidence f-9)"]
    text = build_partial_report(state, BudgetReason.TOKENS, refuted=lines)
    assert "## Refuted hypotheses\n- Refuted: late delivery lowers the score (evidence f-9)" in text
    assert "rejected" not in text and "failed" not in text  # the stop cause is the budget
    assert "## Refuted hypotheses" not in build_partial_report(state, BudgetReason.TOKENS)
