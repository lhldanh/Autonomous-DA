"""Offline validation of the gold task files (no database, no network)."""

from __future__ import annotations

import json

import pytest
import sqlglot

from dataworker.connectors import validate_select_only
from dataworker.eval.compare import compare_to_task
from dataworker.eval.tasks import (
    SCHEMA_PATH,
    TASKS_DIR,
    GoldTask,
    TableAnswer,
    dataset_counts_sha256,
    load_tasks,
    task_json_schema,
)

TASKS = load_tasks()
OLIST_TABLES = {
    "customers",
    "geolocation",
    "order_items",
    "order_payments",
    "order_reviews",
    "orders",
    "product_category_translation",
    "products",
    "sellers",
}


def test_task_count_and_unique_ids() -> None:
    assert 30 <= len(TASKS) <= 50
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids))
    assert [p.stem for p in sorted(TASKS_DIR.glob("*.json"))] == sorted(ids)


def test_covers_required_categories_and_flags() -> None:
    cats = {c for t in TASKS for c in t.categories}
    assert {
        "aggregate",
        "join",
        "time_window",
        "top_n",
        "ratio",
        "payments",
        "reviews",
        "geography",
    } <= cats
    assert any(t.ambiguous_metric for t in TASKS)
    assert any(t.trap for t in TASKS)
    # flags and categories agree
    for t in TASKS:
        assert t.ambiguous_metric == ("ambiguous_metric" in t.categories)
        trap_cats = {"duplicate_join_trap", "data_quality_trap"}
        assert t.trap == bool(trap_cats & set(t.categories))


def test_suite_is_diverse_enough() -> None:
    """Gold suite v1 (ADA-233): hard, varied, with several ambiguous tasks and traps."""
    cats = {c for t in TASKS for c in t.categories}
    assert {
        "multi_hop_join",
        "window_function",
        "cohort",
        "conditional_aggregate",
        "percentile",
        "date_arithmetic",
        "set_logic",
        "data_quality_trap",
    } <= cats
    assert sum(t.ambiguous_metric for t in TASKS) >= 4
    assert sum(t.trap for t in TASKS) >= 8
    assert sum(t.difficulty == "hard" for t in TASKS) >= 15
    assert sum(isinstance(t.expected_answer, TableAnswer) for t in TASKS) >= 15


@pytest.mark.parametrize("task", [t for t in TASKS if t.ambiguous_metric], ids=lambda t: t.id)
def test_ambiguous_interpretations_are_distinguishable(task: GoldTask) -> None:
    """Each interpretation is matched by its own answer only (the label is informative)."""
    for label, answer in task.accepted_answers:
        if isinstance(answer, TableAnswer):
            cols, rows = answer.columns, answer.rows
        else:
            cols, rows = ["v"], [[answer.value]]
        assert compare_to_task(task, cols, [list(r) for r in rows]).matched == label


def test_every_task_is_complete() -> None:
    for t in TASKS:
        assert t.reference_sql.strip() and t.categories and t.difficulty
        assert t.expected_answer is not None
        assert t.question.strip()


def test_json_schema_file_is_current() -> None:
    assert json.loads(SCHEMA_PATH.read_text()) == task_json_schema()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_task_file_is_canonical_json(task: GoldTask) -> None:
    text = (TASKS_DIR / f"{task.id}.json").read_text()
    assert text == json.dumps(task.model_dump(mode="json"), indent=2) + "\n"


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_sql_is_portable_select(task: GoldTask) -> None:
    sqls = [task.reference_sql, *(a.reference_sql for a in task.alternatives)]
    for sql in sqls:
        validate_select_only(sql, allowed_tables=OLIST_TABLES)  # Spark dialect + SELECT-only
        sqlglot.parse_one(sql, read="postgres")  # and valid PostgreSQL
        assert "olist." not in sql, "reference SQL uses unqualified table names"
        assert "::" not in sql, "use CAST, not the PostgreSQL-only :: operator"


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_evidence_matches_sql(task: GoldTask) -> None:
    for table in task.expected_evidence.tables:
        assert table in OLIST_TABLES
        assert table in task.reference_sql
    for col in task.expected_evidence.columns:
        table, column = col.split(".")
        assert table in OLIST_TABLES
        assert column in task.reference_sql or any(
            column in a.reference_sql for a in task.alternatives
        )


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_answers_present_and_self_consistent(task: GoldTask) -> None:
    assert task.dataset.counts_sha256 == dataset_counts_sha256()
    for label, answer in task.accepted_answers:
        if isinstance(answer, TableAnswer):
            cols, rows = answer.columns, answer.rows
        else:
            cols, rows = ["v"], [[answer.value]]
        verdict = compare_to_task(task, cols, [list(r) for r in rows])
        assert verdict.correct, (label, verdict)


def test_ordered_tasks_are_top_n_or_series() -> None:
    for t in TASKS:
        sql = t.reference_sql.upper()
        if (
            "ORDER BY" in sql
            and "LIMIT" in sql
            and t.id != "t11_state_highest_avg_freight"
            and isinstance(t.expected_answer, TableAnswer)
        ):
            assert t.comparison.order_sensitive, t.id


def test_flag_validation_rejects_undocumented_flags() -> None:
    raw = json.loads((TASKS_DIR / "t12_total_revenue_2017.json").read_text())
    raw["alternatives"] = []
    with pytest.raises(ValueError, match="alternatives"):
        GoldTask.model_validate(raw)
    raw = json.loads((TASKS_DIR / "t13_voucher_orders_item_revenue.json").read_text())
    raw["trap_description"] = None
    with pytest.raises(ValueError, match="trap_description"):
        GoldTask.model_validate(raw)
    raw = json.loads((TASKS_DIR / "t01_delivered_order_count.json").read_text())
    raw["unknown_field"] = 1
    with pytest.raises(ValueError):
        GoldTask.model_validate(raw)
