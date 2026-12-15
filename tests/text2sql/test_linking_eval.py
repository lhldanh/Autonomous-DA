from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.text2sql.linking import SchemaSlice, SliceColumn, SliceTable
from dataworker.text2sql.linking_eval import (
    evaluate_linking,
    format_table,
    load_items,
    main,
    score_slice,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "linking_cases.json"
GOLD_DIR = Path(__file__).parents[2] / "benchmarks" / "olist" / "tasks"


def test_score_slice_arithmetic() -> None:
    item = {
        "question": "q",
        "expected_evidence": {"tables": ["a", "b"], "columns": ["a.x", "b.y", "z"]},
    }
    sl = SchemaSlice(
        tables=[
            SliceTable(name="a", columns=[SliceColumn(name="x"), SliceColumn(name="k")]),
            SliceTable(name="c", columns=[SliceColumn(name="z")]),
        ]
    )
    m = score_slice(item, sl)
    assert m["table_recall"] == pytest.approx(0.5)
    assert m["table_precision"] == pytest.approx(0.5)
    assert m["column_recall"] == pytest.approx(2 / 3)  # a.x and bare z found, b.y missing
    assert m["column_precision"] == pytest.approx(2 / 3)  # a.x, c.z hit; a.k not expected


def test_fixture_regression_floors() -> None:
    items = load_items(FIXTURE)
    assert len(items) >= 12
    res = evaluate_linking(items, ks=(2, 4))
    assert res[4]["table_recall"] >= 0.9
    assert res[4]["column_recall"] >= 0.85
    assert res[4]["table_precision"] >= 0.4
    assert res[2]["table_precision"] >= res[4]["table_precision"] - 1e-9  # smaller K is tighter
    assert res[4]["table_recall"] >= res[2]["table_recall"] - 1e-9


def test_table_format_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    res = evaluate_linking(load_items(FIXTURE), ks=(3,))
    assert "tbl_recall" in format_table(res)
    assert main(["--tasks", str(FIXTURE), "--k", "3"]) == 0
    assert "items: " in capsys.readouterr().out


@pytest.mark.skipif(not GOLD_DIR.is_dir(), reason="gold tasks not on this branch")
def test_gold_tasks_floor() -> None:
    items = load_items(GOLD_DIR)
    res = evaluate_linking(items, ks=(4,))
    assert res[4]["table_recall"] >= 0.9
