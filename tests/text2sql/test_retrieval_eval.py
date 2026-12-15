"""Floors for v2 vs v1 (ADA-146). Margins are asserted well under the measured gap so the test
fails on a real regression, not on noise; the report in docs/schema-retrieval-v2.md has the exact
numbers. Remember the tuning bias: the 14 + 15 + 28 Olist questions and the toy dev split were
visible while v2 was built; only the toy held-out split and the two fresh sets were not tuned on."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.text2sql.linking_eval import (
    evaluate_detailed,
    load_items,
    macro,
    slice_size,
)
from dataworker.text2sql.retrieval_eval import (
    FRESH_OLIST,
    FRESH_TOY,
    MARK_END,
    MARK_START,
    datasets,
    gold_items,
    main,
    olist_linkers,
    report,
    toy_linkers,
)

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
GOLD = ROOT / "benchmarks" / "olist" / "tasks"
DOC = ROOT / "docs" / "schema-retrieval-v2.md"


def _m(items, linker):
    return macro(evaluate_detailed(items, linker, k=4))


def test_load_items_split_filter() -> None:
    dev = load_items(FIXTURES / "toy_retail_cases.json", split="dev")
    held = load_items(FIXTURES / "toy_retail_cases.json", split="heldout")
    assert (
        len(dev) == 8
        and len(held) == 7
        and not {i["question"] for i in dev} & {i["question"] for i in held}
    )
    assert load_items(FIXTURES / "linking_cases.json", split="dev") == []


def test_slice_size_counts_rendered_tokens() -> None:
    from dataworker.text2sql.retrieval_v2 import make_linker

    sl = make_linker("v1").link("average review score by customer state")
    size = slice_size(sl)
    assert size["tables"] == len(sl.tables) and size["tokens"] > 50
    assert size["columns"] == sum(len(t.columns) for t in sl.tables)


@pytest.mark.skipif(not GOLD.is_dir(), reason="gold tasks not on this branch")
def test_gold_floor_v2_keeps_recall_and_improves_precision() -> None:
    items = gold_items(held_out=False)  # the 15 tuning tasks only: floors stay deterministic
    assert len(items) == 15
    lk = olist_linkers()
    v1, v2 = _m(items, lk["v1 (olist synonyms)"]), _m(items, lk["v2 (+ olist synonyms)"])
    assert v2["table_recall"] >= v1["table_recall"]
    assert v2["column_recall"] >= v1["column_recall"]
    assert v2["table_precision"] >= v1["table_precision"] + 0.2
    assert v2["column_precision"] >= v1["column_precision"] + 0.12
    assert v2["tokens"] <= 0.75 * v1["tokens"]  # smaller prompt slice
    # without Olist-specific synonyms recall stays within one item-column of v1's
    g = _m(items, lk["v2 (generic synonyms)"])
    assert g["table_recall"] >= v1["table_recall"] - 1e-9
    assert g["column_recall"] >= v1["column_recall"] - 0.05


@pytest.mark.skipif(not GOLD.is_dir(), reason="gold tasks not on this branch")
def test_gold_28_floors_now_a_tuning_set() -> None:
    """t16..t43: the recall work (entities, metrics, low-signal widening) was tuned on these, so
    they are a tuning set and gated; the untouched numbers are the fresh sets below."""
    items = gold_items(held_out=True)
    assert len(items) == 28 and not {i["id"] for i in items} & {
        i["id"] for i in gold_items(held_out=False)
    }
    lk = olist_linkers()
    v1 = _m(items, lk["v1 (olist synonyms)"])
    for name in ("v2 (+ olist synonyms)", "v2 (generic synonyms)"):
        v2 = _m(items, lk[name])
        assert v2["table_recall"] >= 0.97
        assert v2["column_recall"] >= 0.9
        assert v2["table_precision"] >= 0.65
        assert v2["table_precision"] >= v1["table_precision"] + 0.1
        assert v2["column_precision"] >= v1["column_precision"] + 0.1
    assert _m(items, lk["v2 (+ olist synonyms)"])["table_recall"] >= v1["table_recall"] - 0.02


def test_fresh_sets_are_reported_not_gated() -> None:
    """Written before the recall work and never tuned on: the doc reports them, no floor."""
    olist = load_items(FIXTURES / FRESH_OLIST)
    toy = load_items(FIXTURES / FRESH_TOY)
    assert len(olist) == 12 and len(toy) == 8
    assert {i["question"] for i in olist}.isdisjoint(
        {i["question"] for i in gold_items(held_out=True) + gold_items(held_out=False)}
    )
    for items, lk in ((olist, olist_linkers()), (toy, toy_linkers())):
        for linker in lk.values():
            m = _m(items, linker)
            assert all(0.0 <= m[key] <= 1.0 for key in ("table_recall", "column_recall"))
    text = report()
    assert "### fresh olist (12, untouched)" in text
    assert "### fresh toy retail/HR (8, untouched)" in text


def test_olist_fixture_floor() -> None:
    items = load_items(FIXTURES / "linking_cases.json")
    lk = olist_linkers()
    v1, v2 = _m(items, lk["v1 (olist synonyms)"]), _m(items, lk["v2 (+ olist synonyms)"])
    assert v2["table_recall"] >= v1["table_recall"] - 1e-9
    assert v2["column_recall"] >= v1["column_recall"] - 1e-9
    assert v2["table_precision"] >= v1["table_precision"] + 0.2
    assert v2["column_precision"] >= v1["column_precision"] + 0.12


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_toy_schema_generalises(split: str) -> None:
    items = load_items(FIXTURES / "toy_retail_cases.json", split=split)
    lk = toy_linkers()
    v1, v2 = _m(items, lk["v1 (olist synonyms)"]), _m(items, lk["v2 (generic synonyms)"])
    assert v2["table_recall"] >= v1["table_recall"] - 0.05
    assert v2["column_recall"] >= v1["column_recall"]
    assert v2["table_precision"] >= v1["table_precision"] + 0.1
    assert v2["column_precision"] >= v1["column_precision"] + 0.15


def test_k_is_a_seed_cap_not_a_target() -> None:
    items = load_items(FIXTURES / "linking_cases.json")
    lk = olist_linkers()["v2 (+ olist synonyms)"]
    k1 = macro(evaluate_detailed(items, lk, k=1))
    k4 = macro(evaluate_detailed(items, lk, k=4))
    assert k1["tables"] <= k4["tables"] + 1e-9
    assert k4["table_recall"] >= k1["table_recall"] - 1e-9


def test_doc_tables_are_the_current_report() -> None:
    text = DOC.read_text(encoding="utf-8")
    a, b = text.index(MARK_START) + len(MARK_START), text.index(MARK_END)
    assert text[a:b].strip() == report().strip(), (
        "docs/schema-retrieval-v2.md is stale: run "
        "`uv run python -m dataworker.text2sql.retrieval_eval "
        "--write-doc docs/schema-retrieval-v2.md`"
    )


def test_report_cli(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["--k", "2"]) == 0
    assert "K=2" in capsys.readouterr().out
    doc = tmp_path / "d.md"
    doc.write_text(f"x\n{MARK_START}\nSTALE\n{MARK_END}\ny\n", encoding="utf-8")
    assert main(["--write-doc", str(doc)]) == 0
    assert "STALE" not in doc.read_text() and doc.read_text().endswith("y\n")
    assert len(datasets(include_heldout=False)) == 3
    assert len(datasets()) == 7
