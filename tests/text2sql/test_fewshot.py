from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataworker.sql import validate_sql
from dataworker.sql.catalog import SchemaCatalog
from dataworker.text2sql.fewshot import (
    FewShotExample,
    FewShotStore,
    assert_no_gold_leakage,
    normalize_sql,
)
from dataworker.text2sql.linking import CatalogDescriptions

ROOT = Path(__file__).parents[2]
GOLD_DIRS = [ROOT / "benchmarks" / "olist" / "tasks", ROOT / "benchmarks" / "tasks"]


@pytest.fixture(scope="module")
def store() -> FewShotStore:
    return FewShotStore.load()


def test_ships_about_ten_examples_with_unique_ids(store: FewShotStore) -> None:
    assert 10 <= len(store.examples) <= 15
    assert len({e.id for e in store.examples}) == len(store.examples)
    assert all(e.question and e.sql and e.tags and e.cluster for e in store.examples)


def test_every_example_validates_against_the_schema(store: FewShotStore) -> None:
    d = CatalogDescriptions.olist()
    catalog = SchemaCatalog({t: list(td.columns) for t, td in d.tables.items()})
    for e in store.examples:
        res = validate_sql(e.sql, catalog)
        assert res.ok, f"{e.id}: {res.error_text()}"


def test_examples_follow_spark_conventions(store: FewShotStore) -> None:
    for e in store.examples:
        assert "/ NULLIF" not in e.sql.upper()
        assert "ISNULL(" not in e.sql.upper() and "DATEADD(" not in e.sql.upper()


def test_selection_is_relevant_and_diverse(store: FewShotStore) -> None:
    picked = store.select("cumulative running total of item price by month", n=3)
    assert picked[0].id == "monthly_running_gmv"
    clusters = [e.cluster for e in picked]
    assert len(clusters) == len(set(clusters))


def test_selection_deterministic_and_bounded(store: FewShotStore) -> None:
    q = "average delivery days per state and share of orders"
    a = [e.id for e in store.select(q, n=4)]
    assert a == [e.id for e in store.select(q, n=4)]
    assert len(a) <= 4
    assert store.select("zzzz qqqq") == []
    assert len(store.select(q, n=1)) == 1


def test_duplicate_ids_rejected() -> None:
    ex = FewShotExample(id="a", question="q", sql="SELECT 1", cluster="c")
    with pytest.raises(ValueError, match="duplicate"):
        FewShotStore([ex, ex])


def test_normalize_sql_ignores_formatting_and_case() -> None:
    assert normalize_sql("select  a\nfrom T where x=1") == normalize_sql(
        "SELECT a FROM t WHERE x = 1"
    )


def test_leakage_detector_flags_equal_sql(tmp_path: Path) -> None:
    gold = tmp_path / "tasks"
    gold.mkdir()
    (gold / "t1.json").write_text(
        json.dumps(
            {
                "id": "t1",
                "reference_sql": "SELECT COUNT(*) FROM orders WHERE order_status='delivered'",
            }
        )
    )
    leak = FewShotExample(
        id="leak",
        question="q",
        sql="select count(*) from orders\nwhere order_status = 'delivered'",
        cluster="c",
    )
    fine = FewShotExample(id="fine", question="q", sql="SELECT 1", cluster="c")
    assert assert_no_gold_leakage([leak, fine], gold) == [("leak", "t1")]


def test_no_example_equals_a_gold_reference_sql(store: FewShotStore) -> None:
    checked = 0
    for gold_dir in GOLD_DIRS:
        if any(gold_dir.glob("*.json")):
            assert assert_no_gold_leakage(store.examples, gold_dir) == []
            checked += 1
    if not checked:
        pytest.skip("gold tasks not on this branch")
