"""materialize_rollup: aggregating SQL only, one artifact, cached per query + data (ADA-171/172)."""

from __future__ import annotations

import pytest

from dataworker.execution import SqlResultCache
from dataworker.tools import Agent, Phase, ToolError
from dataworker.tools.rollup_tools import is_aggregating
from tests.tools.toolset_env import Toolset

BY_STATUS = "SELECT status, COUNT(*) AS n, SUM(amount) AS total FROM orders GROUP BY status"


@pytest.fixture
def ts() -> Toolset:
    t = Toolset()
    t.executor.result_cache = SqlResultCache(run_id="run-t")
    return t


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (BY_STATUS, True),
        ("SELECT COUNT(*) AS n FROM orders", True),
        ("SELECT DISTINCT status FROM orders", True),
        (
            "WITH x AS (SELECT * FROM orders) SELECT status, AVG(amount) FROM x GROUP BY status",
            True,
        ),
        ("SELECT * FROM orders", False),
        ("SELECT order_id, amount FROM orders WHERE amount > 1", False),
        ("SELECT order_id, SUM(amount) OVER (PARTITION BY status) FROM orders", False),
        ("SELECT * FROM (SELECT status, COUNT(*) FROM orders GROUP BY status) t", False),
        ("not sql at all (", False),
    ],
)
def test_is_aggregating(sql: str, expected: bool) -> None:
    assert is_aggregating(sql) is expected


def test_rollup_writes_one_artifact_with_provenance(ts: Toolset) -> None:
    before = set(ts.store._tables) if hasattr(ts.store, "_tables") else None
    out = ts.ok("materialize_rollup", {"sql": BY_STATUS, "name": "orders by status"})
    d = out.data
    assert d["complete"] and not d["cached"] and d["row_count"] == len(d["head"]) > 0
    assert d["columns"] == ["status", "n", "total"] and d["source_tables"] == ["orders"]
    assert d["data_fingerprint"] and out.artifact_ids == [d["artifact_id"]]
    table = ts.store.read_table(d["artifact_id"])
    assert table.height == d["row_count"]
    assert ts.store.read_provenance(d["artifact_id"]).normalized_sql == d["normalized_sql"]
    if before is not None:
        assert set(ts.store._tables) - before == {d["artifact_id"]}


def test_same_rollup_again_is_a_cache_hit_with_the_same_artifact(ts: Toolset) -> None:
    first = ts.ok("materialize_rollup", {"sql": BY_STATUS, "name": "orders by status"}).data
    sqls = len(ts.conn.sqls)
    again = ts.ok(
        "materialize_rollup",
        {"sql": BY_STATUS.lower().replace(" ", "  "), "name": "same, other label"},
    ).data
    assert again["cached"] and again["artifact_id"] == first["artifact_id"]
    assert len(ts.conn.sqls) == sqls  # the source was not queried again


def test_non_aggregating_sql_is_rejected_with_a_hint(ts: Toolset) -> None:
    out = ts.call("materialize_rollup", {"sql": "SELECT * FROM orders", "name": "everything"})
    assert isinstance(out, ToolError) and out.code == "not_a_rollup"
    assert "execute_sql" in (out.hint or "")
    # b1_2: the error names what to add (GROUP BY + an aggregate) and where raw rows go
    assert "GROUP BY" in out.message and "aggregate" in out.message
    assert "execute_sql" in out.message


def test_writes_and_ddl_never_reach_the_connector(ts: Toolset) -> None:
    sqls = len(ts.conn.sqls)
    for bad in ("DROP TABLE orders", "INSERT INTO orders SELECT 1", "SELECT COUNT(*) FROM nope"):
        out = ts.call("materialize_rollup", {"sql": bad, "name": "bad one"})
        assert isinstance(out, ToolError)
    assert len(ts.conn.sqls) == sqls


def test_truncated_rollup_is_flagged_incomplete(ts: Toolset) -> None:
    ts.executor.limits = ts.executor.limits.model_copy(update={"row_cap": 2})
    d = ts.ok(
        "materialize_rollup",
        {
            "sql": "SELECT order_id, COUNT(*) AS n FROM orders GROUP BY order_id",
            "name": "per order",
        },
    ).data
    assert d["row_count"] == 2 and not d["complete"]
    assert any("coarser" in a for a in d["advice"])


def test_allowed_only_for_the_investigator_while_exploring_or_executing(ts: Toolset) -> None:
    args = {"sql": BY_STATUS, "name": "orders by status"}
    assert isinstance(
        ts.call("materialize_rollup", args, agent=Agent.REPORTER, phase=Phase.REPORT), ToolError
    )
    assert isinstance(
        ts.call("materialize_rollup", args, agent=Agent.INVESTIGATOR, phase=Phase.VERIFY), ToolError
    )
    assert ts.ok("materialize_rollup", args, agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)


def test_a_long_name_is_shortened_deterministically_and_said_so(ts: Toolset) -> None:
    long_name = "monthly   revenue by customer state and payment type " * 3  # ~150 chars
    a = ts.ok("materialize_rollup", {"sql": BY_STATUS, "name": long_name}).data
    b = ts.ok("materialize_rollup", {"sql": BY_STATUS, "name": long_name}).data
    assert len(a["name"]) <= 80 and a["name"] == b["name"]
    assert a["name"].startswith("monthly revenue by customer state")
    assert any("shortened" in x and "80" in x for x in a["advice"])
    short = ts.ok("materialize_rollup", {"sql": BY_STATUS, "name": "orders by status"}).data
    assert short["name"] == "orders by status" and not any(
        "shortened" in x for x in short["advice"]
    )


def test_the_model_facing_schema_still_says_80_and_absurd_names_still_fail(ts: Toolset) -> None:
    spec = ts.registry.get("materialize_rollup")
    assert spec.args_model.model_json_schema()["properties"]["name"]["maxLength"] == 80
    out = ts.call("materialize_rollup", {"sql": BY_STATUS, "name": "x" * 500})
    assert isinstance(out, ToolError) and out.code == "invalid_arguments"
    assert "'name'" in out.message and "at most 400" in out.message
    assert out.hint is not None and len(out.hint) < 160
