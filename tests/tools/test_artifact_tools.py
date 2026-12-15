from __future__ import annotations

import polars as pl
import pytest

from dataworker.tools import Agent, Phase, RunContext, ToolError, ToolResult
from dataworker.tools.artifact_tools import ChartSpecModel
from dataworker.tools.memory_store import InMemoryArtifactStore
from tests.tools.toolset_env import Toolset, put_frame


@pytest.fixture
def ts() -> Toolset:
    return Toolset()


def err(out: object) -> ToolError:
    assert isinstance(out, ToolError), out
    return out


def test_describe_and_preview(ts: Toolset) -> None:
    aid = ts.sql()
    d = ts.ok("describe_artifact", {"artifact_id": aid}).data
    assert d["row_count"] == 6 and d["produced_by"] == "sql" and not d["truncated"]
    amount = next(c for c in d["columns"] if c["name"] == "amount")
    assert amount["null_count"] == 1 and amount["max"] == pytest.approx(200.0)
    p = ts.ok("preview_artifact", {"artifact_id": aid, "limit": 2, "offset": 1}).data
    assert [r[0] for r in p["rows"]] == [2, 3] and p["row_count"] == 6
    assert err(ts.call("preview_artifact", {"artifact_id": aid, "limit": 99})).code == (
        "invalid_arguments"
    )


def test_preview_masks_personal_data(ts: Toolset) -> None:
    df = pl.DataFrame({"email": ["a@b.com"], "note": ["write to x@y.org now"], "n": [1]})
    aid = put_frame(ts, df, "pii")
    p = ts.ok("preview_artifact", {"artifact_id": aid}).data
    assert p["rows"] == [["[masked]", "write to [masked] now", 1]]
    assert p["masked_columns"] == ["email"]


def test_artifacts_are_run_scoped_and_ids_are_not_paths(ts: Toolset) -> None:
    aid = ts.sql()
    other = RunContext("run-other")
    out = ts.call("describe_artifact", {"artifact_id": aid}, ctx=other)
    assert err(out).code == "not_found" and err(out).repairable
    assert err(ts.call("describe_artifact", {"artifact_id": "art-doesnotexist"})).code == (
        "not_found"
    )
    assert err(ts.call("describe_artifact", {"artifact_id": "../etc/passwd"})).code == (
        "invalid_arguments"
    )
    f = ts.ok("filter_artifact", {"artifact_id": aid, "limit": 2}).data["artifact_id"]
    assert err(ts.call("preview_artifact", {"artifact_id": f}, ctx=other)).code == "not_found"


def test_filter_sort_limit_creates_new_artifact(ts: Toolset) -> None:
    aid = ts.sql()
    out = ts.ok(
        "filter_artifact",
        {
            "artifact_id": aid,
            "where": [
                {"column": "status", "op": "eq", "value": "delivered"},
                {"column": "amount", "op": "ge", "value": 90},
            ],
            "order_by": [{"column": "amount", "descending": True}],
            "limit": 2,
            "columns": ["order_id", "amount"],
        },
    )
    new_id = out.data["artifact_id"]
    assert new_id != aid
    assert out.data["row_count"] == 2 and out.data["input_rows"] == 6
    assert out.data["head"] == [[5, 200.0], [1, 120.0]]
    assert ts.store.read_table(new_id)["order_id"].to_list() == [5, 1]
    prov = ts.store.read_provenance(new_id)
    assert prov.connector_kind == "derived" and aid in prov.normalized_sql
    d = ts.ok("describe_artifact", {"artifact_id": new_id}).data
    assert d["parents"] == [aid] and d["produced_by"].startswith("derived:")


def test_filter_errors_are_repairable(ts: Toolset) -> None:
    aid = ts.sql()
    e = err(
        ts.call(
            "filter_artifact",
            {"artifact_id": aid, "where": [{"column": "nope", "op": "eq", "value": 1}]},
        )
    )
    assert e.code == "invalid_condition" and e.repairable and "Available columns" in (e.hint or "")
    e = err(
        ts.call(
            "filter_artifact",
            {"artifact_id": aid, "where": [{"column": "amount", "op": "gt", "value": "abc"}]},
        )
    )
    assert e.code == "invalid_condition" and "type" in e.message
    assert err(ts.call("filter_artifact", {"artifact_id": aid})).code == "invalid_arguments"
    e = err(
        ts.call("filter_artifact", {"artifact_id": aid, "where": [{"column": "a", "op": "in"}]})
    )
    assert e.code == "invalid_arguments"


def test_filter_null_semantics_and_like(ts: Toolset) -> None:
    aid = ts.sql()
    nulls = ts.ok(
        "filter_artifact", {"artifact_id": aid, "where": [{"column": "amount", "op": "is_null"}]}
    ).data
    assert nulls["row_count"] == 1
    ne = ts.ok(
        "filter_artifact",
        {"artifact_id": aid, "where": [{"column": "amount", "op": "ne", "value": 80}]},
    ).data
    assert ne["row_count"] == 4  # the null amount is not "!= 80"
    like = ts.ok(
        "filter_artifact",
        {"artifact_id": aid, "where": [{"column": "status", "op": "like", "value": "deliv%"}]},
    ).data
    assert like["row_count"] == 4
    none = ts.ok(
        "filter_artifact",
        {"artifact_id": aid, "where": [{"column": "status", "op": "eq", "value": "zzz"}]},
    ).data
    assert none["row_count"] == 0 and none["warnings"] == ["no rows matched"]


def test_aggregate_artifact(ts: Toolset) -> None:
    aid = ts.sql()
    out = ts.ok(
        "aggregate_artifact",
        {
            "artifact_id": aid,
            "group_by": ["status"],
            "aggregations": [
                {"fn": "count", "column": "*"},
                {"fn": "sum", "column": "amount", "alias": "total"},
                {"fn": "count_distinct", "column": "customer_id"},
            ],
        },
    ).data
    assert out["columns"] == ["status", "row_count", "total", "count_distinct_customer_id"]
    rows = {r[0]: r for r in out["head"]}
    assert rows["delivered"][1] == 4 and rows["delivered"][2] == pytest.approx(500.0)
    assert rows["canceled"][2] is None
    total = ts.ok(
        "aggregate_artifact",
        {"artifact_id": aid, "aggregations": [{"fn": "mean", "column": "amount"}]},
    ).data
    assert total["head"][0][0] == pytest.approx(109.1)


def test_aggregate_errors(ts: Toolset) -> None:
    aid = ts.sql()
    e = err(
        ts.call(
            "aggregate_artifact",
            {"artifact_id": aid, "aggregations": [{"fn": "sum", "column": "status"}]},
        )
    )
    assert e.code == "invalid_arguments" and e.repairable and "count" in (e.hint or "")
    e = err(
        ts.call(
            "aggregate_artifact",
            {"artifact_id": aid, "aggregations": [{"fn": "sum", "column": "*"}]},
        )
    )
    assert e.repairable
    e = err(
        ts.call(
            "aggregate_artifact",
            {
                "artifact_id": aid,
                "aggregations": [
                    {"fn": "count", "column": "*", "alias": "x"},
                    {"fn": "max", "column": "amount", "alias": "x"},
                ],
            },
        )
    )
    assert "twice" in e.message


def test_join_artifacts_and_fan_out_warning(ts: Toolset) -> None:
    orders = ts.sql("SELECT * FROM orders")
    customers = ts.sql("SELECT * FROM customers")
    items = ts.sql("SELECT * FROM order_items")
    j = ts.ok(
        "join_artifacts",
        {
            "left_artifact_id": orders,
            "right_artifact_id": customers,
            "on": [{"left": "customer_id", "right": "customer_id"}],
        },
    ).data
    assert j["row_count"] == 6 and j["warnings"] == []
    assert "city" in j["columns"] and "customer_id_right" in j["columns"]
    j2 = ts.ok(
        "join_artifacts",
        {
            "left_artifact_id": orders,
            "right_artifact_id": items,
            "on": [{"left": "order_id", "right": "order_id"}],
            "how": "left",
        },
    ).data
    assert j2["row_count"] == 8  # orders 1 and 5 have two items, order 4 has none
    assert any("fan-out" in w for w in j2["warnings"])
    e = err(
        ts.call(
            "join_artifacts",
            {
                "left_artifact_id": orders,
                "right_artifact_id": customers,
                "on": [{"left": "order_id", "right": "customer_id"}],
            },
        )
    )
    assert e.code == "type_mismatch" and e.repairable


def test_join_that_would_explode_is_refused(ts: Toolset) -> None:
    left = put_frame(ts, pl.DataFrame({"k": [1] * 150_000}), "big-l")
    right = put_frame(ts, pl.DataFrame({"k": [1] * 150}), "big-r")
    e = err(
        ts.call(
            "join_artifacts",
            {
                "left_artifact_id": left,
                "right_artifact_id": right,
                "on": [{"left": "k", "right": "k"}],
            },
        )
    )
    assert e.code == "result_too_large" and e.repairable and "Aggregate" in (e.hint or "")


def test_truncated_inputs_propagate(ts: Toolset) -> None:
    ts.executor.limits = ts.executor.limits.model_copy(update={"row_cap": 3})
    aid = ts.sql()
    assert ts.ok("describe_artifact", {"artifact_id": aid}).data["truncated"]
    out = ts.ok("filter_artifact", {"artifact_id": aid, "limit": 1}).data
    assert "capped subset" in out["warnings"][0]
    assert ts.store.read_provenance(out["artifact_id"]).truncated


def test_chart_spec_valid_and_validated(ts: Toolset) -> None:
    aid = ts.sql()
    agg = ts.ok(
        "aggregate_artifact",
        {
            "artifact_id": aid,
            "group_by": ["status"],
            "aggregations": [{"fn": "sum", "column": "amount", "alias": "total"}],
        },
    ).data["artifact_id"]
    out = ts.ok(
        "chart_spec",
        {"artifact_id": agg, "type": "bar", "x": "status", "y": "total", "title": "Sales"},
    ).data
    spec = ChartSpecModel.model_validate(out["spec"])
    assert spec.artifact_id == agg and spec.encoding.x_type == "text" and spec.row_count == 3
    assert any("null" in w for w in out["warnings"])  # canceled has a null total
    bad = err(
        ts.call(
            "chart_spec",
            {"artifact_id": agg, "type": "bar", "x": "total", "y": "status", "title": "Oops"},
        )
    )
    assert bad.code == "invalid_arguments" and bad.repairable
    e = err(
        ts.call(
            "chart_spec",
            {"artifact_id": aid, "type": "scatter", "x": "status", "y": "amount", "title": "Scat"},
        )
    )
    assert "numeric x" in e.message
    e = err(
        ts.call(
            "chart_spec",
            {"artifact_id": aid, "type": "line", "x": "status", "y": "amount", "title": "Line"},
        )
    )
    assert "natural order" in e.message
    ok = ts.ok(
        "chart_spec",
        {"artifact_id": aid, "type": "line", "x": "order_id", "y": "amount", "title": "Trend"},
    ).data
    assert ok["spec"]["encoding"]["x_type"] == "number"


def test_chart_spec_point_limit_and_masked_column(ts: Toolset) -> None:
    big = pl.DataFrame({"x": range(600), "y": range(600), "email": ["a"] * 600})
    ref = put_frame(ts, big, "big")
    e = err(
        ts.call(
            "chart_spec", {"artifact_id": ref, "type": "bar", "x": "x", "y": "y", "title": "Big"}
        )
    )
    assert e.code == "too_many_points" and "Aggregate" in (e.hint or "")
    small = put_frame(ts, big.head(5), "small")
    e = err(
        ts.call(
            "chart_spec",
            {"artifact_id": small, "type": "bar", "x": "email", "y": "y", "title": "Mail"},
        )
    )
    assert e.code == "sensitive_column"


def test_events_do_not_contain_values_or_rows(ts: Toolset) -> None:
    aid = ts.sql()
    ts.ok(
        "filter_artifact",
        {"artifact_id": aid, "where": [{"column": "status", "op": "eq", "value": "SECRETVAL"}]},
    )
    ts.ok("preview_artifact", {"artifact_id": aid})
    mine = [
        e.payload
        for e in ts.sink.list_events("run-t")
        if e.payload.get("tool") in {"filter_artifact", "preview_artifact"}
    ]
    assert len(mine) == 4  # call + result for each
    dump = " ".join(str(p) for p in mine)
    assert "SECRETVAL" not in dump
    assert "'rows'" not in dump and "delivered" not in dump and "'rows_count'" in dump


def test_in_memory_store_contract() -> None:
    ts = Toolset()
    aid = put_frame(ts, pl.DataFrame({"a": [1]}), "c")
    store = InMemoryArtifactStore()
    ref = store.put(ts.store.read_table(aid), ts.store.read_provenance(aid))
    assert store.read_table(ref.artifact_id)["a"].to_list() == [1]
    assert store.read_provenance(ref.artifact_id).parquet_sha256 == ref.parquet_sha256
    with pytest.raises(FileNotFoundError):
        store.read_table("art-missing")
    with pytest.raises(ValueError, match="invalid"):
        store.read_table("../x")


def test_roles_and_phases_are_enforced_by_the_gateway(ts: Toolset) -> None:
    aid = ts.sql()
    out = ts.call(
        "filter_artifact",
        {"artifact_id": aid, "limit": 1},
        agent=Agent.REPORTER,
        phase=Phase.REPORT,
    )
    assert err(out).code == "not_allowed"
    out = ts.call(
        "preview_artifact", {"artifact_id": aid}, agent=Agent.INVESTIGATOR, phase=Phase.PLAN
    )
    assert err(out).code == "not_allowed"
    ok = ts.call(
        "describe_artifact", {"artifact_id": aid}, agent=Agent.REPORTER, phase=Phase.REPORT
    )
    assert isinstance(ok, ToolResult)
