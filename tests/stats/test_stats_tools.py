"""Stats tools through the real PolicyGateway, reading artifacts from a LocalArtifactStore."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.execution.artifacts import Provenance
from dataworker.tools import (
    Agent,
    Phase,
    PolicyGateway,
    RunContext,
    ToolBudget,
    ToolError,
    ToolRegistry,
    ToolResult,
)
from dataworker.tools.stats_tools import TOOL_NAMES, register_stats_tools, stats_call_limits


def _prov(rows: int, truncated: bool = False) -> Provenance:
    return Provenance(
        normalized_sql="SELECT 1",
        original_sql_sha256="0" * 64,
        connector_kind="other",
        dialect="spark",
        tables=[],
        columns=[],
        started_at="2024-01-01T00:00:00Z",
        elapsed_ms=1,
        row_count=rows,
        row_cap=100,
        truncated=truncated,
        limit_enforced=None,
        executor_version="1",
        query_id=f"r1-q{rows}{truncated}",  # artifacts of run r1,
    )


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.store = LocalArtifactStore(tmp_path / "art")
        reg = ToolRegistry()
        register_stats_tools(reg, self.store)
        self.gateway = PolicyGateway(reg, InMemoryEventSink())
        self.ctx = RunContext("r1")

    def put(self, df: pl.DataFrame, truncated: bool = False) -> str:
        return self.store.put(df, _prov(df.height, truncated)).artifact_id

    def call(self, tool: str, args: dict, agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE):
        return self.gateway.call(agent, phase, tool, args, self.ctx)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


DF = pl.DataFrame(
    {
        "x": [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
        "y": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
        "grp": ["a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "b"],
        "cat": ["u", "v", "u", "v", "u", "v", "u", "v", "u", "v", None],
        "txt": ["t"] * 11,
    }
)


def test_describe_with_outliers_and_bootstrap(env: Env) -> None:
    aid = env.put(DF)
    out = env.call(
        "describe_data",
        {"artifact_id": aid, "column": "y", "outliers": "iqr", "bootstrap": "mean"},
    )
    assert isinstance(out, ToolResult), out
    assert out.artifact_ids == [aid]
    assert out.data["description"]["n"] == 11
    assert out.data["bootstrap"]["seed"] == 12345
    assert out.data["outliers"]["n_outliers"] == 0
    assert any("small" in w for w in out.data["interpretation_warnings"])
    # warnings are listed once, at the top level
    assert out.data["description"]["interpretation_warnings"] == []
    assert not out.truncated


def test_correlation_regression_match_textbook(env: Env) -> None:
    aid = env.put(DF)
    c = env.call("correlation", {"artifact_id": aid, "x": "x", "y": "y"})
    assert isinstance(c, ToolResult)
    assert c.data["result"]["r"] == pytest.approx(0.81642, abs=1e-5)
    r = env.call("linear_regression", {"artifact_id": aid, "x": "x", "y": "y"})
    assert isinstance(r, ToolResult)
    assert r.data["result"]["r_squared"] == pytest.approx(0.6665, abs=1e-4)
    s = env.call("correlation", {"artifact_id": aid, "x": "x", "y": "y", "method": "spearman"})
    assert isinstance(s, ToolResult) and s.data["result"]["method"] == "spearman"


def test_compare_groups(env: Env) -> None:
    aid = env.put(DF)
    out = env.call(
        "compare_groups", {"artifact_id": aid, "value_column": "y", "group_column": "grp"}
    )
    assert isinstance(out, ToolResult), out
    assert (out.data["group_a"], out.data["group_b"]) == ("a", "b")
    assert out.data["result"]["welch"]["n_a"] == 5 and out.data["result"]["welch"]["n_b"] == 6
    assert "cohens_d" in out.data["result"]


def test_compare_groups_needs_two_groups(env: Env) -> None:
    df = pl.DataFrame(
        {"v": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0], "g": ["a", "b", "c", "a", "b", "a", "b"]}
    )
    aid = env.put(df)
    out = env.call("compare_groups", {"artifact_id": aid, "value_column": "v", "group_column": "g"})
    assert isinstance(out, ToolError) and out.code == "invalid_arguments" and out.repairable
    assert out.hint and "a, b, c" in out.hint
    ok = env.call(
        "compare_groups",
        {
            "artifact_id": aid,
            "value_column": "v",
            "group_column": "g",
            "group_a": "a",
            "group_b": "b",
        },
    )
    assert isinstance(ok, ToolResult)
    assert any("3 groups" in w for w in ok.data["interpretation_warnings"])


def test_chi_square(env: Env) -> None:
    df = pl.DataFrame(
        {"a": ["x"] * 30 + ["y"] * 30, "b": ["p"] * 10 + ["q"] * 20 + ["p"] * 20 + ["q"] * 10}
    )
    out = env.call("chi_square", {"artifact_id": env.put(df), "column_a": "a", "column_b": "b"})
    assert isinstance(out, ToolResult), out
    assert out.data["result"]["chi2"] == pytest.approx(20 / 3)
    assert (out.data["n_rows"], out.data["n_cols"]) == (2, 2)


def test_chi_square_ignores_nulls_and_caps_categories(env: Env) -> None:
    out = env.call("chi_square", {"artifact_id": env.put(DF), "column_a": "cat", "column_b": "grp"})
    assert isinstance(out, ToolResult)
    assert any("null" in w for w in out.data["interpretation_warnings"])
    big = pl.DataFrame({"a": [str(i) for i in range(60)], "b": ["z"] * 60})
    err = env.call("chi_square", {"artifact_id": env.put(big), "column_a": "a", "column_b": "b"})
    assert isinstance(err, ToolError) and err.code == "invalid_data"


def test_adjust_p_values(env: Env) -> None:
    out = env.call("adjust_p_values", {"p_values": [0.01, 0.04, 0.03, 0.005]})
    assert isinstance(out, ToolResult)
    assert out.data["result"]["adjusted"] == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_truncated_artifact_is_flagged(env: Env) -> None:
    out = env.call("describe_data", {"artifact_id": env.put(DF, truncated=True), "column": "x"})
    assert isinstance(out, ToolResult)
    assert any("capped subset" in w for w in out.data["interpretation_warnings"])


@pytest.mark.parametrize(
    ("args", "code"),
    [
        ({"artifact_id": "art-doesnotexist", "column": "x"}, "not_found"),
        ({"artifact_id": "ART", "column": "x"}, "invalid_arguments"),
        ({"artifact_id": "../../etc/passwd", "column": "x"}, "invalid_arguments"),
        ({"artifact_id": "PLACEHOLDER", "column": "nope"}, "unknown_column"),
        ({"artifact_id": "PLACEHOLDER", "column": "txt"}, "invalid_column_type"),
        ({"artifact_id": "PLACEHOLDER", "column": "x", "path": "/etc/passwd"}, "invalid_arguments"),
    ],
)
def test_bad_inputs_become_tool_errors(env: Env, args: dict, code: str) -> None:
    if args["artifact_id"] == "PLACEHOLDER":
        args = {**args, "artifact_id": env.put(DF)}
    out = env.call("describe_data", args)
    assert isinstance(out, ToolError) and out.code == code
    if code in {"unknown_column", "invalid_column_type", "not_found"}:
        assert out.repairable and out.hint


def test_data_errors_map_to_repairable(env: Env) -> None:
    const = pl.DataFrame({"x": [1, 2, 3, 4], "y": [5, 5, 5, 5]})
    out = env.call("correlation", {"artifact_id": env.put(const), "x": "x", "y": "y"})
    assert isinstance(out, ToolError) and out.code == "invalid_data" and out.repairable


def test_phase_agent_allowlist_and_budget(env: Env) -> None:
    aid = env.put(DF)
    args = {"artifact_id": aid, "column": "x"}
    assert env.call("describe_data", args, phase=Phase.PLAN).code == "not_allowed"  # type: ignore[union-attr]
    assert env.call("describe_data", args, agent=Agent.PLANNER).code == "not_allowed"  # type: ignore[union-attr]
    assert isinstance(env.call("describe_data", args, agent=Agent.VERIFIER), ToolResult)
    limits = stats_call_limits(2)
    assert set(limits) == set(TOOL_NAMES)
    env.ctx = RunContext("r1", ToolBudget(max_calls_per_tool=limits))
    assert isinstance(env.call("describe_data", args), ToolResult)
    assert isinstance(env.call("describe_data", args), ToolResult)
    third = env.call("describe_data", args)
    assert isinstance(third, ToolError) and third.code == "budget_exceeded"


def test_results_fit_gateway_cap(env: Env) -> None:
    n = 5_000
    df = pl.DataFrame(
        {"v": [float(i % 97) for i in range(n)], "w": [float(i % 13) for i in range(n)]}
    )
    out = env.call(
        "describe_data",
        {"artifact_id": env.put(df), "column": "v", "outliers": "iqr", "bootstrap": "median"},
    )
    assert isinstance(out, ToolResult) and not out.truncated
    assert len(out.render()) < 4_000
