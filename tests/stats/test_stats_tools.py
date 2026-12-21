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
    assert "interpretation_warnings" not in out.data["description"]
    assert not out.truncated


def test_correlation_regression_match_textbook(env: Env) -> None:
    aid = env.put(DF)
    c = env.call("correlation", {"artifact_id": aid, "x": "x", "y": "y"})
    assert isinstance(c, ToolResult)
    assert c.data["result"]["r"] == pytest.approx(0.81642, abs=1e-4)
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
    assert out.data["result"]["chi2"] == pytest.approx(20 / 3, rel=1e-3)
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


# -- logistic_regression / proportion_test / mann_whitney ------------------------------------------


def _logit_df(n: int = 600, seed: int = 4) -> pl.DataFrame:
    import math
    import random

    rng = random.Random(seed)
    delay = [rng.gauss(10, 5) for _ in range(n)]
    freight = [rng.gauss(20, 8) for _ in range(n)]
    price = [rng.gauss(100, 40) for _ in range(n)]
    score = []
    for d, f in zip(delay, freight, strict=True):
        p = 1 / (1 + math.exp(-(-2.0 + 0.2 * d + 0.01 * f)))
        score.append(1 if rng.random() < p else 5)
    return pl.DataFrame({"delay": delay, "freight": freight, "price": price, "score": score})


def test_logistic_regression_threshold_outcome_ranks_factors(env: Env) -> None:
    aid = env.put(_logit_df())
    out = env.call(
        "logistic_regression",
        {
            "artifact_id": aid,
            "outcome": "score <= 2",
            "predictors": ["delay", "freight", "price"],
        },
    )
    assert isinstance(out, ToolResult), out
    assert out.artifact_ids == [aid]
    d = out.data
    assert d["outcome"] == "score <= 2" and d["n_dropped_missing"] == 0
    res = d["result"]
    assert res["n"] == 600 and res["events"] + res["non_events"] == 600 and res["converged"]
    assert res["standardized_effect"][0]["name"] == "delay"
    assert res["auc"] > 0.6 and 0 < res["mcfadden_r2"] < 1
    t = {x["name"]: x for x in res["terms"]}
    assert t["delay"]["odds_ratio"] > 1 and t["delay"]["p_value"] < 0.001
    assert "interpretation_warnings" not in res  # listed once, at the top level
    assert any("association" in w for w in d["interpretation_warnings"])


def test_logistic_regression_bool_and_01_columns_nulls_and_standardize(env: Env) -> None:
    df = _logit_df(300).with_columns(
        (pl.col("score") <= 2).alias("bad"),
        pl.when(pl.col("score") <= 2).then(1).otherwise(0).alias("bad01"),
    )
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) < 5).then(None).otherwise(pl.col("delay")).alias("delay")
    )
    df = df.with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise(pl.col("bad")).alias("bad")
    )
    aid = env.put(df)
    a = env.call(
        "logistic_regression",
        {
            "artifact_id": aid,
            "outcome": "bad",
            "predictors": ["delay", "price"],
            "standardize": True,
        },
    )
    b = env.call(
        "logistic_regression",
        {"artifact_id": aid, "outcome": "bad01", "predictors": ["delay", "price"]},
    )
    assert isinstance(a, ToolResult) and isinstance(b, ToolResult), (a, b)
    assert a.data["n_dropped_missing"] == 6 and b.data["n_dropped_missing"] == 5
    assert a.data["result"]["n"] == 294 and a.data["result"]["standardized"]
    assert any("dropped" in w for w in a.data["interpretation_warnings"])


def test_logistic_regression_errors(env: Env) -> None:
    aid = env.put(_logit_df(100).with_columns(pl.lit("t").alias("txt")))
    base = {"artifact_id": aid, "predictors": ["delay"]}
    bad_col = env.call("logistic_regression", {**base, "outcome": "nope"})
    assert isinstance(bad_col, ToolError) and bad_col.code == "unknown_column" and bad_col.hint
    not_binary = env.call("logistic_regression", {**base, "outcome": "score"})
    assert isinstance(not_binary, ToolError) and not_binary.code == "invalid_column_type"
    assert "score <= 2" in (not_binary.hint or "")
    leak = env.call(
        "logistic_regression", {**base, "outcome": "delay > 10", "predictors": ["delay", "price"]}
    )
    assert isinstance(leak, ToolError) and leak.code == "invalid_arguments"
    text = env.call("logistic_regression", {**base, "outcome": "score <= 2", "predictors": ["txt"]})
    assert isinstance(text, ToolError) and text.code == "invalid_column_type"
    many = env.call(
        "logistic_regression",
        {**base, "outcome": "score <= 2", "predictors": [f"c{i}" for i in range(13)]},
    )
    assert isinstance(many, ToolError) and many.code == "invalid_arguments"
    one_class = env.call("logistic_regression", {**base, "outcome": "score <= 0"})
    assert isinstance(one_class, ToolError) and one_class.code == "invalid_data"
    assert isinstance(
        env.call(
            "logistic_regression",
            {**base, "outcome": "score <= 2", "predictors": ["delay", "delay"]},
        ),
        ToolError,
    )


def test_logistic_regression_caps_rows_with_a_warning(env: Env, monkeypatch) -> None:
    from dataworker.tools import stats_tools

    monkeypatch.setattr(stats_tools, "MAX_LOGISTIC_ROWS", 200)
    out = env.call(
        "logistic_regression",
        {"artifact_id": env.put(_logit_df(500)), "outcome": "score <= 2", "predictors": ["delay"]},
    )
    assert isinstance(out, ToolResult), out
    assert out.data["result"]["n"] == 200
    assert any("random sample of 200 of 500" in w for w in out.data["interpretation_warnings"])


def test_proportion_test_counts_and_artifact_agree(env: Env) -> None:
    counts = env.call(
        "proportion_test", {"successes_a": 56, "n_a": 70, "successes_b": 48, "n_b": 80}
    )
    assert isinstance(counts, ToolResult), counts
    assert counts.data["result"]["diff"] == pytest.approx(0.2)
    assert counts.data["result"]["ci_low"] == pytest.approx(0.0524, abs=5e-5)
    grp = ["late"] * 70 + ["ok"] * 80
    bad = [1] * 56 + [0] * 14 + [1] * 48 + [0] * 32
    aid = env.put(pl.DataFrame({"g": grp, "bad": bad, "s": [1 if b else 5 for b in bad]}))
    art = env.call("proportion_test", {"artifact_id": aid, "outcome": "bad", "group_column": "g"})
    assert isinstance(art, ToolResult), art
    assert (art.data["group_a"], art.data["group_b"]) == ("late", "ok")  # sorted labels
    # sorted: late first -> p_a = 56/70, p_b = 48/80, same as counts
    assert art.data["result"]["z"] == pytest.approx(counts.data["result"]["z"])
    spec = env.call(
        "proportion_test",
        {
            "artifact_id": aid,
            "outcome": "s <= 1",
            "group_column": "g",
            "group_a": "ok",
            "group_b": "late",
        },
    )
    assert isinstance(spec, ToolResult) and spec.data["result"]["diff"] == pytest.approx(-0.2)


def test_proportion_test_argument_validation(env: Env) -> None:
    for args in (
        {},
        {"successes_a": 1, "n_a": 5},
        {"successes_a": 1, "n_a": 5, "successes_b": 2, "n_b": 5, "artifact_id": "x"},
        {"artifact_id": "x", "outcome": "bad"},
    ):
        out = env.call("proportion_test", args)
        assert isinstance(out, ToolError) and out.code == "invalid_arguments", args
    over = env.call("proportion_test", {"successes_a": 9, "n_a": 5, "successes_b": 2, "n_b": 5})
    assert isinstance(over, ToolError) and over.code == "invalid_data"


def test_mann_whitney_tool_hand_checked(env: Env) -> None:
    df = pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "g": ["a"] * 3 + ["b"] * 3})
    out = env.call(
        "mann_whitney", {"artifact_id": env.put(df), "value_column": "v", "group_column": "g"}
    )
    assert isinstance(out, ToolResult), out
    d = out.data
    assert d["result"]["u"] == 0 and d["result"]["rank_biserial"] == -1
    assert d["common_language_effect"] == 0 and (d["median_a"], d["median_b"]) == (2.0, 5.0)
    # ties: a = [1, 2, 2] vs b = [2, 3, 3]
    df2 = pl.DataFrame({"v": [1, 2, 2, 2, 3, 3], "g": ["a"] * 3 + ["b"] * 3})
    t = env.call(
        "mann_whitney", {"artifact_id": env.put(df2), "value_column": "v", "group_column": "g"}
    )
    assert isinstance(t, ToolResult)
    # pairs (a,b): 1<2,1<3,1<3 | 2=2,2<3,2<3 | 2=2,2<3,2<3 -> wins 0, ties 2 -> CL = 1/9
    assert t.data["common_language_effect"] == pytest.approx(1 / 9, rel=1e-3)
    assert t.data["result"]["n_tied_values"] == 5
    assert any("normal approximation" in w for w in t.data["interpretation_warnings"])


def test_new_stats_tools_are_investigator_and_verifier_only(env: Env) -> None:
    for tool in ("logistic_regression", "proportion_test", "mann_whitney"):
        assert tool in TOOL_NAMES and stats_call_limits()[tool] == 20
        out = env.call(tool, {}, agent=Agent.REPORTER, phase=Phase.REPORT)
        assert isinstance(out, ToolError) and out.code == "not_allowed", tool


# -- compare_means_summary / per-group proportion_test -----------------------------------------


def _summary_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "payment_type": ["card", "boleto", "voucher"],
            "order_count": [76_795, 19_784, 5_775],
            "avg_value": [160.0, 145.0, 65.0],
            "stddev_value": [220.0, 190.0, 100.0],
        }
    )


def test_compare_means_summary_autodetects_columns(env: Env) -> None:
    out = env.call("compare_means_summary", {"artifact_id": env.put(_summary_df())})
    assert isinstance(out, ToolResult), out
    d = out.data
    assert (d["group_column"], d["n_column"], d["mean_column"], d["spread_column"]) == (
        "payment_type",
        "order_count",
        "avg_value",
        "stddev_value",
    )
    res = d["result"]
    assert res["anova"]["df1"] == 2 and res["anova"]["p_value"] < 1e-6
    assert len(res["pairwise"]) == 3 and res["welch"] is None
    assert all(p["p_adjusted"] is not None for p in res["pairwise"])
    assert any("roughly normal" in w for w in d["interpretation_warnings"])


def test_compare_means_summary_two_groups_variance_and_explicit_columns(env: Env) -> None:
    df = pl.DataFrame({"g": ["x", "y"], "k": [30, 40], "m": [10.0, 12.0], "v": [4.0, 9.0]})
    out = env.call(
        "compare_means_summary",
        {
            "artifact_id": env.put(df),
            "group_column": "g",
            "n_column": "k",
            "mean_column": "m",
            "variance_column": "v",
        },
    )
    assert isinstance(out, ToolResult), out
    w = out.data["result"]["welch"]
    se2 = 4 / 30 + 9 / 40
    assert w["t"] == pytest.approx(-2 / se2**0.5, rel=1e-3) and w["mean_diff"] == pytest.approx(
        -2.0
    )
    assert out.data["result"]["anova"] is None


def test_compare_means_summary_errors_and_exclusions(env: Env) -> None:
    ambiguous = pl.DataFrame({"g": ["x", "y"], "a": [1, 2], "b": [1.0, 2.0], "c": [1.0, 2.0]})
    out = env.call("compare_means_summary", {"artifact_id": env.put(ambiguous)})
    assert isinstance(out, ToolError) and out.code == "invalid_arguments"
    both = env.call(
        "compare_means_summary",
        {"artifact_id": "x", "sd_column": "a", "variance_column": "b"},
    )
    assert isinstance(both, ToolError) and both.code == "invalid_arguments"
    df = pl.DataFrame(
        {
            "g": ["a", "b", "c"],
            "n": [50, 1, 60],
            "mean": [1.0, 2.0, 3.0],
            "sd": [1.0, None, 1.0],
        }
    )
    out = env.call("compare_means_summary", {"artifact_id": env.put(df)})
    assert isinstance(out, ToolResult), out
    assert out.data["result"]["welch"] is not None  # 'b' excluded: n < 2
    assert any("excluded" in w and "'b'" in w for w in out.data["interpretation_warnings"])
    neg = df.with_columns(sd=pl.Series([1.0, 1.0, -1.0]))
    bad = env.call("compare_means_summary", {"artifact_id": env.put(neg)})
    assert isinstance(bad, ToolError) and bad.code == "invalid_data"
    text = df.with_columns(n=pl.Series([1.5, 5.0, 5.0]))
    frac = env.call("compare_means_summary", {"artifact_id": env.put(text)})
    assert isinstance(frac, ToolError) and frac.code == "invalid_data"


def test_proportion_test_per_group_rows(env: Env) -> None:
    df = pl.DataFrame({"region": ["n", "s", "e"], "late": [30, 50, 70], "total": [100, 100, 100]})
    args = {
        "artifact_id": env.put(df),
        "group_column": "region",
        "successes_column": "late",
        "n_column": "total",
    }
    out = env.call("proportion_test", args)
    assert isinstance(out, ToolResult), out
    h = out.data["homogeneity"]
    assert out.data["result"] is None and h["chi2"] == pytest.approx(32.0) and h["df"] == 2
    assert len(h["pairwise"]) == 3 and h["pairwise"][0]["p_adjusted"] is not None
    two = env.call("proportion_test", {**args, "group_a": "n", "group_b": "e"})
    assert isinstance(two, ToolResult), two
    assert two.data["homogeneity"] is None and two.data["result"]["diff"] == pytest.approx(-0.4)
    assert (two.data["group_a"], two.data["group_b"]) == ("n", "e")
    one = env.call("proportion_test", {**args, "group_a": "n", "group_b": "nope"})
    assert isinstance(one, ToolError) and one.code == "invalid_data"
    bad = pl.DataFrame({"region": ["n", "s"], "late": [30, 150], "total": [100, 100]})
    over = env.call("proportion_test", {**args, "artifact_id": env.put(bad)})
    assert isinstance(over, ToolError) and over.code == "invalid_data"
    mixed = env.call("proportion_test", {**args, "outcome": "late"})
    assert isinstance(mixed, ToolError) and mixed.code == "invalid_arguments"
    partial = env.call("proportion_test", {"artifact_id": "x", "group_column": "region"})
    assert isinstance(partial, ToolError) and partial.code == "invalid_arguments"


def test_adjust_p_values_tool_accepts_holm(env: Env) -> None:
    out = env.call("adjust_p_values", {"p_values": [0.01, 0.04, 0.03], "method": "holm"})
    assert isinstance(out, ToolResult), out
    assert out.data["result"]["adjusted"] == pytest.approx([0.03, 0.06, 0.06])


@pytest.mark.parametrize("tool", ["linear_regression", "logistic_regression"])
def test_row_regressions_describe_the_row_cap_and_point_to_sql_aggregation(tool: str) -> None:
    """A regression reads the artifact's (capped) rows: the retrieved description must say so and
    name the aggregate-in-SQL route (the b11_1 investigator fetched a 10k sample instead)."""
    from dataworker.orchestrator.phases import Phase
    from dataworker.tools import Agent
    from tests.tools.toolset_env import Toolset

    specs = {
        s.name: s for s in Toolset().registry.list(agent=Agent.INVESTIGATOR, phase=Phase.EXECUTE)
    }
    text = specs[tool].description
    assert "capped" in text and "aggregate in SQL" in text
    assert ("compare_means_summary" if tool == "linear_regression" else "proportion_test") in text


def test_capped_artifact_warning_tells_to_aggregate_in_sql(env: Env) -> None:
    out = env.call(
        "linear_regression",
        {"artifact_id": env.put(DF, truncated=True), "x": "x", "y": "y"},
    )
    assert isinstance(out, ToolResult), out
    warns = " ".join(out.data["interpretation_warnings"])
    assert "capped subset" in warns and "Aggregate in SQL" in warns


# -- heterogeneity_test ----------------------------------------------------------------------


def _het_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "category": ["a", "b", "c", "d", "tiny"],
            "n_late": [400, 500, 450, 600, 1],
            "avg_late": [3.0, 3.1, 2.9, 4.5, 3.0],
            "sd_late": [1.2, 1.1, 1.3, 1.0, 0.0],
            "n_ontime": [4000, 5000, 4500, 6000, 50],
            "avg_ontime": [4.2, 4.3, 4.1, 4.4, 4.0],
            "sd_ontime": [1.0, 1.0, 1.1, 1.0, 1.0],
        }
    )


_HET_COLS = {
    "group_column": "category",
    "kind": "means",
    "n_a_column": "n_late",
    "n_b_column": "n_ontime",
    "mean_a_column": "avg_late",
    "sd_a_column": "sd_late",
    "mean_b_column": "avg_ontime",
    "sd_b_column": "sd_ontime",
    "arm_a": "late",
    "arm_b": "on time",
}


def test_heterogeneity_test_means(env: Env) -> None:
    out = env.call("heterogeneity_test", {"artifact_id": env.put(_het_df()), **_HET_COLS})
    assert isinstance(out, ToolResult), out
    d = out.data
    res = d["result"]
    assert (d["arm_a"], d["arm_b"]) == ("late", "on time")
    assert res["groups_included"] == 4 and res["df"] == 3 and res["p_heterogeneity"] < 1e-6
    assert res["excluded"]["ids"] == ["tiny"] and res["groups_total"] == 5
    flagged = {g["label"] for g in res["groups"] if g["differs_from_pooled"]}
    assert "d" in flagged
    assert res["fixed"]["effect"] < 0 and res["i_squared"] > 50
    assert any("excluded" in w for w in d["interpretation_warnings"])


def test_heterogeneity_test_proportions_and_nulls(env: Env) -> None:
    df = pl.DataFrame(
        {
            "country": ["x", "y", "z", "w"],
            "u_a": [1000, 1500, 800, None],
            "r_a": [200, 330, 100, 5],
            "u_b": [1000, 1400, 900, 50],
            "r_b": [150, 200, 120, 5],
        }
    )
    out = env.call(
        "heterogeneity_test",
        {
            "artifact_id": env.put(df),
            "group_column": "country",
            "kind": "proportions",
            "n_a_column": "u_a",
            "n_b_column": "u_b",
            "successes_a_column": "r_a",
            "successes_b_column": "r_b",
        },
    )
    assert isinstance(out, ToolResult), out
    res = out.data["result"]
    assert res["kind"] == "proportions" and res["groups_included"] == 3
    assert any("missing value" in w for w in out.data["interpretation_warnings"])


def test_heterogeneity_test_rejects_bad_calls(env: Env) -> None:
    aid = env.put(_het_df())
    bad = {**_HET_COLS, "kind": "proportions"}
    out = env.call("heterogeneity_test", {"artifact_id": aid, **bad})
    assert isinstance(out, ToolError)
    missing = {k: v for k, v in _HET_COLS.items() if k != "sd_b_column"}
    assert isinstance(env.call("heterogeneity_test", {"artifact_id": aid, **missing}), ToolError)
    one = env.put(_het_df().head(1))
    out = env.call("heterogeneity_test", {"artifact_id": one, **_HET_COLS})
    assert isinstance(out, ToolError) and out.code == "invalid_data"
    nan = _het_df().with_columns(pl.Series("avg_late", [float("nan")] * 5))
    out = env.call("heterogeneity_test", {"artifact_id": env.put(nan), **_HET_COLS})
    assert isinstance(out, ToolError) and out.code == "invalid_data"
    out = env.call("heterogeneity_test", {}, agent=Agent.REPORTER, phase=Phase.REPORT)
    assert isinstance(out, ToolError) and out.code == "not_allowed"
    assert "heterogeneity_test" in TOOL_NAMES and stats_call_limits()["heterogeneity_test"] == 20
