"""Every stats tool's serialized result for a 60-group input fits the gateway cap, summary first."""

from __future__ import annotations

import json
import random

import polars as pl

from dataworker.tools import ToolResult
from dataworker.tools.results import DEFAULT_MAX_RESULT_BYTES
from tests.stats.test_stats_tools import Env, env  # noqa: F401

K = 60
SOFT_BUDGET = 6_000


def _size(out: ToolResult) -> int:
    return len(json.dumps(out.data, ensure_ascii=False).encode())


def _ok(out: object) -> ToolResult:
    assert isinstance(out, ToolResult), out
    assert not out.truncated and "preview" not in out.data
    assert _size(out) < DEFAULT_MAX_RESULT_BYTES
    return out


def _per_group_df() -> pl.DataFrame:
    rng = random.Random(7)
    rows = []
    for i in range(K):
        na, nb = rng.randint(40, 4000), rng.randint(40, 4000)
        rows.append(
            {
                "category": f"category_name_{i:02d}",
                "n_a": na,
                "n_b": nb,
                "mean_a": 3.0 + rng.gauss(0, 0.6) - (1.5 if i % 3 == 0 else 0),
                "sd_a": 1.0 + rng.random(),
                "mean_b": 4.2 + rng.gauss(0, 0.1),
                "sd_b": 1.0 + rng.random(),
                "r_a": int(na * (0.2 + 0.2 * rng.random())),
                "r_b": int(nb * 0.2),
            }
        )
    rows.append(
        {
            "category": "tiny",
            "n_a": 1,
            "n_b": 1,
            "mean_a": 1.0,
            "sd_a": 1.0,
            "mean_b": 1.0,
            "sd_b": 1.0,
            "r_a": 0,
            "r_b": 0,
        }
    )
    return pl.DataFrame(rows)


def test_heterogeneity_60_groups_summary_first(env: Env) -> None:  # noqa: F811
    aid = env.put(_per_group_df())
    base = {
        "artifact_id": aid,
        "group_column": "category",
        "kind": "means",
        "n_a_column": "n_a",
        "n_b_column": "n_b",
        "mean_a_column": "mean_a",
        "sd_a_column": "sd_a",
        "mean_b_column": "mean_b",
        "sd_b_column": "sd_b",
    }
    out = _ok(env.call("heterogeneity_test", base))
    assert _size(out) < SOFT_BUDGET
    res = out.data["result"]
    keys = list(res)
    for k in ("q", "df", "i_squared", "tau_squared", "p_heterogeneity", "fixed", "random"):
        assert k in res
        assert keys.index(k) < keys.index("groups")
    assert res["groups_total"] == K + 1 and res["groups_included"] == K
    assert res["groups_excluded"] == 1 and res["excluded"]["ids"] == ["tiny"]
    assert res["groups_shown"] == len(res["groups"]) <= 25
    assert res["groups_flagged"] >= 1
    assert all(g["differs_from_pooled"] for g in res["groups"][:3])
    more = _ok(env.call("heterogeneity_test", {**base, "max_groups": 30}))
    assert len(more.data["result"]["groups"]) >= res["groups_shown"]
    small = _ok(env.call("heterogeneity_test", {**base, "max_groups": 3}))
    assert small.data["result"]["groups_shown"] >= 3
    prop = {k: v for k, v in base.items() if "mean" not in k and "sd" not in k}
    prop.update(kind="proportions", successes_a_column="r_a", successes_b_column="r_b")
    _ok(env.call("heterogeneity_test", prop))
    rejected = env.call("heterogeneity_test", {**base, "max_groups": 31})
    assert not isinstance(rejected, ToolResult)


def test_compare_means_and_proportions_60_groups(env: Env) -> None:  # noqa: F811
    full = _per_group_df().filter(pl.col("category") != "tiny")
    over = env.call(
        "compare_means_summary",
        {"artifact_id": env.put(full.select("category", "n_a", "mean_a", "sd_a"))},
    )
    assert not isinstance(over, ToolResult)  # the tool's own 20-group limit, a clean error
    df = full.head(20)
    out = _ok(
        env.call(
            "compare_means_summary",
            {
                "artifact_id": env.put(
                    df.select(
                        pl.col("category"),
                        pl.col("n_a").alias("n"),
                        pl.col("mean_a").alias("mean"),
                        pl.col("sd_a").alias("sd"),
                    )
                )
            },
        )
    )
    d = out.data
    assert d["groups_total"] == 20 and d["pairwise_total"] == 190
    assert d["pairwise_shown"] == len(d["result"]["pairwise"]) == 15
    assert list(d["result"]).index("anova") < list(d["result"]).index("groups")
    ps = [p["p_adjusted"] for p in d["result"]["pairwise"]]
    assert ps == sorted(ps)
    out = _ok(
        env.call(
            "proportion_test",
            {
                "artifact_id": env.put(df.select("category", "r_a", "n_a")),
                "group_column": "category",
                "successes_column": "r_a",
                "n_column": "n_a",
            },
        )
    )
    d = out.data
    assert d["groups_total"] == 20 and d["pairwise_total"] == 190
    assert len(d["homogeneity"]["pairwise"]) == d["pairwise_shown"] == 15
    assert list(d["homogeneity"]).index("chi2") < list(d["homogeneity"]).index("groups")


def test_other_stats_tools_60_groups_fit(env: Env) -> None:  # noqa: F811
    rng = random.Random(3)
    n = 600
    long = pl.DataFrame(
        {
            "v": [rng.gauss(0, 1) for _ in range(n)],
            "w": [rng.gauss(0, 1) for _ in range(n)],
            "g": [f"g{i % 2}" for i in range(n)],
            "cat": [f"c{i % 45}" for i in range(n)],
            "cat2": [f"d{rng.randrange(45)}" for _ in range(n)],
            "y": [rng.randrange(2) for _ in range(n)],
        }
    )
    aid = env.put(long)
    out = _ok(env.call("chi_square", {"artifact_id": aid, "column_a": "cat", "column_b": "cat2"}))
    assert out.data["result"]["chi2"] > 0
    _ok(env.call("mann_whitney", {"artifact_id": aid, "value_column": "v", "group_column": "g"}))
    _ok(env.call("compare_groups", {"artifact_id": aid, "value_column": "v", "group_column": "g"}))
    _ok(
        env.call(
            "logistic_regression",
            {"artifact_id": aid, "outcome": "y", "predictors": ["v", "w"]},
        )
    )
    _ok(env.call("describe_data", {"artifact_id": aid, "column": "v", "outliers": "iqr"}))
    _ok(env.call("correlation", {"artifact_id": aid, "x": "v", "y": "w"}))
    _ok(env.call("linear_regression", {"artifact_id": aid, "x": "v", "y": "w"}))
    adj = _ok(env.call("adjust_p_values", {"p_values": [i / 1e6 for i in range(1, 801)]}))
    assert adj.data["n_rejected"] >= 1 and len(adj.data["result"]["adjusted"]) == 100
    _ok(env.call("adjust_p_values", {"p_values": [i / 1000 for i in range(1, K + 1)]}))
