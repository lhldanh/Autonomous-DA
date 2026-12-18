"""Exact tests from summary statistics, checked against published and hand-computed values."""

from __future__ import annotations

import math
import statistics

import pytest

from dataworker import stats
from dataworker.stats import GroupSummary as G
from dataworker.stats.summary import f_sf

# Welch (1947) / SciPy documentation example: t = -2.455, df = 24.99, p = 0.0214.
A1 = [27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4]
A2 = [27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 20.5, 24.4]


def _summary(label: str, x: list[float]) -> G:
    return G(label, len(x), statistics.fmean(x), statistics.stdev(x))


def test_welch_matches_the_published_example_and_the_raw_data_test() -> None:
    res = stats.compare_means_summary([_summary("a1", A1), _summary("a2", A2)])
    w = res.welch
    assert w is not None and res.anova is None and res.pairwise == []
    assert w.t == pytest.approx(-2.4554, abs=5e-4)
    assert w.df == pytest.approx(24.99, abs=5e-3)
    assert w.p_value == pytest.approx(0.0214, abs=5e-4)
    raw = stats.welch_t_test(A1, A2)
    assert (w.t, w.df, w.p_value) == pytest.approx((raw.t, raw.df, raw.p_value), rel=1e-12)
    assert (w.ci_low, w.ci_high) == pytest.approx((raw.ci_low, raw.ci_high), rel=1e-9)
    assert w.mean_diff == pytest.approx(raw.mean_diff)
    assert w.ci_low < w.mean_diff < w.ci_high
    # Hedges' g = d * J, with J = 1 - 3/(4(n1+n2)-9) and d from the pooled SD
    d = stats.cohens_d(A1, A2)
    assert w.hedges_g == pytest.approx(d * (1 - 3 / (4 * 30 - 9)), rel=1e-9)
    assert any("roughly normal" in x for x in res.interpretation_warnings)


def test_sd_zero_in_one_group_is_fine_for_two_groups_but_not_for_anova() -> None:
    res = stats.compare_means_summary([G("a", 10, 5.0, 0.0), G("b", 12, 6.0, 1.0)])
    assert res.welch is not None and res.welch.df == pytest.approx(11.0)  # only b has variance
    with pytest.raises(stats.StatsError, match="zero variance"):
        stats.compare_means_summary([G("a", 10, 5, 0), G("b", 12, 6, 1), G("c", 9, 7, 2)])
    with pytest.raises(stats.StatsError, match="both have zero variance"):
        stats.compare_means_summary([G("a", 10, 5, 0), G("b", 12, 6, 0)])


def test_welch_anova_hand_computed() -> None:
    groups = [G("a", 10, 5.0, 1.0), G("b", 20, 6.0, 2.0), G("c", 30, 8.0, 3.0)]
    # by hand: w = n/s^2 = 10, 5, 10/3; W = 55/3; weighted mean = (50+30+80/3)/W
    w = [10.0, 5.0, 10.0 / 3.0]
    big_w = sum(w)
    m = (10 * 5 + 5 * 6 + (10 / 3) * 8) / big_w
    lam = sum((1 - wi / big_w) ** 2 / (n - 1) for wi, n in zip(w, (10, 20, 30), strict=True))
    num = (10 * (5 - m) ** 2 + 5 * (6 - m) ** 2 + (10 / 3) * (8 - m) ** 2) / 2
    f = num / (1 + 2 * 1 / 8 * lam)
    df2 = 8 / (3 * lam)
    res = stats.welch_anova(groups)
    assert res.f == pytest.approx(f, rel=1e-12) and res.df1 == 2
    assert res.df2 == pytest.approx(df2, rel=1e-12)
    assert 0 < res.p_value < 0.01
    # classical sums of squares: grand mean 41/6; SSB = 10*(11/6)^2 + 20*(5/6)^2 + 30*(7/6)^2
    ssb, ssw = 265 / 3, 9 * 1 + 19 * 4 + 29 * 9
    assert res.eta_squared == pytest.approx(ssb / (ssb + ssw))
    msw = ssw / 57
    assert res.omega_squared == pytest.approx((ssb - 2 * msw) / (ssb + ssw + msw))


def test_two_group_welch_anova_equals_the_squared_t_test() -> None:
    a, b = _summary("a1", A1), _summary("a2", A2)
    t = stats.welch_from_summary(a, b)
    anova = stats.welch_anova([a, b])
    assert anova.f == pytest.approx(t.t**2, rel=1e-12)
    assert anova.df2 == pytest.approx(t.df, rel=1e-12)
    assert anova.p_value == pytest.approx(t.p_value, rel=1e-9)


def test_f_survival_function_against_critical_values_and_numeric_integration() -> None:
    assert f_sf(3.708, 3, 10) == pytest.approx(0.05, abs=5e-4)  # F(3,10) 95th percentile
    assert f_sf(3.885, 2, 12) == pytest.approx(0.05, abs=5e-4)
    assert f_sf(0.0, 2, 12) == 1.0

    def pdf(x: float, d1: float, d2: float) -> float:
        lb = math.lgamma((d1 + d2) / 2) - math.lgamma(d1 / 2) - math.lgamma(d2 / 2)
        return math.exp(
            lb + (d1 / 2) * math.log(d1 / d2) + (d1 / 2 - 1) * math.log(x)
            - ((d1 + d2) / 2) * math.log(1 + d1 * x / d2)
        )  # fmt: skip

    d1, d2, f = 4.0, 17.5, 2.9
    steps = 200_000  # integrate the density from f to a far upper limit (Simpson)
    hi = 400.0
    h = (hi - f) / steps
    tail = pdf(f, d1, d2) + pdf(hi, d1, d2)
    tail += sum((4 if i % 2 else 2) * pdf(f + i * h, d1, d2) for i in range(1, steps))
    assert f_sf(f, d1, d2) == pytest.approx(tail * h / 3, abs=2e-4)


def test_pairwise_welch_with_holm_adjustment() -> None:
    groups = [G("a", 40, 10.0, 2.0), G("b", 50, 10.5, 2.5), G("c", 60, 12.5, 3.0)]
    res = stats.compare_means_summary(groups)
    assert res.anova is not None and res.welch is None and len(res.pairwise) == 3
    raw = [p.p_value for p in res.pairwise]
    assert [(p.group_a, p.group_b) for p in res.pairwise] == [("a", "b"), ("a", "c"), ("b", "c")]
    adj = [p.p_adjusted for p in res.pairwise]
    assert adj == pytest.approx(stats.holm(raw))
    assert all(q is not None and q >= p for p, q in zip(raw, adj, strict=True))
    assert any("Holm" in w for w in res.interpretation_warnings)


def test_holm_hand_checked_and_inside_adjust_p_values() -> None:
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    out = stats.adjust_p_values([0.01, 0.04, 0.03], "holm")
    assert out.adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert out.rejected == [True, False, False]


def test_validation_and_warnings() -> None:
    with pytest.raises(stats.StatsError, match="n >= 2"):
        stats.compare_means_summary([G("a", 1, 5, 1), G("b", 10, 6, 1)])
    with pytest.raises(stats.StatsError, match="negative"):
        stats.compare_means_summary([G("a", 5, 5, -1), G("b", 10, 6, 1)])
    with pytest.raises(stats.StatsError, match="unique"):
        stats.compare_means_summary([G("a", 5, 5, 1), G("a", 10, 6, 1)])
    with pytest.raises(stats.StatsError, match="at least 2 groups"):
        stats.compare_means_summary([G("a", 5, 5, 1)])
    with pytest.raises(stats.StatsError, match="exceed"):
        stats.compare_means_summary([G(str(i), 5, i, 1) for i in range(25)])
    tiny = stats.compare_means_summary([G("a", 3, 5, 1), G("b", 1000, 6, 1)])
    assert any("tiny n" in w and "'a' (n=3)" in w for w in tiny.interpretation_warnings)
    assert any("unbalanced" in w for w in tiny.interpretation_warnings)


def test_proportions_homogeneity_hand_computed() -> None:
    groups = [("a", 30, 100), ("b", 50, 100), ("c", 70, 100)]
    res = stats.proportions_homogeneity(groups)
    # expected 50/50 in every cell: chi2 = 2 * 400/50 + 0 + ... = 32, df 2, p = exp(-chi2/2)
    assert res.chi2 == pytest.approx(32.0) and res.df == 2 and res.n == 300
    assert res.p_value == pytest.approx(math.exp(-16), rel=1e-9)
    assert res.cramers_v == pytest.approx(math.sqrt(32 / 300))
    assert [(p.group_a, p.group_b) for p in res.pairwise] == [("a", "b"), ("a", "c"), ("b", "c")]
    ac = res.pairwise[1]
    pooled = stats.two_proportion_z_test(30, 100, 70, 100)
    assert ac.p_value == pytest.approx(pooled.p_value) and ac.diff == pytest.approx(-0.4)
    assert [p.p_adjusted for p in res.pairwise] == pytest.approx(
        stats.holm([p.p_value for p in res.pairwise])
    )
    with pytest.raises(stats.StatsError, match="at least 3"):
        stats.proportions_homogeneity(groups[:2])
    with pytest.raises(stats.StatsError, match="successes"):
        stats.proportions_homogeneity([("a", 5, 4), *groups[1:]])
