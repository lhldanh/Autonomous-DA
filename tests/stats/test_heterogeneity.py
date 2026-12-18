"""heterogeneity_test against hand-computed values and a textbook meta-analysis (BCG)."""

from __future__ import annotations

import math

import pytest

from dataworker import stats
from dataworker.stats import MeanArms, ProportionArms, StatsError, heterogeneity_test, pool_effects

# BCG vaccine trials (Colditz et al. 1994; metafor dat.bcg): (TB+ vaccinated, TB- vaccinated,
# TB+ control, TB- control). Effect = log risk ratio, variance 1/a - 1/(a+b) + 1/c - 1/(c+d).
# Reference (metafor, DerSimonian-Laird): Q = 152.233 (12 df), I^2 = 92.12%, tau^2 = 0.3088,
# random-effects pooled log RR = -0.7141 (SE 0.1787).
BCG = [
    (4, 119, 11, 128), (6, 300, 29, 274), (3, 228, 11, 209), (62, 13536, 248, 12619),
    (33, 5036, 47, 5761), (180, 1361, 372, 1079), (8, 2537, 10, 619), (505, 87886, 499, 87892),
    (29, 7470, 45, 7232), (17, 1699, 65, 1600), (186, 50448, 141, 27197), (5, 2493, 3, 2338),
    (27, 16886, 29, 17825),
]  # fmt: skip


def test_bcg_textbook_meta_analysis() -> None:
    eff = [math.log((a / (a + b)) / (c / (c + d))) for a, b, c, d in BCG]
    var = [1 / a - 1 / (a + b) + 1 / c - 1 / (c + d) for a, b, c, d in BCG]
    r = pool_effects(eff, var)
    assert r.q == pytest.approx(152.233, abs=1e-3)
    assert r.df == 12 and r.p_heterogeneity < 1e-20
    assert r.i_squared == pytest.approx(92.12, abs=0.01)
    assert r.tau_squared == pytest.approx(0.3088, abs=1e-4)
    assert r.random.effect == pytest.approx(-0.7141, abs=1e-4)
    assert r.random.se == pytest.approx(0.1787, abs=1e-4)
    assert r.fixed.effect == pytest.approx(-0.4303, abs=1e-4)
    assert sum(r.weight_fixed) == pytest.approx(1.0) and sum(r.weight_random) == pytest.approx(1.0)


def test_hand_computed_three_groups_from_means() -> None:
    # sd 5, n 50 per arm -> variance of each difference is exactly 25/50 + 25/50 = 1
    groups = [
        MeanArms(lab, 50, 10.0 + d, 5.0, 50, 10.0, 5.0)
        for lab, d in zip("abc", (1, 2, 4), strict=True)
    ]
    r = heterogeneity_test(groups)
    # effects 1, 2, 4; unit weights: pooled 7/3, Q = 42/9, df 2, C = 2, tau^2 = (Q - 2) / 2
    assert [g.effect for g in r.groups] == pytest.approx([1.0, 2.0, 4.0])
    assert r.q == pytest.approx(42 / 9)
    assert r.df == 2 and r.k == 3
    assert r.p_heterogeneity == pytest.approx(math.exp(-(42 / 9) / 2))  # chi2 df=2 closed form
    assert r.i_squared == pytest.approx(100 * (42 / 9 - 2) / (42 / 9))
    assert r.tau_squared == pytest.approx((42 / 9 - 2) / 2)
    assert r.fixed.effect == pytest.approx(7 / 3) and r.fixed.se == pytest.approx(math.sqrt(1 / 3))
    assert r.random.effect == pytest.approx(7 / 3)
    assert r.random.se == pytest.approx(math.sqrt((1 + (42 / 9 - 2) / 2) / 3))
    assert r.fixed.ci_low == pytest.approx(7 / 3 - 1.959963984540054 * math.sqrt(1 / 3))
    g = r.groups[2]
    assert g.se == pytest.approx(1.0) and g.ci_high == pytest.approx(4 + 1.959963984540054)
    assert g.z_vs_pooled == pytest.approx((4 - 7 / 3) / math.sqrt(2 / 3))
    assert g.p_adjusted >= g.p_vs_pooled
    assert g.weight_fixed == pytest.approx(1 / 3)


def test_proportions_risk_difference() -> None:
    # group 1: 30/100 vs 20/100 (rd .1), group 2: 60/200 vs 40/200 (rd .1): identical effects
    r = heterogeneity_test(
        [ProportionArms("g1", 100, 30, 100, 20), ProportionArms("g2", 200, 60, 200, 40)]
    )
    assert r.kind == "proportions"
    assert [g.effect for g in r.groups] == pytest.approx([0.1, 0.1])
    v1 = 0.3 * 0.7 / 100 + 0.2 * 0.8 / 100
    assert r.groups[0].se == pytest.approx(math.sqrt(v1))
    assert r.q == pytest.approx(0.0, abs=1e-12) and r.i_squared == 0.0 and r.tau_squared == 0.0
    assert r.p_heterogeneity == pytest.approx(1.0)
    assert r.fixed.effect == pytest.approx(0.1)
    # differing effects: two groups with rd 0 and 0.3 and equal weights
    d = heterogeneity_test(
        [ProportionArms("x", 100, 50, 100, 50), ProportionArms("y", 100, 80, 100, 50)]
    )
    var = [0.25 / 100 + 0.25 / 100, 0.8 * 0.2 / 100 + 0.25 / 100]
    w = [1 / v for v in var]
    pooled = 0.3 * w[1] / sum(w)
    assert d.fixed.effect == pytest.approx(pooled)
    assert d.q == pytest.approx(w[0] * pooled**2 + w[1] * (0.3 - pooled) ** 2)


def test_flags_and_warnings() -> None:
    groups = [MeanArms(str(i), 400, 10.0, 5.0, 400, 10.0, 5.0) for i in range(5)]
    groups.append(MeanArms("odd", 400, 13.0, 5.0, 400, 10.0, 5.0))
    r = heterogeneity_test(groups)
    flagged = [g.label for g in r.groups if g.differs_from_pooled]
    assert flagged == ["odd"] and r.p_heterogeneity < 0.05
    small = heterogeneity_test(
        [MeanArms("a", 10, 1, 1, 10, 0, 1), MeanArms("b", 40, 0, 1, 40, 0, 1)]
    )
    assert any("fewer than 30" in w and "'a'" in w for w in small.interpretation_warnings)
    assert any("low power" in w for w in small.interpretation_warnings)


def test_unusable_groups_are_excluded_not_fatal() -> None:
    groups = [
        MeanArms("ok1", 50, 1.0, 2.0, 50, 0.0, 2.0),
        MeanArms("ok2", 60, 2.0, 2.0, 60, 0.0, 2.0),
        MeanArms("tiny", 1, 1.0, 0.0, 50, 0.0, 2.0),
        MeanArms("flat", 50, 1.0, 0.0, 50, 0.0, 2.0),
    ]
    r = heterogeneity_test(groups)
    assert r.k == 2
    assert {(x.label) for x in r.excluded} == {"tiny", "flat"}
    assert any("excluded" in w for w in r.interpretation_warnings)
    p = heterogeneity_test(
        [
            ProportionArms("a", 50, 10, 50, 5),
            ProportionArms("b", 50, 12, 50, 5),
            ProportionArms("zero", 50, 0, 50, 0),
        ]
    )
    assert [x.label for x in p.excluded] == ["zero"]
    with pytest.raises(StatsError, match="only 1 group"):
        heterogeneity_test([groups[0], groups[2], groups[3]])
    with pytest.raises(StatsError, match="only 0 group"):
        heterogeneity_test([])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_values_raise_stats_error(bad: float) -> None:
    ok = MeanArms("ok", 50, 1.0, 2.0, 50, 0.0, 2.0)
    for g in (
        MeanArms("x", 50, bad, 2.0, 50, 0.0, 2.0),
        MeanArms("x", 50, 1.0, bad, 50, 0.0, 2.0),
        MeanArms("x", 50, 1.0, 2.0, 50, bad, 2.0),
    ):
        with pytest.raises(StatsError):
            heterogeneity_test([ok, g])


def test_invalid_input_and_caps() -> None:
    ok = MeanArms("ok", 50, 1.0, 2.0, 50, 0.0, 2.0)
    with pytest.raises(StatsError, match="negative sd"):
        heterogeneity_test([ok, MeanArms("x", 50, 1.0, -2.0, 50, 0.0, 2.0)])
    with pytest.raises(StatsError, match="unique"):
        heterogeneity_test([ok, ok])
    with pytest.raises(StatsError, match="between 0 and"):
        heterogeneity_test([ok, MeanArms("x", 10**13, 1.0, 2.0, 50, 0.0, 2.0)])
    with pytest.raises(StatsError, match="whole number"):
        heterogeneity_test([ok, MeanArms("x", 5.5, 1.0, 2.0, 50, 0.0, 2.0)])  # type: ignore[arg-type]
    with pytest.raises(StatsError, match="successes"):
        heterogeneity_test([ProportionArms("a", 10, 11, 10, 1), ProportionArms("b", 10, 1, 10, 1)])
    with pytest.raises(StatsError, match="all be means"):
        heterogeneity_test([ok, ProportionArms("p", 10, 1, 10, 1)])  # type: ignore[list-item]
    with pytest.raises(StatsError, match="confidence"):
        heterogeneity_test([ok, MeanArms("x", 5, 1.0, 2.0, 5, 0.0, 2.0)], confidence=1.0)
    many = [MeanArms(str(i), 50, 1.0 + i % 3, 2.0, 50, 0.0, 2.0) for i in range(501)]
    with pytest.raises(StatsError, match="limit of 500"):
        heterogeneity_test(many)
    assert heterogeneity_test(many[:500]).k == 500


def test_extreme_scales_do_not_crash() -> None:
    huge = [
        MeanArms("a", 10**12, 1e300, 1e150, 10**12, 0.0, 1e150),
        MeanArms("b", 10**12, 2e300, 1e150, 10**12, 0.0, 1e150),
    ]
    with pytest.raises(StatsError):
        heterogeneity_test(huge)
    with pytest.raises(StatsError):
        heterogeneity_test(
            [
                MeanArms("a", 50, 1.0, 1e-200, 50, 0.0, 1e-200),
                MeanArms("b", 50, 2.0, 1e-200, 50, 0.0, 1e-200),
            ]
        )


def test_exported() -> None:
    assert stats.HeterogeneityResult is not None
