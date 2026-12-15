"""Numerical checks against textbook values and exact identities (no scipy available)."""

from __future__ import annotations

import math
import random
from statistics import NormalDist

import pytest

from dataworker.stats import (
    StatsError,
    adjust_p_values,
    benjamini_hochberg,
    bonferroni,
    bootstrap_ci,
    chi_square_independence,
    cohens_d,
    compare_groups,
    correlation,
    describe,
    detect_outliers,
    linear_regression,
    mann_whitney_u,
    multiple_comparison_warning,
    welch_t_test,
)
from dataworker.stats.distributions import (
    betainc_reg,
    chi2_sf,
    gammainc_lower_reg,
    gammainc_upper_reg,
    t_cdf,
    t_ppf,
)

# --- distributions -----------------------------------------------------------------------------

# Upper-tail chi-square critical values (e.g. NIST/SEMATECH e-Handbook sec. 1.3.6.7.4 table,
# Abramowitz & Stegun table 26.8): (df, alpha, critical value).
CHI2_CRIT = [
    (1, 0.05, 3.841459),
    (1, 0.01, 6.634897),
    (2, 0.05, 5.991465),
    (3, 0.05, 7.814728),
    (4, 0.05, 9.487729),
    (5, 0.05, 11.070498),
    (10, 0.05, 18.307038),
    (10, 0.01, 23.209251),
    (20, 0.05, 31.410433),
    (30, 0.05, 43.772972),
]


@pytest.mark.parametrize(("df", "alpha", "crit"), CHI2_CRIT)
def test_chi2_sf_matches_tables(df: int, alpha: float, crit: float) -> None:
    assert chi2_sf(crit, df) == pytest.approx(alpha, abs=2e-6)


def test_chi2_closed_forms() -> None:
    for x in (0.1, 1.0, 3.3, 9.0):
        assert chi2_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-12)
        assert chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-12)
        assert chi2_sf(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2), rel=1e-12)


def test_gamma_identities() -> None:
    for x in (0.2, 1.0, 5.0, 30.0):
        assert gammainc_lower_reg(1.0, x) == pytest.approx(1 - math.exp(-x), rel=1e-12)
        assert gammainc_lower_reg(0.5, x) == pytest.approx(math.erf(math.sqrt(x)), rel=1e-11)
        assert gammainc_lower_reg(3.2, x) + gammainc_upper_reg(3.2, x) == pytest.approx(1.0)
    assert gammainc_lower_reg(2.0, 0.0) == 0.0


# Two-sided Student t critical values, t_{1-alpha/2, df} (NIST e-Handbook t table).
T_CRIT = [(1, 12.7062047), (2, 4.3026527), (5, 2.5705818), (10, 2.2281389), (30, 2.0422725)]


@pytest.mark.parametrize(("df", "crit"), T_CRIT)
def test_t_distribution_matches_tables(df: int, crit: float) -> None:
    assert t_cdf(crit, df) == pytest.approx(0.975, abs=1e-7)
    assert t_ppf(0.975, df) == pytest.approx(crit, abs=1e-5)
    assert t_ppf(0.025, df) == pytest.approx(-crit, abs=1e-5)


def test_t_cdf_closed_forms() -> None:
    for t in (-3.0, -0.5, 0.0, 1.0, 2.7):
        assert t_cdf(t, 1) == pytest.approx(0.5 + math.atan(t) / math.pi, abs=1e-12)  # Cauchy
        assert t_cdf(t, 2) == pytest.approx(0.5 + t / (2 * math.sqrt(2 + t * t)), abs=1e-12)
    # large df -> normal
    assert t_cdf(1.96, 1e7) == pytest.approx(NormalDist().cdf(1.96), abs=1e-6)


def test_betainc_properties() -> None:
    rng = random.Random(1)
    for _ in range(50):
        a, b, x = rng.uniform(0.3, 20), rng.uniform(0.3, 20), rng.random()
        assert betainc_reg(a, b, x) + betainc_reg(b, a, 1 - x) == pytest.approx(1.0, abs=1e-12)
    assert betainc_reg(1, 1, 0.37) == pytest.approx(0.37, abs=1e-14)  # uniform
    assert betainc_reg(2, 1, 0.5) == pytest.approx(0.25, abs=1e-14)  # x^2


def test_t_cdf_monotone_and_symmetric() -> None:
    prev = 0.0
    for t in [x / 4 for x in range(-40, 41)]:
        c = t_cdf(t, 7.3)
        assert c >= prev
        assert c + t_cdf(-t, 7.3) == pytest.approx(1.0, abs=1e-12)
        prev = c


# --- descriptive -------------------------------------------------------------------------------


def test_describe_hand_checked() -> None:
    r = describe([2, 4, 4, 4, 5, 5, 7, 9, None, float("nan")])
    assert (r.n, r.n_dropped) == (8, 2)
    assert r.mean == 5.0
    assert r.sd == pytest.approx(math.sqrt(32 / 7))  # sample sd; population sd would be 2
    assert (r.min, r.median, r.max) == (2, 4.5, 9)
    assert (r.q1, r.q3) == (4.0, 5.5)  # type-7 quantiles
    assert any("very small" in w for w in r.interpretation_warnings)
    assert any("ignored" in w for w in r.interpretation_warnings)


def test_describe_skew_warning_and_errors() -> None:
    r = describe([1] * 30 + [100])
    assert r.skewness is not None and r.skewness > 1
    assert any("skewed" in w for w in r.interpretation_warnings)
    with pytest.raises(StatsError):
        describe([None, float("inf")])
    with pytest.raises(StatsError):
        describe([True, False])


def test_outliers() -> None:
    data = [10, 11, 12, 11, 10, 12, 11, 500, 10, None]
    r = detect_outliers(data)
    assert r.outlier_indices == [7] and r.outlier_values == [500]
    z = detect_outliers([*([10.0, 11.0] * 20), 60.0], method="zscore")
    assert z.n_outliers == 1
    with pytest.raises(StatsError):
        detect_outliers([1, 1, 1], method="zscore")
    small = detect_outliers([1, 2, 3, 4, 100], method="zscore")
    assert small.n_outliers == 0 and any("cannot flag" in w for w in small.interpretation_warnings)


def test_bootstrap_fixed_seed_and_coverage() -> None:
    xs = [float(i) for i in range(1, 41)]
    a = bootstrap_ci(xs, seed=7)
    assert a == bootstrap_ci(xs, seed=7)
    assert a != bootstrap_ci(xs, seed=8)
    assert a.estimate == 20.5 and a.ci_low < 20.5 < a.ci_high
    # analytic: se = sd/sqrt(n) = 11.69/6.32 = 1.85, so about +-3.6
    assert 2.5 < (a.ci_high - a.ci_low) / 2 < 4.5
    with pytest.raises(StatsError):
        bootstrap_ci([1.0])


# --- correlation / regression ------------------------------------------------------------------

# Anscombe (1973), Statistical Methods quartet I: r = 0.81642, slope 0.5001, intercept 3.0001,
# R^2 = 0.6665 (Wikipedia "Anscombe's quartet" summary table).
ANS_X = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ANS_Y = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]


def test_pearson_anscombe() -> None:
    r = correlation(ANS_X, ANS_Y)
    assert r.n == 11 and r.r == pytest.approx(0.81642, abs=5e-6)
    assert r.p_value == pytest.approx(0.00217, abs=5e-5)  # t=4.24, 9 df
    assert r.ci_low is not None and r.ci_high is not None
    assert r.ci_low < r.r < r.ci_high
    assert (r.ci_low, r.ci_high) == pytest.approx((0.4244, 0.9506), abs=2e-3)  # Fisher z


def test_regression_anscombe() -> None:
    r = linear_regression(ANS_X, ANS_Y)
    assert r.slope == pytest.approx(0.5001, abs=1e-4)
    assert r.intercept == pytest.approx(3.0001, abs=1e-4)
    assert r.r_squared == pytest.approx(0.6665, abs=1e-4)
    assert r.slope_se == pytest.approx(0.1179, abs=1e-4)
    assert r.p_value == pytest.approx(0.00217, abs=5e-5)
    assert r.slope_ci_low is not None and r.slope_ci_high is not None
    assert r.slope_ci_low < r.slope < r.slope_ci_high
    assert r.r_squared == pytest.approx(correlation(ANS_X, ANS_Y).r ** 2, abs=1e-12)


def test_correlation_properties() -> None:
    rng = random.Random(3)
    x = [rng.gauss(0, 1) for _ in range(60)]
    y = [2 * a + rng.gauss(0, 1) for a in x]
    r = correlation(x, y)
    assert r.r == pytest.approx(correlation(y, x).r)  # symmetric
    assert correlation(x, [-v for v in y]).r == pytest.approx(-r.r)
    assert correlation(x, [3 * v + 10 for v in y]).r == pytest.approx(r.r)  # affine invariant
    # monotone but non-linear: Spearman is exactly 1, Pearson is not
    xs = [1, 2, 3, 4, 5, 6, 7, 8]
    ys = [v**3 for v in xs]
    sp = correlation(xs, ys, "spearman")
    assert sp.r == pytest.approx(1.0) and sp.p_value == 0.0
    assert correlation(xs, ys).r < 1.0


def test_spearman_hand_checked_with_ties() -> None:
    # ranks x: 1 2 3 4 5; y=[1,2,2,4,5] -> ranks 1 2.5 2.5 4 5
    r = correlation([1, 2, 3, 4, 5], [1, 2, 2, 4, 5], "spearman")
    # Pearson of ranks: sxy=9.5, sxx=10, syy=9.5*... compute directly
    rx, ry = [1, 2, 3, 4, 5], [1, 2.5, 2.5, 4, 5]
    num = sum((a - 3) * (b - 3) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(10 * sum((b - 3) ** 2 for b in ry))
    assert r.r == pytest.approx(num / den)
    assert r.n == 5


def test_correlation_errors_and_missing() -> None:
    with pytest.raises(StatsError):
        correlation([1, 2, 3], [5, 5, 5])
    with pytest.raises(StatsError):
        correlation([1, 2], [1, 2])
    with pytest.raises(StatsError):
        correlation([1, 2, 3], [1, 2])
    r = correlation([1, 2, 3, 4, None], [2, 4, 5, 9, 10])
    assert r.n == 4 and any("dropped" in w for w in r.interpretation_warnings)


# --- two groups --------------------------------------------------------------------------------


def test_welch_hand_checked() -> None:
    # means 2 and 4, variances 1 and 4: se^2 = 1/3 + 4/3, t = -2/sqrt(5/3), df = 50/17
    r = welch_t_test([1, 2, 3], [2, 4, 6])
    assert r.t == pytest.approx(-2 / math.sqrt(5 / 3))
    assert r.df == pytest.approx(50 / 17)
    assert r.mean_diff == -2
    assert 0.2 < r.p_value < 0.3
    assert r.ci_low < -2 < r.ci_high


# Welch's t-test, Wikipedia worked example (15 values each): t = -2.46, p = 0.021 (df about 25).
WIKI_A = [27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4]
WIKI_B = [27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 20.5, 24.4]


def test_welch_textbook_example() -> None:
    r = welch_t_test(WIKI_A, WIKI_B)
    assert r.t == pytest.approx(-2.46, abs=0.01)
    assert r.df == pytest.approx(
        25.0, abs=0.6
    )  # source quotes ~24.5-25; exact formula tested above
    assert r.p_value == pytest.approx(0.021, abs=0.002)


def test_welch_null_calibration_and_symmetry() -> None:
    rng = random.Random(11)
    rejected = 0
    trials = 400
    for _ in range(trials):
        a = [rng.gauss(0, 1) for _ in range(15)]
        b = [rng.gauss(0, 3) for _ in range(25)]
        p = welch_t_test(a, b).p_value
        assert p == pytest.approx(welch_t_test(b, a).p_value, abs=1e-12)
        rejected += p < 0.05
    assert 0.02 < rejected / trials < 0.09  # nominal 5% under unequal variances


def test_mann_whitney_hand_checked() -> None:
    r = mann_whitney_u([1, 2, 3], [4, 5, 6])
    assert r.u == 0 and r.rank_biserial == -1.0
    # mean 4.5, var 9/12*7 = 5.25, z = (4.5 - 0.5)/sqrt(5.25)
    assert r.z == pytest.approx(-4 / math.sqrt(5.25))
    assert r.p_value == pytest.approx(2 * NormalDist().cdf(-4 / math.sqrt(5.25)))
    assert r.p_value == pytest.approx(0.0801, abs=1e-3)
    flipped = mann_whitney_u([4, 5, 6], [1, 2, 3])
    assert flipped.u == 9 and flipped.rank_biserial == 1.0 and flipped.p_value == r.p_value


def test_mann_whitney_ties() -> None:
    # a=[1,2,2], b=[2,3,3]: ranks of sorted [1,2,2,2,3,3] = 1,3,3,3,5.5,5.5; R_a = 1+3+3 = 7
    r = mann_whitney_u([1, 2, 2], [2, 3, 3])
    assert r.u == 1.0
    # ties: t=3 (value 2), t=2 (value 3): sum(t^3-t) = 24+6 = 30; var = 9/12*(7 - 30/30) = 4.5
    assert r.z == pytest.approx((abs(1 - 4.5) - 0.5) / math.sqrt(4.5) * -1)
    assert r.n_tied_values == 5
    ident = mann_whitney_u([2, 2], [2, 2])
    assert ident.p_value == 1.0


def test_mann_whitney_null_calibration() -> None:
    rng = random.Random(5)
    rejected = 0
    for _ in range(400):
        a = [rng.random() for _ in range(20)]
        b = [rng.random() for _ in range(20)]
        rejected += mann_whitney_u(a, b).p_value < 0.05
    assert 0.02 < rejected / 400 < 0.09


def test_effect_sizes() -> None:
    # pooled var = (2*1 + 2*4)/4 = 2.5; d = -2/sqrt(2.5)
    assert cohens_d([1, 2, 3], [2, 4, 6]) == pytest.approx(-2 / math.sqrt(2.5))
    # shift by exactly one pooled sd -> d = 1
    base = [1.0, 2.0, 3.0, 4.0, 5.0]
    sd = math.sqrt(2.5)
    assert cohens_d([v + sd for v in base], base) == pytest.approx(1.0)
    with pytest.raises(StatsError):
        cohens_d([1, 1], [1, 1])


def test_compare_groups_combined_and_warnings() -> None:
    r = compare_groups([1, 2, 3], [2, 4, 6])
    assert r.cohens_d == pytest.approx(-2 / math.sqrt(2.5))
    assert r.rank_biserial == r.mann_whitney.rank_biserial
    assert any("very small" in w for w in r.interpretation_warnings)
    assert len(r.interpretation_warnings) == len(set(r.interpretation_warnings))


# --- chi-square --------------------------------------------------------------------------------


def test_chi_square_2x2_hand_checked() -> None:
    # expected 15 everywhere; chi2 = 4 * 25/15 = 20/3; df=1; p = erfc(sqrt(chi2/2))
    r = chi_square_independence([[10, 20], [20, 10]])
    assert r.chi2 == pytest.approx(20 / 3)
    assert r.df == 1 and r.n == 60
    assert r.p_value == pytest.approx(math.erfc(math.sqrt(10 / 3)), rel=1e-10)
    assert r.p_value == pytest.approx(0.0098, abs=1e-4)
    assert r.cramers_v == pytest.approx(math.sqrt(20 / 3 / 60))
    assert r.expected == [[15.0, 15.0], [15.0, 15.0]]


def test_chi_square_3x2_df_and_independence() -> None:
    r = chi_square_independence([[10, 20], [20, 40], [30, 60]])  # exactly independent
    assert r.chi2 == pytest.approx(0.0, abs=1e-12) and r.df == 2
    assert r.p_value == pytest.approx(1.0) and r.cramers_v == pytest.approx(0.0, abs=1e-6)
    # df=2 closed form p = exp(-chi2/2)
    r2 = chi_square_independence([[30, 10], [10, 30], [20, 20]])
    assert r2.p_value == pytest.approx(math.exp(-r2.chi2 / 2), rel=1e-10)


def test_chi_square_sparse_warning_and_errors() -> None:
    r = chi_square_independence([[1, 2], [2, 1]])
    assert any("expected count < 5" in w for w in r.interpretation_warnings)
    with pytest.raises(StatsError):
        chi_square_independence([[5, 0], [3, 0]])  # one non-empty column
    with pytest.raises(StatsError):
        chi_square_independence([[1, 2], [3]])
    with pytest.raises(StatsError):
        chi_square_independence([[1, -2], [3, 4]])


# --- multiple comparisons ----------------------------------------------------------------------


def test_bonferroni_and_bh() -> None:
    p = [0.01, 0.04, 0.03, 0.005]
    assert bonferroni(p) == pytest.approx([0.04, 0.16, 0.12, 0.02])
    # BH: sorted 0.005,0.01,0.03,0.04 -> *4/rank = 0.02, 0.02, 0.04, 0.04
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    res = adjust_p_values(p, "benjamini_hochberg", alpha=0.05)
    assert all(res.rejected)
    assert adjust_p_values([0.5, 0.9], "bonferroni").adjusted == [1.0, 1.0]
    with pytest.raises(StatsError):
        adjust_p_values([1.5])


def test_bh_properties() -> None:
    rng = random.Random(9)
    for _ in range(50):
        p = [rng.random() ** 2 for _ in range(rng.randint(1, 30))]
        bh, bf = benjamini_hochberg(p), bonferroni(p)
        for raw, a, b in zip(p, bh, bf, strict=True):
            assert raw <= a + 1e-12 <= b + 1e-12 and a <= 1.0
        order = sorted(range(len(p)), key=lambda i: p[i])
        assert all(bh[order[i]] <= bh[order[i + 1]] + 1e-12 for i in range(len(p) - 1))


def test_multiple_comparison_warning() -> None:
    assert multiple_comparison_warning(1) is None
    w = multiple_comparison_warning(20)
    assert w is not None and "64%" in w  # 1 - 0.95^20 = 0.642
