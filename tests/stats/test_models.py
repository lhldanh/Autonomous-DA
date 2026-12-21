"""Logistic regression and the two-proportion test against closed forms and published values."""

from __future__ import annotations

import math
import random

import pytest

from dataworker import stats
from dataworker.stats import (
    StatsError,
    logistic_regression,
    two_proportion_z_test,
)


def _two_by_two(a: int, b: int, c: int, d: int) -> tuple[list[int], list[list[float]]]:
    """a events / b non-events exposed, c events / d non-events unexposed."""
    y = [1] * a + [0] * b + [1] * c + [0] * d
    x = [[1.0]] * (a + b) + [[0.0]] * (c + d)
    return y, x


def test_single_binary_predictor_matches_closed_form() -> None:
    # b1 = ln(ad/bc), SE = sqrt(1/a+1/b+1/c+1/d), intercept = ln(c/d)
    y, x = _two_by_two(30, 20, 10, 40)
    r = logistic_regression(y, x, ["e"])
    t = r.terms[0]
    assert r.converged and r.n == 100 and r.events == 40
    assert t.coefficient == pytest.approx(math.log(30 * 40 / (20 * 10)), abs=1e-8)
    assert t.std_error == pytest.approx(math.sqrt(1 / 30 + 1 / 20 + 1 / 10 + 1 / 40), abs=1e-8)
    assert t.odds_ratio == pytest.approx(6.0, abs=1e-6)
    assert r.intercept.coefficient == pytest.approx(math.log(10 / 40), abs=1e-8)
    zc = 1.959963984540054
    assert t.or_ci_low == pytest.approx(math.exp(t.coefficient - zc * t.std_error), rel=1e-9)
    # p-value: Wald z = 1.7918 / 0.4564 = 3.926 -> p = 8.6e-5
    assert t.z == pytest.approx(3.9258, abs=1e-3) and t.p_value == pytest.approx(8.64e-5, rel=0.02)
    # AUC of a binary score = P(score_event > score_non) + half the ties
    p_e, p_n = 30 / 50, 10 / 50
    expected = (30 * 40 + 0.5 * (30 * 20 + 10 * 40)) / (40 * 60)
    assert p_e > p_n and r.auc == pytest.approx(expected, abs=1e-9)
    ll0 = 40 * math.log(0.4) + 60 * math.log(0.6)
    ll1 = 30 * math.log(0.6) + 20 * math.log(0.4) + 10 * math.log(0.2) + 40 * math.log(0.8)
    assert r.null_log_likelihood == pytest.approx(ll0, abs=1e-9)
    assert r.log_likelihood == pytest.approx(ll1, abs=1e-8)
    assert r.mcfadden_r2 == pytest.approx(1 - ll1 / ll0, abs=1e-9)
    assert not r.separation


def _simulate(n: int, seed: int) -> tuple[list[int], list[list[float]]]:
    rng = random.Random(seed)
    x = [[rng.gauss(0, 1), rng.gauss(5, 2), rng.gauss(0, 1)] for _ in range(n)]
    y = []
    for a, b, _c in x:
        eta = -0.5 + 1.0 * a - 0.3 * (b - 5)
        y.append(1 if rng.random() < 1 / (1 + math.exp(-eta)) else 0)
    return y, x


def test_multi_predictor_is_the_mle_and_recovers_the_truth() -> None:
    y, x = _simulate(6000, 7)
    r = logistic_regression(y, x, ["a", "b", "noise"])
    assert r.converged
    # score equations hold at the optimum: sum x_j (y - p) = 0 on the original scale
    b0, bs = r.intercept.coefficient, [t.coefficient for t in r.terms]
    p = [1 / (1 + math.exp(-(b0 + sum(c * v for c, v in zip(bs, row, strict=True))))) for row in x]
    assert sum(yi - pi for yi, pi in zip(y, p, strict=True)) == pytest.approx(0, abs=1e-5)
    for j in range(3):
        g = sum((yi - pi) * row[j] for yi, pi, row in zip(y, p, x, strict=True))
        assert g == pytest.approx(0, abs=1e-4)
    by = {t.name: t for t in r.terms}
    assert by["a"].coefficient == pytest.approx(1.0, abs=0.12)
    assert by["b"].coefficient == pytest.approx(-0.3, abs=0.06)
    assert by["noise"].p_value > 0.01  # a null predictor (fixed seed)
    assert abs(by["a"].z) > 10
    assert 0.5 < r.auc < 1 and 0 < r.mcfadden_r2 < 1


def test_standardized_effect_ranks_by_effect_per_sd() -> None:
    y, x = _simulate(6000, 7)
    r = logistic_regression(y, x, ["a", "b", "noise"])
    # per SD: a ~ 1.0 * 1 = 1.0; b ~ -0.3 * 2 = -0.6; noise ~ 0
    assert [e.name for e in r.standardized_effect] == ["a", "b", "noise"]
    assert [e.rank for e in r.standardized_effect] == [1, 2, 3]
    top = r.standardized_effect[0]
    assert top.standardized_coefficient == pytest.approx(1.0, abs=0.12)
    assert top.odds_ratio_per_sd == pytest.approx(math.exp(top.standardized_coefficient))
    assert top.or_per_sd_ci_low < top.odds_ratio_per_sd < top.or_per_sd_ci_high
    # raw-scale coefficient of b is much smaller than a's although its effect per SD is not
    by = {t.name: t for t in r.terms}
    assert by["b"].standardized_coefficient == pytest.approx(by["b"].coefficient * 2, abs=0.1)


def test_standardize_flag_changes_scale_not_inference() -> None:
    y, x = _simulate(3000, 3)
    raw = logistic_regression(y, x, ["a", "b", "c"])
    std = logistic_regression(y, x, ["a", "b", "c"], standardize=True)
    assert std.standardized and not raw.standardized
    for tr, ts in zip(raw.terms, std.terms, strict=True):
        assert ts.z == pytest.approx(tr.z, abs=1e-6)
        assert ts.p_value == pytest.approx(tr.p_value, abs=1e-9)
        assert ts.coefficient == pytest.approx(tr.standardized_coefficient, abs=1e-9)
    assert std.auc == pytest.approx(raw.auc) and std.log_likelihood == pytest.approx(
        raw.log_likelihood
    )


def test_affine_rescaling_of_a_predictor_scales_coefficient() -> None:
    y, x = _simulate(2000, 11)
    base = logistic_regression(y, x, ["a", "b", "c"])
    scaled = logistic_regression(y, [[r[0] * 10, r[1], r[2]] for r in x], ["a", "b", "c"])
    assert scaled.terms[0].coefficient == pytest.approx(base.terms[0].coefficient / 10, rel=1e-6)
    assert scaled.terms[0].p_value == pytest.approx(base.terms[0].p_value, rel=1e-6)


def test_perfect_separation_is_flagged() -> None:
    x = [[float(i)] for i in range(40)]
    y = [0] * 20 + [1] * 20
    r = logistic_regression(y, x, ["t"])
    assert r.separation and r.auc == pytest.approx(1.0)
    assert any("separation" in w for w in r.interpretation_warnings)


def test_low_events_per_predictor_warns() -> None:
    rng = random.Random(5)
    x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(200)]
    y = [1 if i < 8 else 0 for i in range(200)]
    r = logistic_regression(y, x, ["a", "b"])
    assert r.events_per_predictor == pytest.approx(4.0)
    assert any("events per predictor" in w for w in r.interpretation_warnings)


def test_collinear_predictors_warn_and_exact_collinearity_errors() -> None:
    rng = random.Random(9)
    base = [rng.gauss(0, 1) for _ in range(500)]
    x = [[v, v + rng.gauss(0, 0.05)] for v in base]
    y = [1 if rng.random() < 1 / (1 + math.exp(-v)) else 0 for v in base]
    r = logistic_regression(y, x, ["a", "b"])
    assert r.max_abs_predictor_correlation is not None and r.max_abs_predictor_correlation > 0.95
    assert any("strongly correlated" in w for w in r.interpretation_warnings)
    with pytest.raises(StatsError, match="collinear"):
        logistic_regression(y, [[v, 2 * v + 1] for v in base], ["a", "b"])


def test_logistic_input_errors() -> None:
    y, x = _two_by_two(5, 5, 5, 5)
    with pytest.raises(StatsError, match="only one class"):
        logistic_regression([1] * 20, x, ["e"])
    with pytest.raises(StatsError, match="constant"):
        logistic_regression(y, [[1.0]] * 20, ["e"])
    with pytest.raises(StatsError, match="binary"):
        logistic_regression([2, *y[1:]], x, ["e"])
    with pytest.raises(StatsError, match="at most 12"):
        logistic_regression(y, [[float(i)] * 13 for i in range(20)], [f"p{i}" for i in range(13)])
    with pytest.raises(StatsError, match="distinct"):
        logistic_regression(y, [[1.0, float(i)] for i in range(20)], ["a", "a"])


# -- proportions ----------------------------------------------------------------------------------


def test_two_proportion_newcombe_worked_example() -> None:
    # Newcombe (1998) example: 56/70 vs 48/80 -> d = 0.2000, 95% CI (0.0524, 0.3339) (method 10)
    r = two_proportion_z_test(56, 70, 48, 80)
    assert r.diff == pytest.approx(0.2)
    assert r.ci_low == pytest.approx(0.0524, abs=5e-5) and r.ci_high == pytest.approx(
        0.3339, abs=5e-5
    )
    # hand: pooled p = 104/150, se = sqrt(p(1-p)(1/70+1/80)) = 0.075465 -> z = 2.650
    assert r.z == pytest.approx(0.2 / 0.0754652, abs=1e-4)
    assert r.p_value == pytest.approx(0.00805, abs=2e-5)
    assert r.risk_ratio == pytest.approx((56 / 70) / (48 / 80))


def test_two_proportion_symmetry_and_degenerate_cases() -> None:
    ab = two_proportion_z_test(30, 100, 45, 120)
    ba = two_proportion_z_test(45, 120, 30, 100)
    assert ab.p_value == pytest.approx(ba.p_value) and ab.z == pytest.approx(-ba.z)
    assert ab.ci_low == pytest.approx(-ba.ci_high)
    same = two_proportion_z_test(20, 100, 20, 100)
    assert same.z == 0 and same.p_value == 1.0 and same.diff == 0
    zero = two_proportion_z_test(0, 50, 0, 60)
    assert zero.p_value == 1.0 and any("uninformative" in w for w in zero.interpretation_warnings)
    assert zero.risk_ratio is None
    small = two_proportion_z_test(1, 10, 6, 12)
    assert any("below 5" in w for w in small.interpretation_warnings)
    with pytest.raises(StatsError):
        two_proportion_z_test(11, 10, 1, 10)
    with pytest.raises(StatsError):
        two_proportion_z_test(0, 0, 1, 10)


def test_two_proportion_null_calibration() -> None:
    rng = random.Random(1)
    rejected = 0
    trials = 4000
    for _ in range(trials):
        xa = sum(rng.random() < 0.3 for _ in range(200))
        xb = sum(rng.random() < 0.3 for _ in range(200))
        rejected += two_proportion_z_test(xa, 200, xb, 200).p_value < 0.05
    assert 0.04 < rejected / trials < 0.06


def test_logistic_fit_stops_at_its_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit on many rows that keeps iterating is bounded in wall-clock time, not only in rounds."""
    monkeypatch.setattr(stats.models, "MAX_FIT_SECONDS", -1.0)
    rng = random.Random(3)
    x = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(400)]
    y = [1 if a + rng.gauss(0, 1) > 0 else 0 for a, _ in x]
    res = stats.logistic_regression(y, x, ["a", "b"])
    assert res.iterations == 1
    assert not res.converged
    assert any("limit" in w for w in res.interpretation_warnings)
