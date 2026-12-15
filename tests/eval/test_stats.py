"""Pure statistics: known values, edge cases, determinism."""

from __future__ import annotations

import math

import pytest

from dataworker.eval.stats import (
    cohens_kappa,
    is_flaky,
    majority_outcome,
    mcnemar_exact,
    mean,
    paired_bootstrap_diff,
    stdev,
    wilson_interval,
)


def test_wilson_known_values() -> None:
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-9) and lo == pytest.approx(0.7225, abs=1e-3)
    assert wilson_interval(0, 0) == pytest.approx((0.0, 1.0), abs=1e-9)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_mean_and_stdev() -> None:
    assert mean([]) is None and stdev([1.0]) is None
    assert stdev([1.0, 3.0]) == pytest.approx(math.sqrt(2))
    assert mean([1, 2, 3]) == 2


def test_majority_and_flaky() -> None:
    assert majority_outcome(2, 3) and not majority_outcome(1, 2) and not majority_outcome(0, 0)
    assert is_flaky(1, 3) and not is_flaky(3, 3) and not is_flaky(0, 3) and not is_flaky(1, 1)


def test_mcnemar_exact_known_values() -> None:
    assert mcnemar_exact(0, 0) == pytest.approx(1.0, abs=1e-9)
    assert mcnemar_exact(1, 5) == pytest.approx(0.21875)
    assert mcnemar_exact(5, 1) == pytest.approx(0.21875)
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 3) == pytest.approx(1.0, abs=1e-9)


def test_paired_bootstrap_is_deterministic_and_brackets_the_difference() -> None:
    a = [0.0, 1 / 3, 1.0, 0.0, 2 / 3, 1.0, 0.0, 1 / 3]
    b = [1.0, 2 / 3, 1.0, 1 / 3, 1.0, 1.0, 1 / 3, 2 / 3]
    r1 = paired_bootstrap_diff(a, b, n_boot=2000, seed=7)
    r2 = paired_bootstrap_diff(a, b, n_boot=2000, seed=7)
    assert r1 == r2
    assert r1.low <= r1.diff <= r1.high and r1.low > 0  # b is better on every task
    assert paired_bootstrap_diff(a, b, n_boot=2000, seed=8) != r1
    same = paired_bootstrap_diff(a, a, n_boot=200, seed=0)
    assert (same.diff, same.low, same.high) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_paired_bootstrap_validates_input() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        paired_bootstrap_diff([], [])


def test_cohens_kappa() -> None:
    assert cohens_kappa(0, 0, 0, 0) is None
    assert cohens_kappa(5, 0, 0, 5) == pytest.approx(1.0, abs=1e-9)
    assert cohens_kappa(5, 5, 5, 5) == pytest.approx(0.0, abs=1e-9)
    assert cohens_kappa(10, 0, 0, 0) is None  # no variation: undefined
