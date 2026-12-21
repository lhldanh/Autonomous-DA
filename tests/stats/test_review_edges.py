from __future__ import annotations

import pytest

from dataworker.stats.models import logistic_regression, two_proportion_z_test
from dataworker.stats.results import StatsError
from dataworker.stats.summary import GroupSummary, compare_means_summary


def test_anova_with_underflowing_variances_is_a_stats_error() -> None:
    groups = [GroupSummary(c, 5, float(i), 1e-200) for i, c in enumerate("abc")]
    with pytest.raises(StatsError):
        compare_means_summary(groups)


def test_anova_with_overflowing_variances_is_a_stats_error() -> None:
    groups = [GroupSummary(c, 5, float(i), 1e200) for i, c in enumerate("abc")]
    with pytest.raises(StatsError):
        compare_means_summary(groups)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.1])
def test_confidence_outside_the_open_unit_interval_is_a_stats_error(confidence: float) -> None:
    pair = [GroupSummary("a", 5, 1.0, 1.0), GroupSummary("b", 5, 2.0, 1.0)]
    with pytest.raises(StatsError):
        compare_means_summary(pair, confidence=confidence)
    with pytest.raises(StatsError):
        two_proportion_z_test(3, 10, 1, 10, confidence=confidence)
    with pytest.raises(StatsError):
        logistic_regression(
            [0, 1, 0, 1], [[1.0], [2.0], [3.0], [5.0]], ["x"], confidence=confidence
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_logistic_rejects_non_finite_predictors(bad: float) -> None:
    with pytest.raises(StatsError):
        logistic_regression([0, 1, 0, 1, 1], [[1.0], [2.0], [bad], [5.0], [4.0]], ["x"])
