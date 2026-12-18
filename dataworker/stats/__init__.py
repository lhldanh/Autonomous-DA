"""Statistics as pure functions (standard library only; no scipy). See docs/stats-and-catalog.md."""

from dataworker.stats import descriptive, models
from dataworker.stats.association import (
    average_ranks,
    chi_square_independence,
    correlation,
    linear_regression,
)
from dataworker.stats.compare import cohens_d, compare_groups, mann_whitney_u, welch_t_test
from dataworker.stats.descriptive import bootstrap_ci, describe, detect_outliers
from dataworker.stats.models import logistic_regression, two_proportion_z_test
from dataworker.stats.multiple import (
    adjust_p_values,
    benjamini_hochberg,
    bonferroni,
    multiple_comparison_warning,
)
from dataworker.stats.results import (
    BootstrapResult,
    ChiSquareResult,
    CorrelationResult,
    DescriptiveResult,
    GroupComparison,
    LogisticResult,
    LogisticTerm,
    MannWhitneyResult,
    OutlierResult,
    PAdjustResult,
    ProportionTestResult,
    RegressionResult,
    StandardizedEffect,
    StatsError,
    WelchResult,
)

__all__ = [
    "BootstrapResult",
    "ChiSquareResult",
    "CorrelationResult",
    "DescriptiveResult",
    "GroupComparison",
    "LogisticResult",
    "LogisticTerm",
    "MannWhitneyResult",
    "OutlierResult",
    "PAdjustResult",
    "ProportionTestResult",
    "RegressionResult",
    "StandardizedEffect",
    "StatsError",
    "WelchResult",
    "adjust_p_values",
    "average_ranks",
    "benjamini_hochberg",
    "bonferroni",
    "bootstrap_ci",
    "chi_square_independence",
    "cohens_d",
    "compare_groups",
    "correlation",
    "describe",
    "descriptive",
    "detect_outliers",
    "linear_regression",
    "logistic_regression",
    "mann_whitney_u",
    "models",
    "multiple_comparison_warning",
    "two_proportion_z_test",
    "welch_t_test",
]
