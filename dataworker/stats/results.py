"""Typed results. Every result carries ``interpretation_warnings`` (caveats a reader must see)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StatsError(ValueError):
    """Input cannot be analysed (too few values, constant data, ragged table, ...)."""


class StatResult(BaseModel):
    interpretation_warnings: list[str] = Field(default_factory=list)


class DescriptiveResult(StatResult):
    n: int
    n_dropped: int = 0  # None/NaN/inf values removed before computing
    mean: float
    sd: float | None = None  # sample standard deviation (n - 1)
    min: float
    q1: float
    median: float
    q3: float
    max: float
    skewness: float | None = None
    excess_kurtosis: float | None = None


class CorrelationResult(StatResult):
    method: Literal["pearson", "spearman"]
    n: int
    r: float
    ci_low: float | None = None
    ci_high: float | None = None
    confidence: float = 0.95
    p_value: float


class WelchResult(StatResult):
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    mean_diff: float  # mean_a - mean_b
    t: float
    df: float
    p_value: float  # two-sided
    ci_low: float
    ci_high: float
    confidence: float = 0.95


class MannWhitneyResult(StatResult):
    n_a: int
    n_b: int
    u: float  # U statistic of group a
    z: float  # normal approximation, tie-corrected variance, continuity corrected
    p_value: float  # two-sided
    rank_biserial: float  # in [-1, 1]; > 0 means values in a tend to be larger than in b
    n_tied_values: int = 0


class GroupComparison(StatResult):
    welch: WelchResult
    mann_whitney: MannWhitneyResult
    cohens_d: float | None = None
    rank_biserial: float


class ChiSquareResult(StatResult):
    chi2: float
    df: int
    p_value: float
    n: float
    cramers_v: float
    min_expected: float
    expected: list[list[float]]


class BootstrapResult(StatResult):
    statistic: Literal["mean", "median"]
    n: int
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_boot: int
    seed: int


class RegressionResult(StatResult):
    n: int
    slope: float
    intercept: float
    r_squared: float
    slope_se: float | None = None
    slope_ci_low: float | None = None
    slope_ci_high: float | None = None
    p_value: float | None = None  # for slope != 0
    residual_sd: float | None = None
    confidence: float = 0.95


class OutlierResult(StatResult):
    method: Literal["iqr", "zscore"]
    n: int
    threshold: float
    lower_bound: float
    upper_bound: float
    n_outliers: int
    outlier_indices: list[int] = Field(default_factory=list)  # positions in the input, capped
    outlier_values: list[float] = Field(default_factory=list)
    indices_truncated: bool = False


class PAdjustResult(StatResult):
    method: Literal["bonferroni", "holm", "benjamini_hochberg"]
    m: int
    alpha: float
    adjusted: list[float]
    rejected: list[bool]


class LogisticTerm(StatResult):
    name: str
    coefficient: float  # log-odds per unit (per SD when the fit was standardized)
    std_error: float
    z: float
    p_value: float  # two-sided Wald
    odds_ratio: float
    or_ci_low: float
    or_ci_high: float
    standardized_coefficient: float | None = None  # log-odds per 1 SD (None for the intercept)


class StandardizedEffect(StatResult):
    rank: int
    name: str
    standardized_coefficient: float  # log-odds per 1 SD of the predictor, others held fixed
    odds_ratio_per_sd: float
    or_per_sd_ci_low: float
    or_per_sd_ci_high: float
    p_value: float


class LogisticResult(StatResult):
    n: int
    events: int
    non_events: int
    n_predictors: int
    standardized: bool
    confidence: float = 0.95
    intercept: LogisticTerm
    terms: list[LogisticTerm]
    standardized_effect: list[StandardizedEffect]  # predictors ranked by |standardized coefficient|
    converged: bool
    iterations: int
    log_likelihood: float
    null_log_likelihood: float
    mcfadden_r2: float
    auc: float
    separation: bool = False
    events_per_predictor: float
    max_abs_predictor_correlation: float | None = None


class ProportionTestResult(StatResult):
    x_a: int
    n_a: int
    x_b: int
    n_b: int
    p_a: float
    p_b: float
    diff: float  # p_a - p_b
    ci_low: float  # Newcombe hybrid-score interval for the difference
    ci_high: float
    confidence: float = 0.95
    z: float  # pooled two-sample z statistic
    p_value: float  # two-sided
    risk_ratio: float | None = None  # p_a / p_b


class SummaryGroup(StatResult):
    label: str
    n: int
    mean: float
    sd: float


class SummaryPair(StatResult):
    """Welch t-test of two groups from their summaries (``a`` minus ``b``)."""

    group_a: str
    group_b: str
    n_a: int
    n_b: int
    mean_diff: float
    t: float
    df: float
    p_value: float  # two-sided, unadjusted
    p_adjusted: float | None = None  # Holm over all pairs (3+ groups only)
    ci_low: float  # unadjusted
    ci_high: float
    confidence: float = 0.95
    hedges_g: float | None = None  # None when both SDs are 0


class WelchAnovaResult(StatResult):
    f: float
    df1: float
    df2: float
    p_value: float
    eta_squared: float  # SS_between / SS_total from the summaries (classical decomposition)
    omega_squared: float  # less biased variant, floored at 0


class MeansSummaryResult(StatResult):
    groups: list[SummaryGroup]
    welch: SummaryPair | None = None  # 2 groups
    anova: WelchAnovaResult | None = None  # 3+ groups
    pairwise: list[SummaryPair] = Field(default_factory=list)  # 3+ groups, Holm-adjusted
    confidence: float = 0.95


class ProportionGroup(StatResult):
    label: str
    successes: int
    n: int
    proportion: float


class ProportionPair(StatResult):
    group_a: str
    group_b: str
    diff: float  # proportion_a - proportion_b
    ci_low: float  # Newcombe, unadjusted
    ci_high: float
    p_value: float  # two-sided pooled z, unadjusted
    p_adjusted: float  # Holm over all pairs


class ProportionHomogeneityResult(StatResult):
    """Chi-square test that 3+ groups share one proportion, plus pairwise tests."""

    groups: list[ProportionGroup]
    chi2: float
    df: int
    p_value: float
    n: int
    cramers_v: float
    min_expected: float
    pairwise: list[ProportionPair]


class PooledEffect(StatResult):
    effect: float
    se: float
    ci_low: float
    ci_high: float
    z: float
    p_value: float  # two-sided, effect != 0


class HeterogeneityGroup(StatResult):
    label: str
    n_a: int
    n_b: int
    effect: float  # arm A minus arm B (difference of means or risk difference)
    se: float
    ci_low: float
    ci_high: float
    weight_fixed: float  # share of the fixed-effect weight, sums to 1
    weight_random: float  # share of the random-effects weight, sums to 1
    z_vs_pooled: float  # (effect - fixed pooled) / SE of that difference
    p_vs_pooled: float  # two-sided, unadjusted
    p_adjusted: float  # Holm over the groups
    differs_from_pooled: bool  # p_adjusted < alpha


class ExcludedGroup(StatResult):
    label: str
    reason: str


class HeterogeneityResult(StatResult):
    """Does an A-versus-B effect differ across groups (Cochran's Q, I^2, DerSimonian-Laird)."""

    kind: Literal["means", "proportions"]
    effect_measure: str
    k: int  # groups used
    groups: list[HeterogeneityGroup]
    excluded: list[ExcludedGroup] = Field(default_factory=list)
    q: float
    df: int
    p_heterogeneity: float
    i_squared: float  # percent, 0 to 100
    tau_squared: float  # DerSimonian-Laird between-group variance of the effect
    fixed: PooledEffect
    random: PooledEffect
    confidence: float = 0.95
    alpha: float = 0.05
