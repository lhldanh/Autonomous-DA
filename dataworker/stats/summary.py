"""Exact tests from per-group summary statistics (n, mean, sd), as produced by a SQL
``GROUP BY`` with ``COUNT``, ``AVG`` and ``STDDEV_SAMP``: Welch t-test, Welch's ANOVA with
Holm-adjusted pairwise Welch tests, and a chi-square test of homogeneity of proportions. They
use every row of the population, so nothing has to be sampled."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dataworker.stats.association import chi_square_independence
from dataworker.stats.descriptive import size_warnings
from dataworker.stats.distributions import betainc_reg, t_ppf, t_two_sided_p
from dataworker.stats.models import two_proportion_z_test
from dataworker.stats.multiple import holm
from dataworker.stats.results import (
    MeansSummaryResult,
    ProportionGroup,
    ProportionHomogeneityResult,
    ProportionPair,
    StatsError,
    SummaryGroup,
    SummaryPair,
    WelchAnovaResult,
)

MAX_GROUPS = 20  # 190 pairwise tests; more groups should be filtered or merged in SQL
TINY_N = 5

NORMALITY_NOTE = (
    "means-based tests assume a roughly normal sampling distribution of each mean; skew and "
    "outliers cannot be checked from summaries, but a large n makes this reasonable"
)


@dataclass(frozen=True)
class GroupSummary:
    label: str
    n: int
    mean: float
    sd: float


def f_sf(f: float, df1: float, df2: float) -> float:
    """Upper tail of the F distribution via the regularized incomplete beta function."""
    if f <= 0:
        return 1.0
    return betainc_reg(df2 / 2.0, df1 / 2.0, df2 / (df2 + df1 * f))


def welch_from_summary(a: GroupSummary, b: GroupSummary, confidence: float = 0.95) -> SummaryPair:
    """Welch's unequal-variance t-test of ``a`` minus ``b`` (two-sided), CI and Hedges' g."""
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    sea, seb = a.sd * a.sd / a.n, b.sd * b.sd / b.n
    se2 = sea + seb
    if not math.isfinite(se2):
        raise StatsError(f"groups '{a.label}' and '{b.label}': the variance overflows")
    if se2 == 0:
        raise StatsError(
            f"groups '{a.label}' and '{b.label}' both have zero variance; the t statistic is "
            "undefined"
        )
    diff = a.mean - b.mean
    t = diff / math.sqrt(se2)
    df = se2**2 / (sea**2 / (a.n - 1) + seb**2 / (b.n - 1))
    half = t_ppf(0.5 + confidence / 2.0, df) * math.sqrt(se2)
    sp2 = ((a.n - 1) * a.sd * a.sd + (b.n - 1) * b.sd * b.sd) / (a.n + b.n - 2)
    g: float | None = None
    if sp2 > 0:
        correction = 1.0 - 3.0 / (4.0 * (a.n + b.n) - 9.0)  # Hedges' small-sample factor J
        g = diff / math.sqrt(sp2) * correction
    return SummaryPair(
        group_a=a.label,
        group_b=b.label,
        n_a=a.n,
        n_b=b.n,
        mean_diff=diff,
        t=t,
        df=df,
        p_value=min(1.0, t_two_sided_p(t, df)),
        ci_low=diff - half,
        ci_high=diff + half,
        confidence=confidence,
        hedges_g=g,
    )


def welch_anova(groups: Sequence[GroupSummary]) -> WelchAnovaResult:
    """Welch's heteroscedastic one-way ANOVA (Welch 1951). Needs every ``sd`` > 0.

    ``w_i = n_i / s_i^2``, ``m = sum(w_i x_i) / sum(w_i)``,
    ``F = [sum w_i (x_i - m)^2 / (k-1)] / [1 + 2(k-2)/(k^2-1) * A]`` with
    ``A = sum (1 - w_i/W)^2 / (n_i-1)``; ``df1 = k-1``, ``df2 = (k^2-1) / (3A)``.
    eta^2 and omega^2 come from the classical sums of squares rebuilt from the summaries.
    """
    k = len(groups)
    if k < 2:
        raise StatsError("need at least 2 groups")
    if any(g.sd == 0 for g in groups):
        raise StatsError("a group has zero variance; Welch's ANOVA is undefined")
    var = [g.sd * g.sd for g in groups]  # (a power would raise on overflow)
    w = [g.n / v if v > 0 else math.inf for g, v in zip(groups, var, strict=True)]
    total_w = sum(w)
    if not all(math.isfinite(wi) and wi > 0 for wi in w) or not math.isfinite(total_w):
        raise StatsError("a group variance under- or overflows; Welch's ANOVA is undefined")
    centre = sum(wi * g.mean for wi, g in zip(w, groups, strict=True)) / total_w
    a_term = sum((1.0 - wi / total_w) ** 2 / (g.n - 1) for wi, g in zip(w, groups, strict=True))
    numerator = sum(wi * (g.mean - centre) ** 2 for wi, g in zip(w, groups, strict=True)) / (k - 1)
    denominator = 1.0 + 2.0 * (k - 2) / (k * k - 1) * a_term
    f = numerator / denominator
    df1, df2 = k - 1.0, (k * k - 1.0) / (3.0 * a_term)
    n_total = sum(g.n for g in groups)
    grand = sum(g.n * g.mean for g in groups) / n_total
    ssb = sum(g.n * (g.mean - grand) ** 2 for g in groups)
    ssw = sum((g.n - 1) * g.sd * g.sd for g in groups)
    msw = ssw / (n_total - k)
    sst = ssb + ssw
    return WelchAnovaResult(
        f=f,
        df1=df1,
        df2=df2,
        p_value=min(1.0, f_sf(f, df1, df2)),
        eta_squared=ssb / sst,
        omega_squared=max(0.0, (ssb - (k - 1) * msw) / (sst + msw)),
        interpretation_warnings=[
            "eta/omega squared are approximations rebuilt from group summaries (classical "
            "sums of squares, equal-variance weighting)"
        ],
    )


def compare_means_summary(
    groups: Sequence[GroupSummary], confidence: float = 0.95
) -> MeansSummaryResult:
    """Welch t-test (2 groups) or Welch's ANOVA + Holm-adjusted pairwise Welch tests (3+)."""
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    labels = [g.label for g in groups]
    if len(set(labels)) != len(labels):
        raise StatsError("group labels must be unique (one row per group)")
    for g in groups:
        if g.n < 2:
            raise StatsError(f"group '{g.label}' has n={g.n}; each group needs n >= 2")
        if not (math.isfinite(g.mean) and math.isfinite(g.sd)) or g.sd < 0:
            raise StatsError(f"group '{g.label}' has a non-finite mean or a negative/NaN sd")
    if len(groups) < 2:
        raise StatsError("need at least 2 groups")
    if len(groups) > MAX_GROUPS:
        raise StatsError(
            f"{len(groups)} groups exceed the limit of {MAX_GROUPS}; filter or merge groups in SQL"
        )
    warnings: list[str] = []
    tiny = [g for g in groups if g.n < TINY_N]
    if tiny:
        shown = ", ".join(f"'{g.label}' (n={g.n})" for g in tiny[:5])
        warnings.append(f"{len(tiny)} group(s) have tiny n: {shown}; their estimates are unstable")
    else:
        warnings.extend(size_warnings(min(g.n for g in groups), "smallest group"))
    warnings.append(NORMALITY_NOTE)
    summaries = [SummaryGroup(label=g.label, n=g.n, mean=g.mean, sd=g.sd) for g in groups]
    if len(groups) == 2:
        pair = welch_from_summary(groups[0], groups[1], confidence)
        if max(groups[0].n, groups[1].n) / min(groups[0].n, groups[1].n) > 3:
            warnings.append(f"unbalanced groups ({groups[0].n} vs {groups[1].n})")
        return MeansSummaryResult(
            groups=summaries, welch=pair, confidence=confidence, interpretation_warnings=warnings
        )
    anova = welch_anova(groups)
    pairs = [
        welch_from_summary(groups[i], groups[j], confidence)
        for i in range(len(groups))
        for j in range(i + 1, len(groups))
    ]
    adjusted = holm([p.p_value for p in pairs])
    pairs = [p.model_copy(update={"p_adjusted": q}) for p, q in zip(pairs, adjusted, strict=True)]
    warnings.append(
        f"{len(pairs)} pairwise Welch tests: p_adjusted is Holm-adjusted; the confidence "
        "intervals are not adjusted"
    )
    warnings.extend(anova.interpretation_warnings)
    return MeansSummaryResult(
        groups=summaries,
        anova=anova.model_copy(update={"interpretation_warnings": []}),
        pairwise=pairs,
        confidence=confidence,
        interpretation_warnings=list(dict.fromkeys(warnings)),
    )


def proportions_homogeneity(
    groups: Sequence[tuple[str, int, int]], confidence: float = 0.95
) -> ProportionHomogeneityResult:
    """Chi-square test of homogeneity for 3+ ``(label, successes, n)`` groups, with all pairwise
    two-proportion tests Holm-adjusted."""
    if len(groups) < 3:
        raise StatsError("need at least 3 groups")
    if len(groups) > MAX_GROUPS:
        raise StatsError(
            f"{len(groups)} groups exceed the limit of {MAX_GROUPS}; filter or merge groups in SQL"
        )
    if len({g[0] for g in groups}) != len(groups):
        raise StatsError("group labels must be unique (one row per group)")
    for label, x, n in groups:
        if n < 1 or not 0 <= x <= n:
            raise StatsError(f"group '{label}': successes must be between 0 and n (n >= 1)")
    chi = chi_square_independence([[x, n - x] for _, x, n in groups])
    pairs: list[tuple[str, str, float, float, float, float]] = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            (la, xa, na), (lb, xb, nb) = groups[i], groups[j]
            r = two_proportion_z_test(xa, na, xb, nb, confidence)
            pairs.append((la, lb, r.diff, r.ci_low, r.ci_high, r.p_value))
    adjusted = holm([p[5] for p in pairs])
    warnings = [
        w
        for w in chi.interpretation_warnings
        if "association, not its direction" not in w and "2x2" not in w
    ]
    warnings.append(
        f"{len(pairs)} pairwise tests: p_adjusted is Holm-adjusted; the confidence intervals "
        "are not adjusted"
    )
    warnings.append("a significant omnibus test does not say which groups differ; see pairwise")
    return ProportionHomogeneityResult(
        groups=[
            ProportionGroup(label=lab, successes=x, n=n, proportion=x / n) for lab, x, n in groups
        ],
        chi2=chi.chi2,
        df=chi.df,
        p_value=chi.p_value,
        n=int(chi.n),
        cramers_v=chi.cramers_v,
        min_expected=chi.min_expected,
        pairwise=[
            ProportionPair(
                group_a=la, group_b=lb, diff=d, ci_low=lo, ci_high=hi, p_value=p, p_adjusted=q
            )
            for (la, lb, d, lo, hi, p), q in zip(pairs, adjusted, strict=True)
        ],
        interpretation_warnings=warnings,
    )
