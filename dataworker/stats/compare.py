"""Two-group comparison: Welch t-test, Mann-Whitney U and effect sizes."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable

from dataworker.stats.association import average_ranks
from dataworker.stats.descriptive import (
    clean_values,
    normality_warnings,
    size_warnings,
    tie_share,
)
from dataworker.stats.distributions import normal_two_sided_p, t_ppf, t_two_sided_p
from dataworker.stats.results import (
    GroupComparison,
    MannWhitneyResult,
    StatsError,
    WelchResult,
)


def _prep(a: Iterable[float | int | None], b: Iterable[float | int | None]):
    xa, da = clean_values(a)
    xb, db = clean_values(b)
    return xa, xb, da + db


def cohens_d(a: Iterable[float | int | None], b: Iterable[float | int | None]) -> float:
    """Cohen's d with the pooled sample SD: ``(mean_a - mean_b) / s_p`` (Cohen, 1988).
    Rough labels: 0.2 small, 0.5 medium, 0.8 large."""
    xa, xb, _ = _prep(a, b)
    if len(xa) < 2 or len(xb) < 2:
        raise StatsError("each group needs at least 2 values")
    va, vb = statistics.variance(xa), statistics.variance(xb)
    sp2 = ((len(xa) - 1) * va + (len(xb) - 1) * vb) / (len(xa) + len(xb) - 2)
    if sp2 == 0:
        raise StatsError("both groups have zero variance; Cohen's d is undefined")
    return (statistics.fmean(xa) - statistics.fmean(xb)) / math.sqrt(sp2)


def welch_t_test(
    a: Iterable[float | int | None],
    b: Iterable[float | int | None],
    confidence: float = 0.95,
) -> WelchResult:
    """Welch's unequal-variance t-test (two-sided). ``df`` by Welch-Satterthwaite; the p-value
    uses the Student t CDF from :mod:`dataworker.stats.distributions` (incomplete beta, continued
    fraction)."""
    xa, xb, dropped = _prep(a, b)
    na, nb = len(xa), len(xb)
    if na < 2 or nb < 2:
        raise StatsError("each group needs at least 2 values")
    ma, mb = statistics.fmean(xa), statistics.fmean(xb)
    sea, seb = statistics.variance(xa) / na, statistics.variance(xb) / nb
    se2 = sea + seb
    if se2 == 0:
        raise StatsError("both groups have zero variance; the t statistic is undefined")
    t = (ma - mb) / math.sqrt(se2)
    df = se2**2 / ((sea**2 / (na - 1)) + (seb**2 / (nb - 1)))
    half = t_ppf(0.5 + confidence / 2.0, df) * math.sqrt(se2)
    warnings = size_warnings(min(na, nb), "group")
    if dropped:
        warnings.append(f"{dropped} missing or non-finite value(s) were ignored")
    warnings.extend(normality_warnings(xa, "group A values"))
    warnings.extend(normality_warnings(xb, "group B values"))
    if max(na, nb) / min(na, nb) > 3:
        warnings.append(f"unbalanced groups ({na} vs {nb})")
    return WelchResult(
        n_a=na,
        n_b=nb,
        mean_a=ma,
        mean_b=mb,
        mean_diff=ma - mb,
        t=t,
        df=df,
        p_value=t_two_sided_p(t, df),
        ci_low=ma - mb - half,
        ci_high=ma - mb + half,
        confidence=confidence,
        interpretation_warnings=warnings,
    )


def mann_whitney_u(
    a: Iterable[float | int | None], b: Iterable[float | int | None]
) -> MannWhitneyResult:
    """Mann-Whitney U (two-sided) with the normal approximation, tie-corrected variance and a
    0.5 continuity correction (Mann & Whitney 1947; tie correction as in Siegel & Castellan).

    ``U = R_a - n_a(n_a+1)/2``; ``Var = n_a n_b/12 * [(N+1) - sum(t^3 - t)/(N(N-1))]``.
    Rank-biserial ``r = 2U/(n_a n_b) - 1`` (Wendt 1972): the probability a value of A beats one
    of B minus the opposite probability.
    """
    xa, xb, dropped = _prep(a, b)
    na, nb = len(xa), len(xb)
    if na < 1 or nb < 1:
        raise StatsError("each group needs at least 1 value")
    n = na + nb
    ranks = average_ranks(xa + xb)
    u = sum(ranks[:na]) - na * (na + 1) / 2.0
    ties = Counter(xa + xb)
    tie_term = sum(c**3 - c for c in ties.values() if c > 1)
    var = na * nb / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    mean = na * nb / 2.0
    warnings = size_warnings(min(na, nb), "group")
    if min(na, nb) < 8:
        warnings.append("normal approximation is poor for groups smaller than 8; use exact tables")
    if dropped:
        warnings.append(f"{dropped} missing or non-finite value(s) were ignored")
    tied_values = sum(c for c in ties.values() if c > 1)
    if tied_values / n > 0.2:
        warnings.append(f"{tied_values} of {n} values are tied; tie correction applied")
    if var <= 0:
        z, p = 0.0, 1.0
        warnings.append("all values are identical; no ordering information")
    else:
        diff = u - mean
        z = (abs(diff) - 0.5) / math.sqrt(var) if diff != 0 else 0.0
        z = max(z, 0.0) * (1 if diff >= 0 else -1)
        p = normal_two_sided_p(z)
    warnings.append(
        "tests whether values in one group tend to be larger, not a difference in means"
    )
    return MannWhitneyResult(
        n_a=na,
        n_b=nb,
        u=u,
        z=z,
        p_value=min(1.0, p),
        rank_biserial=2.0 * u / (na * nb) - 1.0,
        n_tied_values=tied_values,
        interpretation_warnings=warnings,
    )


def compare_groups(
    a: Iterable[float | int | None],
    b: Iterable[float | int | None],
    confidence: float = 0.95,
) -> GroupComparison:
    """Welch t + Mann-Whitney U + effect sizes for two independent groups."""
    la, lb = list(a), list(b)
    welch = welch_t_test(la, lb, confidence)
    mwu = mann_whitney_u(la, lb)
    try:
        d: float | None = cohens_d(la, lb)
    except StatsError:
        d = None
    warnings = [
        *dict.fromkeys(welch.interpretation_warnings + mwu.interpretation_warnings),
    ]
    xa, _ = clean_values(la)
    xb, _ = clean_values(lb)
    if (welch.p_value < 0.05) != (mwu.p_value < 0.05):
        warnings.append("Welch and Mann-Whitney disagree at 0.05; the result is not robust")
    if max(tie_share(xa), tie_share(xb)) > 0.5:
        warnings.append("values are mostly ties (discrete data); treat p-values as approximate")
    warnings.append("two independent groups assumed; paired or clustered data need another test")
    return GroupComparison(
        welch=welch,
        mann_whitney=mwu,
        cohens_d=d,
        rank_biserial=mwu.rank_biserial,
        interpretation_warnings=warnings,
    )
