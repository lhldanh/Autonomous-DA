"""Correlation, simple linear regression and the chi-square test of independence."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Literal

from dataworker.stats.descriptive import (
    clean_values,
    normality_warnings,
    size_warnings,
    tie_share,
)
from dataworker.stats.distributions import chi2_sf, normal_ppf, t_ppf, t_two_sided_p
from dataworker.stats.results import (
    ChiSquareResult,
    CorrelationResult,
    RegressionResult,
    StatsError,
)


def average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks; tied values share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pairs(
    x: Sequence[float | int | None], y: Sequence[float | int | None]
) -> tuple[list[float], list[float], int]:
    if len(x) != len(y):
        raise StatsError("x and y must have the same length")
    xs: list[float] = []
    ys: list[float] = []
    for a, b in zip(x, y, strict=True):
        ca, da = clean_values([a])
        cb, db = clean_values([b])
        if da or db:
            continue
        xs.append(ca[0])
        ys.append(cb[0])
    return xs, ys, len(x) - len(xs)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    if sxx == 0 or syy == 0:
        raise StatsError("a variable is constant; correlation is undefined")
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def correlation(
    x: Sequence[float | int | None],
    y: Sequence[float | int | None],
    method: Literal["pearson", "spearman"] = "pearson",
    confidence: float = 0.95,
) -> CorrelationResult:
    """Pearson or Spearman correlation with a Fisher-z confidence interval and a two-sided
    p-value from ``t = r*sqrt((n-2)/(1-r^2))`` on ``n-2`` df.

    Pairs with a missing value are dropped. Spearman is Pearson on average ranks; its CI uses
    the Bonett-Wright standard error ``sqrt((1 + r^2/2)/(n-3))`` and its p-value is the usual
    t approximation (reasonable for n >= 10, see warnings).
    """
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    xs, ys, dropped = _pairs(x, y)
    n = len(xs)
    if n < 3:
        raise StatsError("need at least 3 complete pairs")
    warnings = size_warnings(n, "number of pairs")
    if dropped:
        warnings.append(f"{dropped} pair(s) with a missing value were dropped")
    if method == "spearman":
        r = _pearson_r(average_ranks(xs), average_ranks(ys))
        if max(tie_share(xs), tie_share(ys)) > 0.25:
            warnings.append("many tied values; Spearman uses average ranks and is approximate")
        se_factor = 1.0 + r * r / 2.0
    else:
        r = _pearson_r(xs, ys)
        se_factor = 1.0
        for label, v in (("x", xs), ("y", ys)):
            warnings.extend(normality_warnings(v, label))
        warnings.append("Pearson r measures linear association only; check a scatter plot")
    p = 0.0 if abs(r) >= 1.0 else t_two_sided_p(r * math.sqrt((n - 2) / (1.0 - r * r)), n - 2)
    lo = hi = None
    if n > 3:
        z = math.atanh(r) if abs(r) < 1.0 else math.copysign(math.inf, r)
        if math.isfinite(z):
            half = normal_ppf(0.5 + confidence / 2.0) * math.sqrt(se_factor / (n - 3))
            lo, hi = math.tanh(z - half), math.tanh(z + half)
        else:
            lo = hi = r
    else:
        warnings.append("n=3: no confidence interval is available")
    warnings.append("correlation does not establish causation")
    return CorrelationResult(
        method=method,
        n=n,
        r=r,
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        p_value=p,
        interpretation_warnings=warnings,
    )


def linear_regression(
    x: Sequence[float | int | None],
    y: Sequence[float | int | None],
    confidence: float = 0.95,
) -> RegressionResult:
    """Ordinary least squares ``y = intercept + slope*x`` with R^2, slope SE, CI and p-value."""
    xs, ys, dropped = _pairs(x, y)
    n = len(xs)
    if n < 3:
        raise StatsError("need at least 3 complete pairs")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((a - mx) ** 2 for a in xs)
    if sxx == 0:
        raise StatsError("x is constant; the slope is undefined")
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    syy = sum((b - my) ** 2 for b in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    sse = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(xs, ys, strict=True))
    r2 = 1.0 - sse / syy if syy > 0 else 1.0
    r2 = max(0.0, min(1.0, r2))
    resid_var = sse / (n - 2)
    se = math.sqrt(resid_var / sxx)
    warnings = size_warnings(n, "number of pairs")
    if dropped:
        warnings.append(f"{dropped} pair(s) with a missing value were dropped")
    if se == 0:
        p, lo, hi = 0.0, slope, slope
        warnings.append("perfect fit: standard error is zero")
    else:
        p = t_two_sided_p(slope / se, n - 2)
        half = t_ppf(0.5 + confidence / 2.0, n - 2) * se
        lo, hi = slope - half, slope + half
    warnings.append("fit assumes linearity and constant residual variance; inspect residuals")
    return RegressionResult(
        n=n,
        slope=slope,
        intercept=intercept,
        r_squared=r2,
        slope_se=se,
        slope_ci_low=lo,
        slope_ci_high=hi,
        p_value=p,
        residual_sd=math.sqrt(resid_var),
        confidence=confidence,
        interpretation_warnings=warnings,
    )


def chi_square_independence(table: Sequence[Sequence[float | int]]) -> ChiSquareResult:
    """Pearson chi-square test of independence for an r x c table of counts (no Yates
    correction). Rows/columns with a zero total are dropped. Effect size: Cramer's V."""
    if not table or any(len(row) != len(table[0]) for row in table):
        raise StatsError("table must be a non-empty rectangle")
    if any(v < 0 or not math.isfinite(v) for row in table for v in row):
        raise StatsError("counts must be finite and non-negative")
    rows = [list(map(float, r)) for r in table if sum(r) > 0]
    if not rows:
        raise StatsError("table has no observations")
    keep = [j for j in range(len(rows[0])) if sum(r[j] for r in rows) > 0]
    rows = [[r[j] for j in keep] for r in rows]
    nr, nc = len(rows), len(rows[0])
    if nr < 2 or nc < 2:
        raise StatsError("need at least 2 non-empty rows and 2 non-empty columns")
    total = sum(sum(r) for r in rows)
    rt = [sum(r) for r in rows]
    ct = [sum(r[j] for r in rows) for j in range(nc)]
    expected = [[rt[i] * ct[j] / total for j in range(nc)] for i in range(nr)]
    chi2 = sum(
        (rows[i][j] - expected[i][j]) ** 2 / expected[i][j] for i in range(nr) for j in range(nc)
    )
    df = (nr - 1) * (nc - 1)
    cells = nr * nc
    min_e = min(min(r) for r in expected)
    low = sum(1 for r in expected for e in r if e < 5)
    warnings: list[str] = []
    if low / cells > 0.2 or min_e < 1:
        warnings.append(
            f"{low} of {cells} cells have expected count < 5 (min {min_e:.2f}); the chi-square "
            "approximation is unreliable, merge sparse categories or use an exact test"
        )
    warnings.extend(size_warnings(int(total), "number of observations"))
    if total != int(total):
        warnings.append("table has non-integer counts")
    if nr == 2 and nc == 2:
        warnings.append("2x2 table: no continuity correction applied (conservative variants exist)")
    warnings.append("a significant result shows association, not its direction or cause")
    v = math.sqrt(chi2 / (total * min(nr - 1, nc - 1)))
    return ChiSquareResult(
        chi2=chi2,
        df=df,
        p_value=chi2_sf(chi2, df),
        n=total,
        cramers_v=min(1.0, v),
        min_expected=min_e,
        expected=expected,
        interpretation_warnings=warnings,
    )
