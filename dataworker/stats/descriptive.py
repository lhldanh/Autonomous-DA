"""Descriptive statistics, outlier flags, bootstrap CI and shared input helpers/warnings."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Literal

from dataworker.stats.results import (
    BootstrapResult,
    DescriptiveResult,
    OutlierResult,
    StatsError,
)

SMALL_N = 30
VERY_SMALL_N = 10
MAX_OUTLIER_LISTED = 50


def clean_values(values: Iterable[float | int | None]) -> tuple[list[float], int]:
    """Drop None/NaN/inf; returns (finite floats, number dropped). Booleans are rejected."""
    out: list[float] = []
    dropped = 0
    for v in values:
        if isinstance(v, bool):
            raise StatsError("boolean values are not numeric")
        if v is None:
            dropped += 1
            continue
        f = float(v)
        if math.isfinite(f):
            out.append(f)
        else:
            dropped += 1
    return out, dropped


def size_warnings(n: int, label: str = "sample") -> list[str]:
    if n < VERY_SMALL_N:
        return [f"very small {label} (n={n}); estimates are unstable and tests have little power"]
    if n < SMALL_N:
        return [f"small {label} (n={n}); asymptotic approximations may be inaccurate"]
    return []


def tie_share(values: Sequence[float]) -> float:
    """Fraction of observations that share their value with at least one other."""
    if not values:
        return 0.0
    counts = Counter(values)
    return sum(c for c in counts.values() if c > 1) / len(values)


def quantile(sorted_values: Sequence[float], p: float) -> float:
    """Linear-interpolation quantile (Hyndman & Fan type 7, the numpy/R default)."""
    if not sorted_values:
        raise StatsError("no values")
    h = (len(sorted_values) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


def _moments(xs: Sequence[float]) -> tuple[float | None, float | None]:
    n = len(xs)
    if n < 3:
        return None, None
    m = sum(xs) / n
    m2 = sum((x - m) ** 2 for x in xs) / n
    if m2 <= 0:
        return None, None
    m3 = sum((x - m) ** 3 for x in xs) / n
    m4 = sum((x - m) ** 4 for x in xs) / n
    return m3 / m2**1.5, m4 / m2**2 - 3.0


def normality_warnings(xs: Sequence[float], label: str = "data") -> list[str]:
    """Heuristic only (no formal test): flags strong skew or heavy tails."""
    if len(xs) < 8:
        return []
    skew, kurt = _moments(xs)
    out: list[str] = []
    if skew is not None and abs(skew) > 1.0:
        out.append(
            f"{label} look skewed (skewness={skew:.2f}); mean-based tests may mislead, "
            "prefer rank-based methods or a transformation"
        )
    if kurt is not None and abs(kurt) > 3.0:
        out.append(f"{label} are heavy-tailed (excess kurtosis={kurt:.2f}); beware outliers")
    return out


def describe(values: Iterable[float | int | None]) -> DescriptiveResult:
    xs, dropped = clean_values(values)
    if not xs:
        raise StatsError("no finite numeric values")
    s = sorted(xs)
    n = len(s)
    skew, kurt = _moments(xs)
    warnings = size_warnings(n)
    if dropped:
        warnings.append(f"{dropped} missing or non-finite value(s) were ignored")
    if n > 1 and s[0] == s[-1]:
        warnings.append("all values are identical (zero variance)")
    warnings.extend(normality_warnings(xs))
    return DescriptiveResult(
        n=n,
        n_dropped=dropped,
        mean=statistics.fmean(xs),
        sd=statistics.stdev(xs) if n > 1 else None,
        min=s[0],
        q1=quantile(s, 0.25),
        median=quantile(s, 0.5),
        q3=quantile(s, 0.75),
        max=s[-1],
        skewness=skew,
        excess_kurtosis=kurt,
        interpretation_warnings=warnings,
    )


def detect_outliers(
    values: Sequence[float | int | None],
    method: Literal["iqr", "zscore"] = "iqr",
    threshold: float | None = None,
) -> OutlierResult:
    """Flag outliers. IQR: outside ``[Q1 - k*IQR, Q3 + k*IQR]`` (Tukey, default k=1.5).
    Z-score: ``|x - mean| > z*sd`` (default z=3). Indices refer to positions in ``values``."""
    pos: list[int] = []
    xs: list[float] = []
    for i, v in enumerate(values):
        if v is None:
            continue
        f = float(v)
        if math.isfinite(f):
            pos.append(i)
            xs.append(f)
    if len(xs) < 3:
        raise StatsError("need at least 3 finite values")
    warnings = size_warnings(len(xs))
    if method == "iqr":
        k = 1.5 if threshold is None else threshold
        s = sorted(xs)
        q1, q3 = quantile(s, 0.25), quantile(s, 0.75)
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        thr = k
    else:
        z = 3.0 if threshold is None else threshold
        m, sd = statistics.fmean(xs), statistics.stdev(xs)
        if sd == 0:
            raise StatsError("all values are identical; z-scores are undefined")
        lo, hi = m - z * sd, m + z * sd
        thr = z
        # With n points the largest possible |z| is (n-1)/sqrt(n).
        if (len(xs) - 1) / math.sqrt(len(xs)) <= z:
            warnings.append(f"with n={len(xs)} no point can exceed |z|={z}; method cannot flag")
        warnings.append("z-scores are inflated-sd sensitive: outliers mask each other")
    flagged = [(p, x) for p, x in zip(pos, xs, strict=True) if x < lo or x > hi]
    if flagged and len(flagged) / len(xs) > 0.1:
        warnings.append(
            f"{len(flagged)} of {len(xs)} values flagged (>10%); the distribution may be "
            "heavy-tailed rather than contaminated"
        )
    return OutlierResult(
        method=method,
        n=len(xs),
        threshold=thr,
        lower_bound=lo,
        upper_bound=hi,
        n_outliers=len(flagged),
        outlier_indices=[p for p, _ in flagged[:MAX_OUTLIER_LISTED]],
        outlier_values=[x for _, x in flagged[:MAX_OUTLIER_LISTED]],
        indices_truncated=len(flagged) > MAX_OUTLIER_LISTED,
        interpretation_warnings=warnings,
    )


def bootstrap_ci(
    values: Iterable[float | int | None],
    statistic: Literal["mean", "median"] = "mean",
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 12345,
) -> BootstrapResult:
    """Percentile bootstrap CI with a fixed seed (``random.Random``), so results reproduce."""
    xs, dropped = clean_values(values)
    if len(xs) < 2:
        raise StatsError("need at least 2 finite values")
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    if not 100 <= n_boot <= 100_000:
        raise StatsError("n_boot must be between 100 and 100000")
    stat: Callable[[list[float]], float] = (
        statistics.fmean if statistic == "mean" else statistics.median
    )
    rng = random.Random(seed)
    n = len(xs)
    reps = sorted(stat(rng.choices(xs, k=n)) for _ in range(n_boot))
    alpha = 1.0 - confidence
    warnings = size_warnings(n)
    if dropped:
        warnings.append(f"{dropped} missing or non-finite value(s) were ignored")
    if n < 20:
        warnings.append("percentile bootstrap undercovers for very small samples")
    if statistic == "median" and tie_share(xs) > 0.5:
        warnings.append("many tied values; bootstrap distribution of the median is discrete")
    return BootstrapResult(
        statistic=statistic,
        n=n,
        estimate=stat(xs),
        ci_low=quantile(reps, alpha / 2),
        ci_high=quantile(reps, 1 - alpha / 2),
        confidence=confidence,
        n_boot=n_boot,
        seed=seed,
        interpretation_warnings=warnings,
    )
