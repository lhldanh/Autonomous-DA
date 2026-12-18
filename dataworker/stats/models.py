"""Logistic regression (Newton-Raphson/IRLS) and the two-sample test for proportions.

Pure Python, no numpy/scipy. Logistic regression fits on standardized predictors (numerically
stable), then reports either that scale or the original one. Verified in ``tests/stats`` against
closed-form cases (a single binary predictor has ``b1 = ln(ad/bc)`` and
``SE = sqrt(1/a+1/b+1/c+1/d)``) and the Newcombe (1998) worked example.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Sequence

from dataworker.stats.association import average_ranks
from dataworker.stats.distributions import normal_ppf, normal_two_sided_p
from dataworker.stats.results import (
    LogisticResult,
    LogisticTerm,
    ProportionTestResult,
    StandardizedEffect,
    StatsError,
)

MAX_PREDICTORS = 12
MIN_EVENTS_PER_PREDICTOR = 10
_MAX_ITER = 50
MAX_FIT_SECONDS = 8.0  # pure Python: a slow or diverging fit on many rows stops here
_HALVINGS = 12
_SEPARATION_COEF = 15.0  # |standardized coefficient| beyond this means the likelihood is flat
_CORR_WARN = 0.8


def _exp(x: float) -> float:
    """exp clamped to a finite value so a diverged (separated) fit still serializes."""
    return math.exp(max(-700.0, min(700.0, x)))


def _softplus(eta: float) -> float:
    return max(eta, 0.0) + math.log1p(math.exp(-abs(eta)))


def _sigmoid(eta: float) -> float:
    if eta >= 0:
        return 1.0 / (1.0 + math.exp(-eta))
    e = math.exp(eta)
    return e / (1.0 + e)


def _invert(a: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse with partial pivoting; raises StatsError if (near) singular."""
    n = len(a)
    scale = max(abs(v) for row in a for v in row) or 1.0
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-11 * scale:
            raise StatsError(
                "the predictors are perfectly collinear (or a predictor is constant within the "
                "outcome classes); drop or combine one of them"
            )
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        m[col] = [v / d for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]


def _matvec(m: list[list[float]], v: Sequence[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, v, strict=True)) for row in m]


def logistic_regression(
    y: Sequence[int],
    x: Sequence[Sequence[float]],
    names: Sequence[str],
    *,
    standardize: bool = False,
    confidence: float = 0.95,
) -> LogisticResult:
    """Binary logistic regression by Newton-Raphson (step halving). ``y`` is 0/1, ``x`` one row
    per observation with finite values (callers drop missing rows). Returns Wald statistics,
    odds ratios, rank-based AUC, McFadden R^2 and the predictors ranked by standardized effect."""
    n, k = len(y), len(names)
    if k < 1:
        raise StatsError("at least one predictor is required")
    if k > MAX_PREDICTORS:
        raise StatsError(f"at most {MAX_PREDICTORS} predictors are supported")
    if len(x) != n or any(len(r) != k for r in x):
        raise StatsError("x must have one row per observation and one column per predictor")
    if len(set(names)) != k:
        raise StatsError("predictor names must be distinct")
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    if not all(math.isfinite(v) for r in x for v in r):
        raise StatsError("predictors must be finite (drop missing rows first)")
    events = sum(1 for v in y if v == 1)
    non_events = n - events
    if any(v not in (0, 1) for v in y):
        raise StatsError("the outcome must be binary (0/1)")
    if events == 0 or non_events == 0:
        raise StatsError("the outcome has only one class; a model needs both events and non-events")
    if n <= k + 1:
        raise StatsError("too few rows for this many predictors")

    means = [statistics.fmean(r[j] for r in x) for j in range(k)]
    sds: list[float] = []
    for j in range(k):
        sd = statistics.pstdev([r[j] for r in x])
        if sd == 0.0:
            raise StatsError(f"predictor '{names[j]}' is constant; remove it")
        sds.append(sd)
    design = [[1.0] + [(r[j] - means[j]) / sds[j] for j in range(k)] for r in x]
    p1 = k + 1

    beta = [0.0] * p1
    eta = [0.0] * n
    ll = -n * math.log(2.0)
    converged = False
    iterations = 0
    deadline = time.monotonic() + MAX_FIT_SECONDS
    timed_out = False
    for iterations in range(1, _MAX_ITER + 1):  # noqa: B007
        prob = [_sigmoid(e) for e in eta]
        grad = [0.0] * p1
        hess = [[0.0] * p1 for _ in range(p1)]
        for row, yi, pi in zip(design, y, prob, strict=True):
            w = pi * (1.0 - pi)
            r = yi - pi
            for a in range(p1):
                ra = row[a]
                grad[a] += ra * r
                wra = w * ra
                ha = hess[a]
                for b in range(a, p1):
                    ha[b] += wra * row[b]
        for a in range(p1):
            for b in range(a):
                hess[a][b] = hess[b][a]
        step = _matvec(_invert(hess), grad)
        scale = 1.0
        new_beta, new_eta, new_ll = beta, eta, ll
        for _ in range(_HALVINGS):
            new_beta = [b + scale * s for b, s in zip(beta, step, strict=True)]
            new_eta = [sum(a * b for a, b in zip(row, new_beta, strict=True)) for row in design]
            new_ll = sum(yi * e - _softplus(e) for yi, e in zip(y, new_eta, strict=True))
            if new_ll >= ll - 1e-12:
                break
            scale /= 2.0
        gain = new_ll - ll
        beta, eta, ll = new_beta, new_eta, new_ll
        if abs(gain) < 1e-10:
            converged = True
            break
        if time.monotonic() > deadline:
            timed_out = True
            break

    prob = [_sigmoid(e) for e in eta]
    hess = [[0.0] * p1 for _ in range(p1)]
    for row, pi in zip(design, prob, strict=True):
        w = max(pi * (1.0 - pi), 1e-300)
        for a in range(p1):
            for b in range(a, p1):
                hess[a][b] += w * row[a] * row[b]
    for a in range(p1):
        for b in range(a):
            hess[a][b] = hess[b][a]
    cov = _invert(hess)

    # AUC: rank of the linear predictor (monotone in the fitted probability), Mann-Whitney form.
    ranks = average_ranks(eta)
    r_events = sum(r for r, yi in zip(ranks, y, strict=True) if yi == 1)
    auc = (r_events - events * (events + 1) / 2.0) / (events * non_events)
    ll0 = events * math.log(events / n) + non_events * math.log(non_events / n)
    zc = normal_ppf(0.5 + confidence / 2.0)

    def term(name: str, b: float, se: float, std_coef: float | None) -> LogisticTerm:
        z = b / se if se > 0 else 0.0
        return LogisticTerm(
            name=name,
            coefficient=b,
            std_error=se,
            z=z,
            p_value=normal_two_sided_p(z),
            odds_ratio=_exp(b),
            or_ci_low=_exp(b - zc * se),
            or_ci_high=_exp(b + zc * se),
            standardized_coefficient=std_coef,
        )

    se_z = [math.sqrt(max(cov[j][j], 0.0)) for j in range(p1)]
    if standardize:
        intercept = term("(intercept)", beta[0], se_z[0], None)
        terms = [term(names[j], beta[j + 1], se_z[j + 1], beta[j + 1]) for j in range(k)]
    else:
        a0 = [1.0] + [-means[j] / sds[j] for j in range(k)]
        b0 = sum(a * b for a, b in zip(a0, beta, strict=True))
        var0 = sum(a0[i] * cov[i][j] * a0[j] for i in range(p1) for j in range(p1))
        intercept = term("(intercept)", b0, math.sqrt(max(var0, 0.0)), None)
        terms = [
            term(names[j], beta[j + 1] / sds[j], se_z[j + 1] / sds[j], beta[j + 1])
            for j in range(k)
        ]

    order = sorted(range(k), key=lambda j: -abs(beta[j + 1]))
    ranking = [
        StandardizedEffect(
            rank=i + 1,
            name=names[j],
            standardized_coefficient=beta[j + 1],
            odds_ratio_per_sd=_exp(beta[j + 1]),
            or_per_sd_ci_low=_exp(beta[j + 1] - zc * se_z[j + 1]),
            or_per_sd_ci_high=_exp(beta[j + 1] + zc * se_z[j + 1]),
            p_value=terms[j].p_value,
        )
        for i, j in enumerate(order)
    ]

    epp = min(events, non_events) / k
    warnings: list[str] = []
    separation = (
        max(abs(b) for b in beta) > _SEPARATION_COEF
        or max(se_z) > 1e3
        or min(e for e, yi in zip(eta, y, strict=True) if yi == 1)
        > max(e for e, yi in zip(eta, y, strict=True) if yi == 0)
    )
    if separation:
        warnings.append(
            "perfect or quasi-perfect separation: some predictor combination predicts the "
            "outcome exactly, so coefficients, standard errors and p-values are not finite "
            "or not meaningful; drop that predictor or use fewer of them"
        )
    if timed_out:
        warnings.append(
            f"the fit was stopped after {iterations} iterations ({MAX_FIT_SECONDS:g} s limit) "
            "without converging; do not trust it, use fewer rows or predictors"
        )
    elif not converged:
        warnings.append(f"the fit did not converge in {_MAX_ITER} iterations; do not trust it")
    if epp < MIN_EVENTS_PER_PREDICTOR:
        warnings.append(
            f"only {epp:.1f} events per predictor (the rarer class has "
            f"{min(events, non_events)} rows for {k} predictors); below {MIN_EVENTS_PER_PREDICTOR} "
            "the estimates are unstable and optimistic"
        )
    max_corr: float | None = None
    if k > 1:
        corrs: list[float] = [
            abs(sum(row[a] * row[b] for row in design) / n)
            for a in range(1, p1)
            for b in range(a + 1, p1)
        ]
        max_corr = max(corrs)
        if max_corr > _CORR_WARN:
            warnings.append(
                f"predictors are strongly correlated (max |r| = {max_corr:.2f}); individual "
                "coefficients and their ranking are unstable"
            )
    if k > 1:
        warnings.append(
            "the ranking compares effects per 1 SD of each predictor, holding the others fixed; "
            "it is an association, not a causal importance"
        )
    return LogisticResult(
        n=n,
        events=events,
        non_events=non_events,
        n_predictors=k,
        standardized=standardize,
        confidence=confidence,
        intercept=intercept,
        terms=terms,
        standardized_effect=ranking,
        converged=converged,
        iterations=iterations,
        log_likelihood=ll,
        null_log_likelihood=ll0,
        mcfadden_r2=1.0 - ll / ll0,
        auc=auc,
        separation=separation,
        events_per_predictor=epp,
        max_abs_predictor_correlation=max_corr,
        interpretation_warnings=warnings,
    )


def _wilson(x: int, n: int, zc: float) -> tuple[float, float]:
    p = x / n
    den = 1.0 + zc * zc / n
    centre = (p + zc * zc / (2 * n)) / den
    half = zc * math.sqrt(p * (1 - p) / n + zc * zc / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def two_proportion_z_test(
    x_a: int, n_a: int, x_b: int, n_b: int, confidence: float = 0.95
) -> ProportionTestResult:
    """Two-sided pooled z-test of ``p_a == p_b`` with a Newcombe hybrid-score CI for the
    difference (Newcombe 1998, method 10; well behaved near 0 and 1, unlike the Wald interval)."""
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    if n_a < 1 or n_b < 1:
        raise StatsError("each group needs at least 1 observation")
    if not (0 <= x_a <= n_a and 0 <= x_b <= n_b):
        raise StatsError("successes must be between 0 and the group size")
    p_a, p_b = x_a / n_a, x_b / n_b
    pooled = (x_a + x_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    warnings: list[str] = []
    if se == 0:
        z, p = 0.0, 1.0
        warnings.append("both groups have 0% (or 100%) successes; the test is uninformative")
    else:
        z = (p_a - p_b) / se
        p = normal_two_sided_p(z)
    zc = normal_ppf(0.5 + confidence / 2.0)
    l1, u1 = _wilson(x_a, n_a, zc)
    l2, u2 = _wilson(x_b, n_b, zc)
    d = p_a - p_b
    low = d - math.sqrt((p_a - l1) ** 2 + (u2 - p_b) ** 2)
    high = d + math.sqrt((u1 - p_a) ** 2 + (p_b - l2) ** 2)
    if min(n_a * pooled, n_a * (1 - pooled), n_b * pooled, n_b * (1 - pooled)) < 5:
        warnings.append(
            "an expected count is below 5; the normal approximation is poor, use an exact test"
        )
    if min(n_a, n_b) < 30:
        warnings.append(f"small group (n = {min(n_a, n_b)}); treat the p-value as approximate")
    warnings.append("two independent groups assumed; paired or clustered data need another test")
    return ProportionTestResult(
        x_a=x_a,
        n_a=n_a,
        x_b=x_b,
        n_b=n_b,
        p_a=p_a,
        p_b=p_b,
        diff=d,
        ci_low=max(-1.0, low),
        ci_high=min(1.0, high),
        confidence=confidence,
        z=z,
        p_value=min(1.0, p),
        risk_ratio=(p_a / p_b) if p_b > 0 else None,
        interpretation_warnings=warnings,
    )
