"""Heterogeneity of an A-versus-B effect across groups, from per-group x arm summaries.

Per group the effect is the difference of means (``n, mean, sd`` per arm) or the risk
difference (``n, successes`` per arm), with its large-sample variance. The groups are then
pooled as in a meta-analysis: inverse-variance fixed effect, Cochran's Q (chi-square, k-1 df),
I^2 = max(0, (Q - df) / Q), DerSimonian-Laird tau^2 = max(0, (Q - df) / C) with
C = W - sum(w^2) / W, and the random-effects pooled effect with weights 1 / (v + tau^2).
Each group is also tested against the fixed pooled effect (Holm-adjusted across groups):
Var(d_i - pooled) = v_i - 1 / W because the pooled value contains group i.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dataworker.stats.distributions import chi2_sf, normal_ppf, normal_two_sided_p
from dataworker.stats.multiple import holm
from dataworker.stats.results import (
    ExcludedGroup,
    HeterogeneityGroup,
    HeterogeneityResult,
    PooledEffect,
    StatsError,
)

MAX_GROUPS = 500
MAX_N = 10**12  # larger counts are not row counts; reject rather than overflow variances
SMALL_N = 30
ALPHA = 0.05


@dataclass(frozen=True)
class MeanArms:
    """One group: ``n``, ``mean`` and sample ``sd`` of arm A and arm B."""

    label: str
    n_a: int
    mean_a: float
    sd_a: float
    n_b: int
    mean_b: float
    sd_b: float


@dataclass(frozen=True)
class ProportionArms:
    """One group: ``n`` and ``successes`` of arm A and arm B."""

    label: str
    n_a: int
    x_a: int
    n_b: int
    x_b: int


@dataclass(frozen=True)
class PooledCore:
    q: float
    df: int
    p_heterogeneity: float
    i_squared: float
    tau_squared: float
    fixed: PooledEffect
    random: PooledEffect
    weight_fixed: list[float]
    weight_random: list[float]
    z_vs_pooled: list[float]
    p_vs_pooled: list[float]


def _pooled(effect: float, se: float, z_crit: float) -> PooledEffect:
    z = effect / se
    return PooledEffect(
        effect=effect,
        se=se,
        ci_low=effect - z_crit * se,
        ci_high=effect + z_crit * se,
        z=z,
        p_value=min(1.0, normal_two_sided_p(z)),
    )


def pool_effects(
    effects: Sequence[float], variances: Sequence[float], confidence: float = 0.95
) -> PooledCore:
    try:
        return _pool_effects(effects, variances, confidence)
    except (OverflowError, ZeroDivisionError) as exc:
        raise StatsError("the heterogeneity statistics overflow; check the input scale") from exc


def _pool_effects(
    effects: Sequence[float], variances: Sequence[float], confidence: float
) -> PooledCore:
    """Inverse-variance pooling, Cochran's Q, I^2 and DerSimonian-Laird tau^2 of k >= 2 effects."""
    k = len(effects)
    if k < 2 or len(variances) != k:
        raise StatsError("need at least 2 groups with one variance each")
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    if not all(math.isfinite(e) for e in effects) or not all(
        math.isfinite(v) and v > 0 for v in variances
    ):
        raise StatsError("effects must be finite and variances finite and positive")
    z_crit = normal_ppf(0.5 + confidence / 2.0)
    w = [1.0 / v for v in variances]
    total = sum(w)
    if not all(math.isfinite(x) and x > 0 for x in w) or not math.isfinite(total):
        raise StatsError("a variance is so small that the weights overflow")
    fixed_effect = sum(wi * e for wi, e in zip(w, effects, strict=True)) / total
    q = sum(wi * (e - fixed_effect) ** 2 for wi, e in zip(w, effects, strict=True))
    df = k - 1
    c = total - sum(wi * wi for wi in w) / total
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0
    ws = [1.0 / (v + tau2) for v in variances]
    total_s = sum(ws)
    random_effect = sum(wi * e for wi, e in zip(ws, effects, strict=True)) / total_s
    z_vs, p_vs = [], []
    for wi, e in zip(w, effects, strict=True):
        var_diff = (total - wi) / (wi * total)  # v_i - 1/W without cancellation
        z = (e - fixed_effect) / math.sqrt(var_diff)
        z_vs.append(z)
        p_vs.append(min(1.0, normal_two_sided_p(z)))
    return PooledCore(
        q=q,
        df=df,
        p_heterogeneity=min(1.0, chi2_sf(q, df)),
        i_squared=i2,
        tau_squared=tau2,
        fixed=_pooled(fixed_effect, math.sqrt(1.0 / total), z_crit),
        random=_pooled(random_effect, math.sqrt(1.0 / total_s), z_crit),
        weight_fixed=[wi / total for wi in w],
        weight_random=[wi / total_s for wi in ws],
        z_vs_pooled=z_vs,
        p_vs_pooled=p_vs,
    )


def _check_n(label: str, n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > MAX_N:
        raise StatsError(f"group '{label}': n must be a whole number between 0 and {MAX_N}")


def _effect_and_variance(g: MeanArms | ProportionArms) -> tuple[float, float] | str:
    try:
        return _effect_and_variance_raw(g)
    except (OverflowError, ZeroDivisionError) as exc:
        raise StatsError(f"group '{g.label}': the effect or its variance overflows") from exc


def _effect_and_variance_raw(g: MeanArms | ProportionArms) -> tuple[float, float] | str:
    """(effect, variance), or the reason the group cannot be used. Raises on invalid input."""
    for n in (g.n_a, g.n_b):
        _check_n(g.label, n)
    if isinstance(g, MeanArms):
        for v in (g.mean_a, g.sd_a, g.mean_b, g.sd_b):
            if not math.isfinite(v):
                raise StatsError(f"group '{g.label}' has a non-finite mean or sd")
        if g.sd_a < 0 or g.sd_b < 0:
            raise StatsError(f"group '{g.label}' has a negative sd")
        if g.n_a < 2 or g.n_b < 2:
            return f"n < 2 in an arm (n_a={g.n_a}, n_b={g.n_b})"
        if g.sd_a == 0 or g.sd_b == 0:
            return "sd = 0 in an arm"
        var = g.sd_a**2 / g.n_a + g.sd_b**2 / g.n_b
        effect = g.mean_a - g.mean_b
    else:
        for n, x in ((g.n_a, g.x_a), (g.n_b, g.x_b)):
            if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= n:
                raise StatsError(f"group '{g.label}': successes must be between 0 and n")
        if g.n_a < 2 or g.n_b < 2:
            return f"n < 2 in an arm (n_a={g.n_a}, n_b={g.n_b})"
        pa, pb = g.x_a / g.n_a, g.x_b / g.n_b
        var = pa * (1 - pa) / g.n_a + pb * (1 - pb) / g.n_b
        effect = pa - pb
        if var == 0:
            return "both arms are all successes or all failures (zero variance)"
    if not (math.isfinite(var) and math.isfinite(effect)):
        raise StatsError(f"group '{g.label}': the effect or its variance overflows")
    if var <= 0:
        return "zero variance"
    return effect, var


def heterogeneity_test(
    groups: Sequence[MeanArms | ProportionArms], confidence: float = 0.95
) -> HeterogeneityResult:
    """Test whether the A-minus-B effect differs across groups (Q test, I^2, tau^2, pooled)."""
    if not 0.0 < confidence < 1.0:
        raise StatsError("confidence must be in (0, 1)")
    if len(groups) > MAX_GROUPS:
        raise StatsError(
            f"{len(groups)} groups exceed the limit of {MAX_GROUPS}; filter or merge in SQL"
        )
    labels = [g.label for g in groups]
    if len(set(labels)) != len(labels):
        raise StatsError("group labels must be unique (one row per group)")
    kind = "means" if groups and isinstance(groups[0], MeanArms) else "proportions"
    if any(isinstance(g, MeanArms) != (kind == "means") for g in groups):
        raise StatsError("groups must all be means or all be proportions")
    used: list[tuple[MeanArms | ProportionArms, float, float]] = []
    excluded: list[ExcludedGroup] = []
    for g in groups:
        got = _effect_and_variance(g)
        if isinstance(got, str):
            excluded.append(ExcludedGroup(label=g.label, reason=got))
        else:
            used.append((g, got[0], got[1]))
    if len(used) < 2:
        raise StatsError(
            f"only {len(used)} group(s) are usable ({len(excluded)} excluded for n < 2 or zero "
            "variance); need at least 2"
        )
    core = pool_effects([u[1] for u in used], [u[2] for u in used], confidence)
    z_crit = normal_ppf(0.5 + confidence / 2.0)
    adjusted = holm(core.p_vs_pooled)
    rows = []
    for i, (g, e, v) in enumerate(used):
        se = math.sqrt(v)
        rows.append(
            HeterogeneityGroup(
                label=g.label,
                n_a=g.n_a,
                n_b=g.n_b,
                effect=e,
                se=se,
                ci_low=e - z_crit * se,
                ci_high=e + z_crit * se,
                weight_fixed=core.weight_fixed[i],
                weight_random=core.weight_random[i],
                z_vs_pooled=core.z_vs_pooled[i],
                p_vs_pooled=core.p_vs_pooled[i],
                p_adjusted=adjusted[i],
                differs_from_pooled=adjusted[i] < ALPHA,
            )
        )
    numbers = [core.q, core.p_heterogeneity, core.tau_squared, core.i_squared]
    numbers += [core.fixed.effect, core.fixed.se, core.random.effect, core.random.se]
    if not all(math.isfinite(x) for x in numbers):
        raise StatsError("the heterogeneity statistics overflow; check the input scale")
    warnings: list[str] = []
    small = [r for r in rows if min(r.n_a, r.n_b) < SMALL_N]
    if small:
        shown = ", ".join(f"'{r.label}' (n={r.n_a}/{r.n_b})" for r in small[:5])
        warnings.append(
            f"{len(small)} group(s) have fewer than {SMALL_N} per arm: {shown}; their normal "
            "approximation and effect estimates are unstable"
        )
    if excluded:
        shown = ", ".join(f"'{x.label}' ({x.reason})" for x in excluded[:5])
        warnings.append(f"{len(excluded)} group(s) were excluded: {shown}")
    if len(rows) < 5:
        warnings.append(
            f"only {len(rows)} groups: Q and I^2 have low power, so a non-significant Q does "
            "not show the effect is the same everywhere"
        )
    warnings.append(
        "a significant Q says the effect differs somewhere, not which groups; the per-group "
        "p_adjusted compares each group with the fixed pooled effect (Holm, alpha 0.05). "
        "Differing effects across groups are an association, not a causal moderator"
    )
    return HeterogeneityResult(
        kind=kind,
        effect_measure="difference of means (A - B)"
        if kind == "means"
        else "risk difference (A - B)",
        k=len(rows),
        groups=rows,
        excluded=excluded,
        q=core.q,
        df=core.df,
        p_heterogeneity=core.p_heterogeneity,
        i_squared=core.i_squared,
        tau_squared=core.tau_squared,
        fixed=core.fixed,
        random=core.random,
        confidence=confidence,
        alpha=ALPHA,
        interpretation_warnings=warnings,
    )
