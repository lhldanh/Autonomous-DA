"""Multiple-comparison helpers: Bonferroni and Benjamini-Hochberg adjusted p-values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from dataworker.stats.results import PAdjustResult, StatsError


def bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """BH step-up adjusted p-values (q-values), Benjamini & Hochberg (1995)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    adjusted = [0.0] * m
    running = 1.0
    for rank_from_top, i in enumerate(order):
        rank = m - rank_from_top
        running = min(running, p_values[i] * m / rank)
        adjusted[i] = running
    return adjusted


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (Holm 1979): controls the familywise error rate and is
    never less powerful than Bonferroni."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def multiple_comparison_warning(m: int, alpha: float = 0.05) -> str | None:
    """Warning if ``m`` > 1 tests are read at level ``alpha`` without correction."""
    if m <= 1:
        return None
    fwer = 1.0 - (1.0 - alpha) ** m
    return (
        f"{m} comparisons: the chance of at least one false positive at alpha={alpha} is "
        f"about {fwer:.0%}; adjust p-values (Bonferroni / Benjamini-Hochberg)"
    )


def adjust_p_values(
    p_values: Sequence[float],
    method: Literal["bonferroni", "holm", "benjamini_hochberg"] = "benjamini_hochberg",
    alpha: float = 0.05,
) -> PAdjustResult:
    if not p_values:
        raise StatsError("no p-values")
    if any(not 0.0 <= p <= 1.0 for p in p_values):
        raise StatsError("p-values must be in [0, 1]")
    if method == "bonferroni":
        adj = bonferroni(p_values)
    elif method == "holm":
        adj = holm(p_values)
    else:
        adj = benjamini_hochberg(p_values)
    warnings = []
    if len(p_values) == 1:
        warnings.append("a single p-value needs no adjustment")
    if method == "benjamini_hochberg":
        warnings.append(
            "BH controls the false discovery rate and assumes independent or PRDS tests"
        )
    return PAdjustResult(
        method=method,
        m=len(p_values),
        alpha=alpha,
        adjusted=adj,
        rejected=[a <= alpha for a in adj],
        interpretation_warnings=warnings,
    )
