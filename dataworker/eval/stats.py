"""Small-sample statistics for eval results (standard library only).

Everything here is a pure function over pass/fail outcomes. Runs of the same task are not
independent samples of "the population of questions", and N is small: see docs/eval.md
("Statistics caveats") before reading the intervals as more than a rough guide.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from dataworker.stats.distributions import normal_ppf

DEFAULT_SEED = 0
DEFAULT_BOOTSTRAP = 10_000


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def stdev(xs: Sequence[float]) -> float | None:
    """Sample standard deviation (n-1); None for fewer than two values."""
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; (0, 1) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = normal_ppf(1 - (1 - confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def majority_outcome(passes: int, runs: int) -> bool:
    """A task is passed when strictly more than half of its runs pass (ties count as failed)."""
    return runs > 0 and passes * 2 > runs


def is_flaky(passes: int, runs: int) -> bool:
    """Passed some runs but not all of them."""
    return runs > 1 and 0 < passes < runs


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts.

    ``only_a``: tasks A passed and B failed; ``only_b``: the reverse. Under the null each
    discordant task is equally likely to go either way (binomial, p = 0.5).
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True, slots=True)
class BootstrapDiff:
    diff: float  # mean(b) - mean(a)
    low: float
    high: float
    n_boot: int
    seed: int


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> BootstrapDiff:
    """Percentile CI of mean(b) - mean(a), resampling the paired tasks with replacement.

    Deterministic for a given seed. ``a[i]`` and ``b[i]`` belong to the same task (per-task
    pass rates, or 0/1 outcomes).
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    if not a:
        raise ValueError("need at least one paired task")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    alpha = (1 - confidence) / 2
    low = means[math.floor(alpha * (n_boot - 1))]
    high = means[math.ceil((1 - alpha) * (n_boot - 1))]
    return BootstrapDiff(sum(diffs) / n, low, high, n_boot, seed)


def cohens_kappa(tp: int, fp: int, fn: int, tn: int) -> float | None:
    """Cohen's kappa for two binary raters from a 2x2 table; None when undefined."""
    n = tp + fp + fn + tn
    if n == 0:
        return None
    observed = (tp + tn) / n
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)
