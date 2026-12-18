"""Model-facing shaping of stats results: summary first, long tables capped, 4 significant digits.

The gateway cuts a tool result at 8 KB, and a cut keeps the *start* of the JSON. A per-group
table placed before the pooled statistics therefore hides exactly the numbers the agent needs.
These helpers keep the statistics model unchanged and only decide what is serialized and in what
order.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel

from dataworker.stats.results import (
    ExcludedGroup,
    HeterogeneityGroup,
    HeterogeneityResult,
    PooledEffect,
)

SIG_DIGITS = 4
DEFAULT_MAX_GROUPS = 15
MAX_GROUPS_LIMIT = 30  # keeps the largest view comfortably inside the 8 KB gateway cap
FLAGGED_CAP = 25  # flagged groups are shown beyond the top-N, up to this many rows in all
MAX_EXCLUDED_IDS = 20
MAX_LABEL_CHARS = 40
LONG_LIST = 3  # lists longer than this are serialized after the scalar fields


def sig(x: float, digits: int = SIG_DIGITS) -> float:
    """Round to ``digits`` significant digits; non-finite values pass through."""
    if not math.isfinite(x) or x == 0:
        return x
    return round(x, digits - 1 - math.floor(math.log10(abs(x))))


def compact_json(value: Any) -> Any:
    """Floats to 4 significant digits, nested empty warnings dropped, long lists serialized last."""
    if isinstance(value, float):
        return sig(value)
    if isinstance(value, list):
        return [compact_json(v) for v in value]
    if isinstance(value, dict):
        items = [
            (k, compact_json(v))
            for k, v in value.items()
            if not (k == "interpretation_warnings" and v == [])
        ]
        items.sort(key=lambda kv: isinstance(kv[1], list) and len(kv[1]) > LONG_LIST)
        return dict(items)
    return value


def _short(label: str) -> str:
    return label if len(label) <= MAX_LABEL_CHARS else label[: MAX_LABEL_CHARS - 1] + "~"


def clamp_max_groups(n: int | None) -> int:
    return DEFAULT_MAX_GROUPS if n is None else max(1, min(n, MAX_GROUPS_LIMIT))


class HeterogeneityRow(BaseModel):
    label: str
    n_a: int
    n_b: int
    effect: float
    ci_low: float
    ci_high: float
    z_vs_pooled: float
    p_adjusted: float
    differs_from_pooled: bool


class ExcludedSummary(BaseModel):
    count: int = 0
    reasons: dict[str, int] = {}
    ids: list[str] = []
    ids_truncated: bool = False


class HeterogeneityView(BaseModel):
    """Pooled and heterogeneity statistics first, then a capped per-group table."""

    kind: str
    effect_measure: str
    q: float
    df: int
    p_heterogeneity: float
    i_squared: float
    tau_squared: float
    fixed: PooledEffect
    random: PooledEffect
    confidence: float
    alpha: float
    groups_total: int  # groups in the input
    groups_included: int  # usable groups (k)
    groups_excluded: int
    groups_flagged: int  # Holm-significant vs the fixed pooled effect
    groups_shown: int
    groups_note: str
    excluded: ExcludedSummary
    groups: list[HeterogeneityRow]


def _reason_key(reason: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", reason).strip()


def summarize_excluded(excluded: list[ExcludedGroup]) -> ExcludedSummary:
    counts = Counter(_reason_key(x.reason) for x in excluded)
    return ExcludedSummary(
        count=len(excluded),
        reasons=dict(counts.most_common()),
        ids=[_short(x.label) for x in excluded[:MAX_EXCLUDED_IDS]],
        ids_truncated=len(excluded) > MAX_EXCLUDED_IDS,
    )


def _score(g: HeterogeneityGroup, pooled: float) -> float:
    return abs(g.effect - pooled) / g.se if g.se > 0 else 0.0


def heterogeneity_view(
    res: HeterogeneityResult, max_groups: int | None = None
) -> HeterogeneityView:
    n_top = clamp_max_groups(max_groups)
    pooled = res.fixed.effect
    ranked = sorted(res.groups, key=lambda g: _score(g, pooled), reverse=True)
    chosen = ranked[:n_top]
    seen = {g.label for g in chosen}
    limit = max(n_top, FLAGGED_CAP)
    for g in ranked:
        if len(chosen) >= limit:
            break
        if g.differs_from_pooled and g.label not in seen:
            chosen.append(g)
            seen.add(g.label)
    chosen.sort(key=lambda g: _score(g, pooled), reverse=True)
    flagged = sum(1 for g in res.groups if g.differs_from_pooled)
    rows = [
        HeterogeneityRow(
            label=_short(g.label),
            n_a=g.n_a,
            n_b=g.n_b,
            effect=g.effect,
            ci_low=g.ci_low,
            ci_high=g.ci_high,
            z_vs_pooled=g.z_vs_pooled,
            p_adjusted=g.p_adjusted,
            differs_from_pooled=g.differs_from_pooled,
        )
        for g in chosen
    ]
    note = (
        f"top {len(rows)} of {len(res.groups)} groups by |effect - pooled|/se (plus Holm-flagged); "
        f"raise max_groups (max {MAX_GROUPS_LIMIT}) for more. Q, I2, tau2, p and pooled cover all."
    )
    return HeterogeneityView(
        kind=res.kind,
        effect_measure=res.effect_measure,
        q=res.q,
        df=res.df,
        p_heterogeneity=res.p_heterogeneity,
        i_squared=res.i_squared,
        tau_squared=res.tau_squared,
        fixed=res.fixed,
        random=res.random,
        confidence=res.confidence,
        alpha=res.alpha,
        groups_total=len(res.groups) + len(res.excluded),
        groups_included=res.k,
        groups_excluded=len(res.excluded),
        groups_flagged=flagged,
        groups_shown=len(rows),
        groups_note=note,
        excluded=summarize_excluded(res.excluded),
        groups=rows,
    )
