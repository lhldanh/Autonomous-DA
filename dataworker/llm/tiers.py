"""Model tiers: which OpenAI model each caller runs on, and what a run's calls cost.

``LLM_MODEL_<TIER>`` (orchestrator, verifier, investigator, planner) each fall back to
``LLM_MODEL``; ``LLM_MODEL_SYNTHESIZER`` (caller ``synthesizer``) falls back to the orchestrator
tier, then ``LLM_MODEL``. So with no tier variable set every caller gets the one default model.
Prices come from a small built-in table (USD per 1M tokens) that ``LLM_PRICES`` extends; a
model without a price has no cost (``None``), never a guess.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dataworker.config import Settings
from dataworker.llm.errors import LLMConfigError

DEFAULT_TIER = "default"
TIERS = ("orchestrator", "verifier", "investigator", "planner")

# caller label (or its first dotted segment / `-suffix`-less prefix) -> tier
_CALLER_TIER = {
    "plan": "planner",
    "planner": "planner",
    "plan_critic": "planner",
    "clarifier": "planner",
    "text2sql": "investigator",
    "investigator": "investigator",
    "reflect": "orchestrator",
    "reporter": "orchestrator",
    "synthesizer": "orchestrator",
    "orchestrator": "orchestrator",
    "verifier": "verifier",
    "critic": "verifier",
    "fault_critic": "verifier",
    "eval_judge": "verifier",
}


def tier_for_caller(caller: str) -> str:
    """Tier of a caller label such as ``plan``, ``investigator-3`` or ``verifier.model``.

    Unknown labels (``probe``, ``naive_text2sql``, ...) belong to no tier: ``default``.
    """
    label = caller.lower()
    head = label.split(".", 1)[0]
    if head in _CALLER_TIER:
        return _CALLER_TIER[head]
    for prefix, tier in _CALLER_TIER.items():
        if head.startswith(prefix + "-"):
            return tier
    return DEFAULT_TIER


@dataclass(frozen=True, slots=True)
class ModelTiers:
    default: str | None = None
    orchestrator: str | None = None
    verifier: str | None = None
    investigator: str | None = None
    planner: str | None = None
    synthesizer: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> ModelTiers:
        return cls(
            default=settings.llm_model or None,
            orchestrator=settings.llm_model_orchestrator or None,
            verifier=settings.llm_model_verifier or None,
            investigator=settings.llm_model_investigator or None,
            planner=settings.llm_model_planner or None,
            synthesizer=settings.llm_model_synthesizer or None,
        )

    def model_for_tier(self, tier: str) -> str | None:
        return (getattr(self, tier, None) if tier in TIERS else None) or self.default

    def model_for(self, caller: str) -> str | None:
        # Own model variable; still accounted (usage, cost) in the orchestrator tier.
        if caller.lower().split(".", 1)[0] == "synthesizer" and self.synthesizer:
            return self.synthesizer
        return self.model_for_tier(tier_for_caller(caller))


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_1m: float
    output_per_1m: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_1m + output_tokens * self.output_per_1m) / 1_000_000


# USD per 1M tokens (standard tier); check the provider's price page and override with LLM_PRICES.
BUILTIN_PRICES: dict[str, ModelPrice] = {
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "gpt-4.1": ModelPrice(2.00, 8.00),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40),
}


class PriceTable:
    def __init__(self, prices: Mapping[str, ModelPrice] | None = None) -> None:
        self._prices = dict(BUILTIN_PRICES if prices is None else prices)

    @classmethod
    def from_settings(cls, settings: Settings) -> PriceTable:
        table = dict(BUILTIN_PRICES)
        if settings.llm_prices:
            try:
                raw: Any = json.loads(settings.llm_prices)
                for name, pair in raw.items():
                    table[str(name)] = ModelPrice(float(pair[0]), float(pair[1]))
            except (ValueError, TypeError, IndexError, AttributeError) as err:
                raise LLMConfigError(
                    'LLM_PRICES must be JSON like {"model": [input_per_1m, output_per_1m]}'
                ) from err
        return cls(table)

    def price(self, model: str | None) -> ModelPrice | None:
        """Exact name, else the longest listed name that prefixes it (dated snapshots)."""
        if not model:
            return None
        if model in self._prices:
            return self._prices[model]
        best = max((n for n in self._prices if model.startswith(n + "-")), key=len, default=None)
        return self._prices[best] if best else None

    def cost(self, model: str | None, input_tokens: int, output_tokens: int) -> float | None:
        p = self.price(model)
        return None if p is None else p.cost(input_tokens, output_tokens)


@dataclass(frozen=True, slots=True)
class UsageRow:
    """One model call, from a ``UsageEvent`` or a persisted ``llm_call`` event."""

    caller: str
    model: str | None
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class TierUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0  # None once any call used a model with no price
    models: tuple[str, ...] = ()

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def summarize_by_tier(
    rows: Iterable[UsageRow], prices: PriceTable | None = None
) -> dict[str, TierUsage]:
    """Tokens and cost per tier, plus the models each tier actually used."""
    prices = prices or PriceTable()
    acc: dict[str, list[Any]] = {}
    for r in rows:
        tier = tier_for_caller(r.caller)
        a = acc.setdefault(tier, [0, 0, 0, 0.0, set()])
        a[0] += 1
        a[1] += r.input_tokens
        a[2] += r.output_tokens
        c = prices.cost(r.model, r.input_tokens, r.output_tokens)
        a[3] = None if a[3] is None or c is None else a[3] + c
        if r.model:
            a[4].add(r.model)
    return {t: TierUsage(a[0], a[1], a[2], a[3], tuple(sorted(a[4]))) for t, a in acc.items()}


def total_cost(by_tier: Mapping[str, TierUsage]) -> float | None:
    costs = [u.cost_usd for u in by_tier.values()]
    return None if any(c is None for c in costs) else sum(c for c in costs if c is not None)
