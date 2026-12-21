"""A small semantic layer (ADA-53): governed metric definitions for the SQL prompt.

Metrics live in ``data/metrics.json``. ``resolve_metrics`` finds definitions the question names
explicitly; ``ambiguity`` flags generic business words ("revenue", "sales", "delivery time")
that map to several definitions, so the Understand/Clarify phase can ask which one is meant
instead of silently picking one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, Field

from dataworker.text2sql.text import tokenize

METRICS_PATH = Path(__file__).parent / "data" / "metrics.json"
NYC_TAXI_METRICS_PATH = Path(__file__).parent / "data" / "nyc_taxi_metrics.json"


class MetricDef(BaseModel):
    name: str
    description: str
    aliases: list[str] = Field(default_factory=list)
    expression: str  # Spark SQL aggregate, using the aliases from ``joins``
    tables: list[str]
    joins: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    grain: str = ""
    pitfalls: list[str] = Field(default_factory=list)
    unit: str = ""

    def render(self) -> str:
        """Compact prompt block for this metric."""
        lines = [f"- {self.name}: {self.description}", f"  expression: {self.expression}"]
        if self.joins:
            lines.append("  from: " + "; ".join(self.joins))
        if self.filters:
            lines.append("  filters: " + " AND ".join(self.filters))
        if self.grain:
            lines.append(f"  grain: {self.grain}")
        lines.extend(f"  pitfall: {p}" for p in self.pitfalls)
        return "\n".join(lines)


class AmbiguousTerm(BaseModel):
    term: str
    triggers: list[str]
    candidates: list[str]
    clarification: str
    default: str | None = None  # candidate used when nobody answers (None: the first candidate)


class Ambiguity(BaseModel):
    """A business term in the question with several candidate definitions."""

    term: str
    candidates: list[MetricDef]
    clarification: str
    default: str | None = None  # metric name from `candidates`, if the layer prefers one


class SemanticLayer:
    def __init__(
        self,
        metrics: Iterable[MetricDef],
        ambiguous: Iterable[AmbiguousTerm] = (),
        population_terms: Iterable[str] = (),
    ):
        self.metrics = {m.name: m for m in metrics}
        # words that name a population the user may pin (order statuses, ...); empty = none known
        self._population = (
            re.compile(r"\b(" + "|".join(re.escape(t) for t in population_terms) + r")\b", re.I)
            if population_terms
            else None
        )
        self.ambiguous = list(ambiguous)
        for a in self.ambiguous:
            missing = [c for c in a.candidates if c not in self.metrics]
            if missing:
                raise ValueError(f"ambiguous term {a.term!r} names unknown metrics {missing}")
            if a.default is not None and a.default not in a.candidates:
                raise ValueError(
                    f"ambiguous term {a.term!r}: default {a.default!r} is not a candidate"
                )
        # alias phrase (tokenised, stopwords kept) -> metric name; the name itself is an alias
        self._aliases: list[tuple[tuple[str, ...], str]] = []
        for m in self.metrics.values():
            for phrase in {m.name.replace("_", " "), *m.aliases}:
                self._aliases.append((_phrase(phrase), m.name))
        self._aliases.sort(key=lambda x: (-len(x[0]), x[1]))

    @classmethod
    def load(cls, path: Path | str = METRICS_PATH) -> SemanticLayer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            (MetricDef.model_validate(m) for m in data["metrics"]),
            (AmbiguousTerm.model_validate(a) for a in data.get("ambiguous_terms", [])),
            data.get("population_terms", []),
        )

    @classmethod
    def nyc_taxi(cls) -> SemanticLayer:
        return cls.load(NYC_TAXI_METRICS_PATH)

    def get(self, name: str) -> MetricDef:
        return self.metrics[name]

    def resolve_metrics(self, question: str) -> list[MetricDef]:
        """Definitions whose name or alias appears in the question, in order of appearance.

        Bare ambiguous words ("revenue") do not resolve; see ``ambiguity``.
        """
        tokens = _phrase(question)
        hits: dict[str, int] = {}
        for phrase, name in self._aliases:
            pos = _find(tokens, phrase)
            if pos >= 0 and (name not in hits or pos < hits[name]):
                hits[name] = pos
        found = [self.metrics[n] for n, _p in sorted(hits.items(), key=lambda x: (x[1], x[0]))]
        if self._defines_own_measure(question):
            # The question already spells out the formula ("sum of item prices, freight
            # excluded"); the metric's default population (its order-status filter) must not be
            # imposed on top. Expression and grain stay as guidance.
            found = [m.model_copy(update={"filters": []}) for m in found]
        return found

    def _defines_own_measure(self, question: str) -> bool:
        """True when the question gives the measure's formula itself, not just a business term,
        and names none of the layer's population terms (a named population is the user's own)."""
        if self._population is None or self._population.search(question):
            return False
        return _OWN_MEASURE.search(question) is not None

    def ambiguity(self, question: str) -> list[Ambiguity]:
        """Ambiguous terms in the question, unless the question already pins a definition.

        "revenue including freight" names ``revenue_incl_freight`` explicitly, so "revenue"
        is not reported for that question.
        """
        tokens = _phrase(question)
        resolved = {m.name for m in self.resolve_metrics(question)}
        out: list[Ambiguity] = []
        for a in self.ambiguous:
            if not any(_find(tokens, _phrase(t)) >= 0 for t in a.triggers):
                continue
            if resolved & set(a.candidates):
                continue
            out.append(
                Ambiguity(
                    term=a.term,
                    candidates=[self.metrics[c] for c in a.candidates],
                    clarification=a.clarification,
                    default=a.default,
                )
            )
        return out


_OWN_MEASURE = re.compile(
    r"\b(sum of|average of|mean of|count of)\b[^.?]*\b(price|prices|value|values|amount)\b", re.I
)


def _phrase(text: str) -> tuple[str, ...]:
    return tuple(tokenize(text, keep_stopwords=True))


def _find(seq: tuple[str, ...], sub: tuple[str, ...]) -> int:
    n = len(sub)
    if n == 0:
        return -1
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == sub:
            return i
    return -1


_DEFAULT: SemanticLayer | None = None


def default_layer() -> SemanticLayer:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = SemanticLayer.load()
    return _DEFAULT


def resolve_metrics(question: str) -> list[MetricDef]:
    return default_layer().resolve_metrics(question)


def ambiguity(question: str) -> list[Ambiguity]:
    return default_layer().ambiguity(question)
