"""Plain data of the answer synthesis: what the synthesizer is given and what it returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Confidence = Literal["low", "medium", "high"]
CONFIDENCE_ORDER: tuple[Confidence, ...] = ("low", "medium", "high")
MAX_FIGURES = 8_000  # chars of figures per finding in the prompt (a whole small table fits)
MAX_NUMBERS = 1_500  # raw numeric facts kept per finding for the grounding check


def lowest(*levels: Confidence) -> Confidence:
    return min(levels, key=CONFIDENCE_ORDER.index) if levels else "low"


@dataclass(frozen=True)
class FindingFacts:
    """A verified finding as the synthesizer sees it. `figures` is a small text rendering of the
    result of its evidence artifacts; `numbers` the numeric cells behind it, for grounding."""

    id: str
    claim: str
    caveat: str | None = None
    confidence: Confidence = "medium"
    status: str = "supported"  # supported | refuted | inconclusive
    figures: str = ""
    numbers: tuple[float, ...] = ()
    truncated: bool = False  # an evidence artifact was cut by the row cap
    verifier: str | None = None  # confirmed | inconclusive | contradicted; None: not verified


@dataclass(frozen=True)
class HypothesisFacts:
    statement: str
    status: str  # supported | refuted | inconclusive


@dataclass(frozen=True)
class SynthesisInput:
    objective: str
    findings: tuple[FindingFacts, ...]
    hypotheses: tuple[HypothesisFacts, ...] = ()
    gaps: tuple[str, ...] = ()  # steps that failed, were rejected or never ran
    partial: bool = False
    stop_reason: str | None = None  # why a partial run ended
    rejected_ids: tuple[str, ...] = ()  # findings verification rejected (never citable)


class KeyPointReply(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=400)
    finding_ids: list[str] = Field(default_factory=list, max_length=8)


class SynthesisReply(BaseModel):
    """What the model may say. Strict: unknown keys or values are errors, not ignored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
    key_points: list[KeyPointReply] = Field(default_factory=list, max_length=6)
    limits: list[str] = Field(default_factory=list, max_length=8)
    confidence: Confidence


@dataclass(frozen=True)
class KeyPoint:
    text: str
    finding_ids: tuple[str, ...]


@dataclass(frozen=True)
class Synthesis:
    answer: str
    key_points: tuple[KeyPoint, ...]
    limits: tuple[str, ...]
    confidence: Confidence
    partial: bool = False
    fallback_reason: str | None = None  # set: the section was built from the findings alone
    dropped: tuple[str, ...] = ()  # sentences removed by the grounding check, with the reason
    tokens: int = 0
    findings: int = 0
    model_confidence: Confidence | None = None  # what the model wrote (None: no model value)
    confidence_ceiling: Confidence | None = None  # what the verified facts allow
    ceiling_inputs: dict[str, object] = field(default_factory=dict)
    ceiling_rules: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())

    @property
    def fallback(self) -> bool:
        return self.fallback_reason is not None
