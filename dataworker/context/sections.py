"""Section model: what the builder is given, before any budget is applied."""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass, field

ROLES = ("system", "user")


class Strategy(enum.StrEnum):
    """How a section gives up tokens, in order, when it is over its max or the total is."""

    NONE = "none"  # cannot shrink: fits as is, or the optional section is dropped / overflow
    ELIDE_MIDDLE = "elide_middle"  # keep head and tail of the text, cut the middle
    SHRINK_OLDEST_FIRST = "shrink_oldest_first"  # oldest item: next smaller variant, then drop
    SHRINK_LOWEST_SCORE_FIRST = "shrink_lowest_score_first"  # lowest score item first (ties: later)


@dataclass(frozen=True)
class Item:
    """One entry of a list section with progressively smaller renderings.

    ``variants[0]`` is the full text, each following one is smaller; the last is the smallest
    form that is still worth showing (for example the artifact id line). After the last variant
    the item is dropped.
    """

    variants: tuple[str, ...]
    score: float = 0.0
    key: str = ""

    def __post_init__(self) -> None:
        if not self.variants or any(not v for v in self.variants):
            raise ValueError("an Item needs at least one non-empty variant")

    @classmethod
    def of(cls, text: str, *, score: float = 0.0, key: str = "") -> Item:
        return cls((text,), score, key)


@dataclass(frozen=True)
class Section:
    """A named block of the prompt.

    ``priority``: higher is kept longer (the lowest priority section degrades first).
    ``min_tokens``: degradation for the total budget never goes below it (a section of a
    strategy NONE counts its full size as its floor). ``max_tokens``: hard cap, enforced first.
    ``mandatory``: never dropped; the build raises ``ContextOverflow`` instead.
    """

    name: str
    text: str = ""
    items: tuple[Item, ...] = ()
    role: str = "user"
    title: str | None = None
    priority: int = 50
    min_tokens: int = 0
    max_tokens: int | None = None
    mandatory: bool = False
    strategy: Strategy = Strategy.NONE
    min_items: int = 0
    omitted_noun: str = "items"
    tag: str | None = None  # wrap the body as <tag>\nbody\n</tag> (kept when the body is elided)
    separator: str | None = (
        None  # joins this section to the previous one of its role (default "\n\n")
    )
    preamble: str = ""  # first line of an item section, always kept (e.g. a pre-omitted count)
    meta: dict[str, str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("section name must not be empty")
        if self.role not in ROLES:
            raise ValueError(f"section {self.name!r}: role must be one of {ROLES}")
        if self.text and self.items:
            raise ValueError(f"section {self.name!r}: give text or items, not both")
        if self.min_tokens < 0 or (self.max_tokens is not None and self.max_tokens < 0):
            raise ValueError(f"section {self.name!r}: token limits must be >= 0")
        if self.max_tokens is not None and self.min_tokens > self.max_tokens:
            raise ValueError(f"section {self.name!r}: min_tokens exceeds max_tokens")
        item_strategies = (Strategy.SHRINK_OLDEST_FIRST, Strategy.SHRINK_LOWEST_SCORE_FIRST)
        if self.strategy in item_strategies and self.text:
            raise ValueError(f"section {self.name!r}: {self.strategy} needs items, not text")
        if self.strategy is Strategy.ELIDE_MIDDLE and self.items:
            raise ValueError(f"section {self.name!r}: elide_middle needs text, not items")

    @property
    def is_empty(self) -> bool:
        return not self.text.strip() and not self.items


def items_of(texts: Sequence[str], *, scores: Sequence[float] | None = None) -> tuple[Item, ...]:
    """Single-variant items from plain strings (drop-only sections such as few-shot)."""
    if scores is not None and len(scores) != len(texts):
        raise ValueError("scores and texts differ in length")
    return tuple(
        Item.of(t, score=scores[i] if scores is not None else 0.0, key=str(i))
        for i, t in enumerate(texts)
    )
