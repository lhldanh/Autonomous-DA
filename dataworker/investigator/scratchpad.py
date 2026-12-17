"""The investigator's scratchpad: short typed working notes that survive history compaction
(`PIPELINE_SCRATCHPAD`, default off; plan section 8).

`compact_messages` digests old tool results and old assistant messages, which also drops what the
investigator itself had worked out (what it learned, what it ruled out, an intermediate number).
The `note` tool writes those into a bounded scratchpad that lives in the graph state, NOT in the
message list: every model call renders it again as a pinned section through the Context Builder,
so compaction cannot touch it.

Bounds: at most ``max_entries`` notes and ``max_tokens`` rendered tokens. Over either, the lowest
retention tier goes first, oldest first within a tier:

    tier 0  `todo`, `fact`
    tier 1  `ruled_out`, `number` without an evidence ref
    tier 2  `ruled_out`, `number` with an evidence ref   (kept longest)

A `number` note with evidence refs is checkable: ``numbers_backed_by`` looks for each number of
the note in the referenced artifacts, and a note whose number is not there is tagged
`(unverified)`. Notes are working state only: never memory, never copied into a finding, dropped
when the agent run ends (only a count is kept).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import polars as pl

from dataworker.context.sections import Item
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.events.payload import default_redact
from dataworker.verification.numbers import ParsedNumber, extract_numbers, match_in_frame

log = logging.getLogger(__name__)

NoteKind = Literal["fact", "ruled_out", "todo", "number"]
NOTE_KINDS: tuple[str, ...] = ("fact", "ruled_out", "todo", "number")
MAX_NOTE_TEXT = 300
MAX_NOTE_REFS = 4
EVENT_SCRATCHPAD_NOTE = "scratchpad_note"
EVENT_PREVIEW_CHARS = 80
UNVERIFIED_TAG = "(unverified)"
SCRATCHPAD_TITLE = "Working notes (your own scratchpad: not evidence, not for the final answer)"
SCRATCHPAD_HINT = (
    "Notes tagged (unverified) have a number that is not in the artifact they cite: re-derive "
    "it from an artifact before you use it in record_finding."
)


@dataclass(frozen=True, slots=True)
class Note:
    id: int
    kind: str
    text: str
    refs: tuple[str, ...] = ()
    unverified: bool = False

    @property
    def tier(self) -> int:
        """Retention tier: the lowest is evicted first."""
        if self.kind in ("todo", "fact"):
            return 0
        return 2 if self.refs else 1

    def line(self) -> str:
        refs = f" (refs: {', '.join(self.refs)})" if self.refs else ""
        tag = f" {UNVERIFIED_TAG}" if self.unverified else ""
        return f"- [n{self.id} {self.kind}] {self.text}{refs}{tag}"

    def to_state(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "refs": list(self.refs),
            "unverified": self.unverified,
        }

    @classmethod
    def from_state(cls, raw: Mapping[str, Any]) -> Note:
        return cls(
            int(raw["id"]),
            str(raw["kind"]),
            str(raw["text"]),
            tuple(raw.get("refs") or ()),
            bool(raw.get("unverified", False)),
        )


@dataclass(frozen=True, slots=True)
class AddOutcome:
    note: Note | None  # None: the same note was already there
    evicted: tuple[Note, ...] = ()
    tokens: int = 0  # rendered size of the new note


def _clean(text: str) -> str:
    return " ".join(text.split())


class Scratchpad:
    """Bounded list of notes. Plain data in, plain data out (``to_state`` / ``from_state``), so it
    lives in the LangGraph state and the checkpoint, not in the process."""

    def __init__(
        self,
        max_entries: int,
        max_tokens: int,
        notes: Iterable[Note] = (),
        *,
        total: int | None = None,
        counter: TokenCounter = DEFAULT_COUNTER,
    ) -> None:
        if max_entries < 1 or max_tokens < 1:
            raise ValueError("scratchpad limits must be positive")
        self.max_entries = max_entries
        self.max_tokens = max_tokens
        self.notes: list[Note] = list(notes)
        self.total = len(self.notes) if total is None else total  # notes ever written
        self._counter = counter

    @classmethod
    def from_state(
        cls,
        raw: Sequence[Mapping[str, Any]] | None,
        total: int | None,
        *,
        max_entries: int,
        max_tokens: int,
        counter: TokenCounter = DEFAULT_COUNTER,
    ) -> Scratchpad:
        notes = [Note.from_state(r) for r in raw or ()]
        return cls(max_entries, max_tokens, notes, total=total, counter=counter)

    def to_state(self) -> list[dict[str, Any]]:
        return [n.to_state() for n in self.notes]

    def size(self, note: Note) -> int:
        return self._counter.count(note.line())

    def tokens(self) -> int:
        return sum(self.size(n) for n in self.notes)

    def _over(self) -> bool:
        return len(self.notes) > self.max_entries or self.tokens() > self.max_tokens

    def add(
        self, kind: str, text: str, refs: Sequence[str] = (), *, unverified: bool = False
    ) -> AddOutcome:
        if kind not in NOTE_KINDS:
            raise ValueError(f"unknown note kind {kind!r}")
        text = _clean(text)[:MAX_NOTE_TEXT]
        refs = tuple(dict.fromkeys(refs))[:MAX_NOTE_REFS]
        for n in self.notes:
            if (n.kind, n.text, n.refs) == (kind, text, refs):
                return AddOutcome(None)  # a replayed call writes nothing twice
        self.total += 1
        note = Note(self.total, kind, text, refs, unverified)
        self.notes.append(note)
        evicted: list[Note] = []
        while self._over():
            # the new note is never its own victim: the oldest of the lowest tier goes
            others = [n for n in self.notes if n is not note]
            if not others:
                break
            victim = min(others, key=lambda n: (n.tier, n.id))
            self.notes.remove(victim)
            evicted.append(victim)
            log.info(
                "scratchpad evicted note n%d (%s, tier %d) to fit %d entries / %d tokens",
                victim.id,
                victim.kind,
                victim.tier,
                self.max_entries,
                self.max_tokens,
            )
        return AddOutcome(note, tuple(evicted), self.size(note))

    def items(self) -> tuple[Item, ...]:
        """Section items, oldest first; the score is the retention rank, so if the Context
        Builder must still shrink the section the lowest tier, oldest note goes first."""
        return tuple(
            Item.of(n.line(), score=float(n.tier * 1_000_000 + n.id), key=f"n{n.id}")
            for n in self.notes
        )


def preview(text: str) -> str:
    """The first characters of a note for the event log, redacted BEFORE clipping so a secret cut
    in half by the clip cannot slip past the redactor."""
    return str(default_redact(text))[:EVENT_PREVIEW_CHARS]


def event_payload(outcome: AddOutcome, *, agent: str) -> dict[str, Any]:
    """The `scratchpad_note` event: kind, size (rendered tokens), who was evicted and at most an
    80-character preview of the text."""
    assert outcome.note is not None
    return {
        "kind": EVENT_SCRATCHPAD_NOTE,
        "agent": agent,
        "note_kind": outcome.note.kind,
        "size": outcome.tokens,
        "evicted": [{"id": n.id, "kind": n.kind} for n in outcome.evicted],
        "unverified": outcome.note.unverified,
        "preview": preview(outcome.note.text),
    }


# -- checking a noted number against the artifact it cites ----------------------------------------


def numbers_backed_by(text: str, tables: Sequence[tuple[pl.DataFrame, int]]) -> bool:
    """True when the text has at least one number and every number is found in one of the
    artifacts, as a cell (same rounding-aware matching as the L1 claim check) or as the artifact's
    row count. ``tables`` is ``[(rows, row_count), ...]``; an empty list backs nothing."""
    nums = extract_numbers(text)
    if not nums or not tables:
        return False
    return all(any(_found(n, df, rows) for df, rows in tables) for n in nums)


def _found(num: ParsedNumber, df: pl.DataFrame, row_count: int) -> bool:
    if match_in_frame(num, df):
        return True
    return not num.is_percent and abs(abs(num.value) - row_count) <= num.abs_tol


__all__ = [
    "EVENT_PREVIEW_CHARS",
    "EVENT_SCRATCHPAD_NOTE",
    "MAX_NOTE_REFS",
    "MAX_NOTE_TEXT",
    "NOTE_KINDS",
    "SCRATCHPAD_HINT",
    "SCRATCHPAD_TITLE",
    "UNVERIFIED_TAG",
    "AddOutcome",
    "Note",
    "NoteKind",
    "Scratchpad",
    "event_payload",
    "numbers_backed_by",
    "preview",
]
