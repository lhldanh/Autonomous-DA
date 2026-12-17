"""Memory suggestions an investigator attaches to a finding (plan section 8).

Investigators never write memory. They may SUGGEST a candidate on a finding; the suggestion is a
small structured object (kind, key, short statement, confidence), never raw tool or data text, and
it reaches the Memory Manager only after `memory.safety` checked it (here at record time and again
at forward time). `suggestion_candidate` turns one into the manager's `Candidate`, with the finding
as its evidence; the manager's write gate still decides.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from dataworker.memory.models import (
    Candidate,
    EvidenceRef,
    MemoryKind,
    Reason,
    normalize_key,
)
from dataworker.memory.safety import scan_text

MAX_SUGGESTIONS = 3
MAX_MEMORY_IDS = 5
MAX_SUGGESTION_KEY = 80
MAX_SUGGESTION_CONTENT = 300
MemoryId = Annotated[str, Field(min_length=1, max_length=64)]
# Kinds an investigator may suggest: facts about the data, never preferences or definitions.
SUGGESTABLE_KINDS = frozenset(
    {MemoryKind.SCHEMA_FACT, MemoryKind.DATA_QUIRK, MemoryKind.QUERY_PATTERN, MemoryKind.CAVEAT}
)


class MemorySuggestion(BaseModel):
    """A candidate memory proposed by an investigator. Bounded; it is only a suggestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: MemoryKind = Field(description="schema_fact, data_quirk, query_pattern or caveat.")
    key: str = Field(
        min_length=3,
        max_length=MAX_SUGGESTION_KEY,
        description="Short snake_case name, e.g. orders_delivered_date_nullable.",
    )
    content: str = Field(
        min_length=10,
        max_length=MAX_SUGGESTION_CONTENT,
        description="One sentence in your own words; never paste query output or data values.",
    )
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)


def suggestion_problem(s: MemorySuggestion) -> Reason | None:
    """Why `s` must not reach the Memory Manager (a reason code), or None when it is safe."""
    if s.kind not in SUGGESTABLE_KINDS:
        return Reason.ACCESS_DENIED
    hit = scan_text([s.key, s.content])
    return hit[0] if hit else None


def screen_suggestions(
    suggestions: Iterable[MemorySuggestion], *, limit: int = MAX_SUGGESTIONS
) -> tuple[list[MemorySuggestion], list[Reason]]:
    """(suggestions that pass `memory.safety`, deduplicated by kind and key; reasons of the
    dropped ones). Never raises."""
    kept: list[MemorySuggestion] = []
    dropped: list[Reason] = []
    seen: set[tuple[MemoryKind, str]] = set()
    for s in suggestions:
        why = suggestion_problem(s)
        ident = (s.kind, normalize_key(s.key))
        if why is not None:
            dropped.append(why)
        elif ident not in seen and len(kept) < limit:
            seen.add(ident)
            kept.append(s)
    return kept, dropped


def restrict_memory_ids(
    cited: Sequence[str], shown: Collection[str]
) -> tuple[list[str], list[str]]:
    """(cited ids that the brief really showed, in order and unique; the ids that were not shown).
    A finding may only rest on a memory the investigator was handed."""
    ok: list[str] = []
    bad: list[str] = []
    for m in dict.fromkeys(cited):
        (ok if m in shown else bad).append(m)
    return ok[:MAX_MEMORY_IDS], bad


def resolve_finding_memory(
    cited: Sequence[str], suggestions: Sequence[MemorySuggestion], shown: Collection[str]
) -> tuple[list[str], list[MemorySuggestion], list[str]]:
    """What `record_finding` stores: (memory ids the brief showed, suggestions that passed the
    safety checks, warnings for the model). Nothing here fails a finding."""
    ids, unknown = restrict_memory_ids(cited, shown)
    kept, dropped = screen_suggestions(suggestions)
    warnings: list[str] = []
    if unknown:
        warnings.append(f"{len(unknown)} memory id(s) were not in your brief and were ignored")
    if dropped or len(suggestions) > len(kept) + len(dropped):
        warnings.append("some memory suggestions were dropped (unsafe, unsupported or duplicate)")
    return ids, kept, warnings


def suggestion_candidate(
    s: MemorySuggestion,
    *,
    workspace_id: str,
    run_id: str,
    finding_id: str,
    step_id: str | None = None,
    dataset_hash: str | None = None,
) -> Candidate | None:
    """The manager `Candidate` for `s`, evidenced by the finding; None if it fails the checks."""
    if suggestion_problem(s) is not None:
        return None
    return Candidate(
        workspace_id=workspace_id,
        kind=s.kind,
        key=s.key,
        content=" ".join(s.content.split()),
        structured={"origin": "finding_suggestion"},
        evidence=(EvidenceRef(kind="finding", id=finding_id[:128], run_id=run_id),),
        confidence=s.confidence,
        finding_id=finding_id[:128],
        step_id=step_id,
        dataset_hash=dataset_hash,
    )


__all__ = [
    "MAX_MEMORY_IDS",
    "MAX_SUGGESTIONS",
    "SUGGESTABLE_KINDS",
    "MemoryId",
    "MemorySuggestion",
    "resolve_finding_memory",
    "restrict_memory_ids",
    "screen_suggestions",
    "suggestion_candidate",
    "suggestion_problem",
]
