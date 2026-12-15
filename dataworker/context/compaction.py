"""Compaction: raw tool results and history turns into small, citable records.

Everything here is a pure function (the optional LLM summarizer is injected and off by default).
Two rules hold throughout:

* artifact ids are never lost: every rendering of an ``Observation`` or ``LedgerEntry`` carries
  all of its ids, including the smallest one;
* compaction is idempotent: compacting something already compacted returns it unchanged.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Protocol

from dataworker.context.sections import Item

OBS_PREFIX = "[obs]"
ARTIFACT_ID = re.compile(r"\bart-[A-Za-z0-9]{6,}\b")
MAX_STAT_COLUMNS = 12
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def find_artifact_ids(text: str) -> tuple[str, ...]:
    """Artifact ids mentioned in ``text``, first occurrence order, no duplicates."""
    return tuple(dict.fromkeys(ARTIFACT_ID.findall(text)))


def _merge_ids(*groups: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(i for g in groups for i in g))


def _one_line(text: object, limit: int) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[: max(limit - 1, 0)] + "…"


def elide_middle(text: str, max_chars: int) -> str:
    """``text`` cut in the middle so the result (marker included) has at most ``max_chars``."""
    if len(text) <= max_chars:
        return text
    marker = f" [... {len(text)} chars, middle elided ...] "
    keep = max_chars - len(marker)
    if keep <= 0:
        return text[: max(max_chars - 1, 0)] + "…" if max_chars > 0 else ""
    head, tail = (keep + 1) // 2, keep // 2
    return text[:head] + marker + (text[len(text) - tail :] if tail else "")


# ---------------------------------------------------------------------------------------
# Observation


@dataclass(frozen=True)
class ColumnStat:
    name: str
    nulls: int
    min: str | None = None  # numeric columns only
    max: str | None = None
    distinct: int | None = None  # non-numeric columns only (over the rows given)

    def render(self) -> str:
        parts = [f"nulls={self.nulls}"]
        if self.min is not None:
            parts += [f"min={self.min}", f"max={self.max}"]
        if self.distinct is not None:
            parts.append(f"distinct={self.distinct}")
        return f"{self.name}: " + " ".join(parts)


@dataclass(frozen=True)
class Observation:
    """Compact stand-in for a tool result. The full data stays in the artifact store."""

    tool: str
    kind: str = "table"  # table | text | error
    artifact_ids: tuple[str, ...] = ()
    row_count: int | None = None
    columns: tuple[str, ...] = ()
    head_rows: tuple[tuple[str, ...], ...] = ()
    stats: tuple[ColumnStat, ...] = ()
    sql: str | None = None
    text: str | None = None
    stats_rows: int | None = None  # rows the stats were computed over (< row_count if truncated)
    summary: str | None = None  # accepted LLM summary, if any
    summary_rejected: str | None = None

    def _header(self) -> str:
        parts = [f"{OBS_PREFIX} {self.tool} {self.kind}"]
        if self.row_count is not None:
            parts.append(f"rows={self.row_count}")
        if self.columns:
            parts.append(f"cols={len(self.columns)}")
        if self.artifact_ids:
            parts.append("artifact=" + ",".join(self.artifact_ids))
        return " ".join(parts)

    def variants(self) -> tuple[str, ...]:
        """Renderings from fullest to smallest; each carries every artifact id."""
        header = self._header()
        if self.text and self.text.startswith(OBS_PREFIX):  # already compacted: pass through
            first = self.text.split("\n", 1)[0]
            return (self.text,) if first == self.text else (self.text, first)
        shape = f"columns: {', '.join(self.columns)}" if self.columns else ""
        rows = [" | ".join(r) for r in self.head_rows]
        stats = [s.render() for s in self.stats]
        if self.stats_rows is not None and self.row_count and self.stats_rows < self.row_count:
            stats.insert(0, f"(stats over the first {self.stats_rows} of {self.row_count} rows)")
        summary = [f"summary: {self.summary}"] if self.summary else []
        sql = [f"sql: {_one_line(self.sql, 400)}"] if self.sql else []
        body = [self.text] if self.text else []

        full = [header, *sql, shape, *rows, *stats, *summary, *body]
        mid = [
            header,
            shape,
            *rows[:2],
            *stats,
            *summary,
            *([_one_line(self.text, 200)] if self.text else []),
        ]
        small = [header, *(stats[:3] if stats else []), *summary]
        if self.text and not stats and not summary:
            small = [header, _one_line(self.text, 80)]
        smallest = [header]
        out: list[str] = []
        for lines in (full, mid, small, smallest):
            text = "\n".join(line for line in lines if line)
            if not out or text != out[-1]:
                out.append(text)
        return tuple(out)

    def render(self) -> str:
        return self.variants()[0]

    def as_item(self, *, score: float = 0.0, key: str = "") -> Item:
        return Item(self.variants(), score=score, key=key or ",".join(self.artifact_ids))


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)


def _is_null(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _fmt_cell(v: object, limit: int) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return format(v, ".6g")
    return _one_line(v, limit)


def _fmt_num(v: int | float | Decimal) -> str:
    if isinstance(v, float):
        return format(v, ".6g")
    return str(v)


def column_stats(name: str, values: Iterable[object]) -> ColumnStat:
    nulls = 0
    lo: Any = None
    hi: Any = None
    numeric = True
    seen: set[str] = set()
    any_value = False
    for v in values:
        if _is_null(v):
            nulls += 1
            continue
        any_value = True
        if numeric and _is_number(v):
            if isinstance(v, float) and math.isinf(v):
                continue  # not a usable bound; the column stays numeric
            lo = v if lo is None or v < lo else lo
            hi = v if hi is None or v > hi else hi
        else:
            numeric = False
        if len(seen) <= 10_000:
            seen.add(str(v))
    if numeric and any_value:
        return ColumnStat(name, nulls, _fmt_num(lo), _fmt_num(hi))
    return ColumnStat(name, nulls, distinct=len(seen) if any_value else 0)


def compact_table(
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    tool: str = "sql",
    sql: str | None = None,
    artifact_ids: Iterable[str] = (),
    total_rows: int | None = None,
    head_rows: int = 5,
    max_cell_chars: int = 60,
) -> Observation:
    """Shape, head rows and per-column nulls / min / max of a query result.

    ``rows`` may be only a preview of the artifact: pass ``total_rows`` for the real count.
    """
    cols = tuple(str(c) for c in columns)
    head = tuple(
        tuple(_fmt_cell(v, max_cell_chars) for v in row[: len(cols)]) for row in rows[:head_rows]
    )
    stats = tuple(
        column_stats(c, (row[i] if i < len(row) else None for row in rows))
        for i, c in enumerate(cols[:MAX_STAT_COLUMNS])
    )
    return Observation(
        tool=tool,
        kind="table",
        artifact_ids=_merge_ids(artifact_ids),
        row_count=total_rows if total_rows is not None else len(rows),
        columns=cols,
        head_rows=head,
        stats=stats,
        sql=sql,
        stats_rows=len(rows),
    )


def compact_text(
    text: str,
    *,
    tool: str = "tool",
    kind: str = "text",
    artifact_ids: Iterable[str] = (),
    max_chars: int = 600,
) -> Observation:
    """Long text cut in the middle; ids found anywhere in it (even the cut part) are kept."""
    ids = _merge_ids(artifact_ids, find_artifact_ids(text))
    if text.startswith(OBS_PREFIX):
        return Observation(tool=tool, kind=kind, artifact_ids=ids, text=text)
    return Observation(
        tool=tool, kind=kind, artifact_ids=ids, text=elide_middle(text.strip(), max_chars)
    )


def compact_tool_result(
    result: Observation | str | Mapping[str, Any],
    *,
    tool: str = "tool",
    artifact_ids: Iterable[str] = (),
    max_chars: int = 600,
    head_rows: int = 5,
) -> Observation:
    """Dispatch on shape: an Observation passes through, ``{"columns", "rows"}`` becomes a table,
    anything else is compacted as text (JSON if it is a mapping)."""
    if isinstance(result, Observation):
        return result
    if isinstance(result, Mapping):
        cols, rows = result.get("columns"), result.get("rows")
        if isinstance(cols, Sequence) and isinstance(rows, Sequence) and not isinstance(cols, str):
            names = [c.get("name", c) if isinstance(c, Mapping) else c for c in cols]
            ids = _merge_ids(artifact_ids, result.get("artifact_ids") or ())
            return compact_table(
                names,
                rows,
                tool=str(result.get("tool", tool)),
                sql=result.get("sql"),
                artifact_ids=ids,
                total_rows=result.get("row_count"),
                head_rows=head_rows,
            )
        text = json.dumps(result, ensure_ascii=False, default=str)
        return compact_text(
            text,
            tool=tool,
            artifact_ids=_merge_ids(artifact_ids, result.get("artifact_ids") or ()),
            max_chars=max_chars,
        )
    return compact_text(result, tool=tool, artifact_ids=artifact_ids, max_chars=max_chars)


# ---------------------------------------------------------------------------------------
# History -> findings ledger entries


@dataclass(frozen=True)
class HistoryTurn:
    role: str  # assistant | tool | user
    content: str
    tool: str | None = None
    artifact_ids: tuple[str, ...] = ()
    step: int = 0


@dataclass(frozen=True)
class LedgerEntry:
    """One line of the findings ledger as the model sees it: claim, evidence ids, caveat."""

    claim: str
    evidence_ids: tuple[str, ...] = ()
    caveat: str | None = None
    confidence: str | None = None
    id: str | None = None
    step: int = 0

    @classmethod
    def from_finding(cls, finding: Any) -> LedgerEntry:
        """From an ``investigator.ledger.Finding`` (duck-typed: no import cycle)."""
        return cls(
            claim=finding.claim,
            evidence_ids=tuple(finding.evidence_artifact_ids),
            caveat=finding.caveat,
            confidence=finding.confidence,
            id=finding.id,
        )

    def _evidence(self) -> str:
        return f" [evidence: {', '.join(self.evidence_ids)}]" if self.evidence_ids else ""

    def variants(self) -> tuple[str, ...]:
        tag = f"{self.id} " if self.id else ""
        conf = f" ({self.confidence})" if self.confidence else ""
        full = f"- {tag}{self.claim}{conf}{self._evidence()}"
        if self.caveat:
            full += f" caveat: {self.caveat}"
        compact = f"- {tag}{_one_line(self.claim, 160)}{self._evidence()}"
        one = f"- {_one_line(self.claim, 60)}{self._evidence()}"
        out: list[str] = []
        for v in (full, compact, one):
            if not out or v != out[-1]:
                out.append(v)
        return tuple(out)

    def render(self) -> str:
        return self.variants()[0]

    def as_item(self, *, score: float = 0.0) -> Item:
        return Item(self.variants(), score=score, key=self.id or str(self.step))


def turn_to_entry(turn: HistoryTurn, *, max_claim: int = 300) -> LedgerEntry:
    """A claim line for one history turn; every artifact id of the turn is kept as evidence."""
    ids = _merge_ids(turn.artifact_ids, find_artifact_ids(turn.content))
    if turn.content.startswith(OBS_PREFIX):
        first = turn.content.split("\n", 1)[0]
        claim = _one_line(first.removeprefix(OBS_PREFIX), max_claim)
    elif turn.role == "tool":
        obs = compact_text(turn.content, tool=turn.tool or "tool", max_chars=max_claim)
        claim = _one_line(f"{obs.tool}: {obs.text}", max_claim)
    else:
        claim = _one_line(turn.content, max_claim)
    return LedgerEntry(claim=claim or "(empty turn)", evidence_ids=ids, step=turn.step)


def history_to_ledger(
    history: Sequence[HistoryTurn | LedgerEntry], *, max_claim: int = 300
) -> list[LedgerEntry]:
    """Fold turns into ledger entries, order kept. Existing entries pass through unchanged and
    duplicates (same claim and evidence) are merged, so running it twice is a no-op."""
    out: list[LedgerEntry] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for h in history:
        entry = h if isinstance(h, LedgerEntry) else turn_to_entry(h, max_claim=max_claim)
        key = (entry.claim, entry.evidence_ids)
        if key in seen:
            continue
        seen.add(key)
        out.append(entry)
    return out


# ---------------------------------------------------------------------------------------
# Optional LLM summarizer with a number-preservation guard


class Summarizer(Protocol):
    def summarize(self, text: str, *, max_chars: int) -> str: ...


def _norm_number(raw: str) -> str:
    s = raw.replace(",", "")
    neg = s.startswith("-")
    whole, _, frac = s.lstrip("-").partition(".")
    whole = whole.lstrip("0") or "0"
    frac = frac.rstrip("0")
    return ("-" if neg else "") + whole + (f".{frac}" if frac else "")


def numbers_in(text: str) -> set[str]:
    return {_norm_number(m) for m in _NUMBER.findall(text)}


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    unknown_numbers: tuple[str, ...] = ()


def number_guard(summary: str, source: str) -> GuardResult:
    """Every number in ``summary`` must appear in ``source`` (commas and trailing zeros ignored).

    Strict on purpose: numbered lists, rounded figures ("about 1.2k") and derived values are
    rejected, so a summary can never introduce a figure the data did not contain.
    """
    unknown = sorted(numbers_in(summary) - numbers_in(source))
    return GuardResult(not unknown, tuple(unknown))


def summarize_observation(
    obs: Observation, summarizer: Summarizer | None, *, max_chars: int = 400
) -> Observation:
    """Attach an LLM summary if one is given, guarded; otherwise (or if rejected) the
    deterministic observation is returned, with the rejection reason recorded."""
    if summarizer is None or obs.summary is not None:
        return obs
    source = obs.render()
    try:
        summary = summarizer.summarize(source, max_chars=max_chars).strip()
    except Exception as exc:  # a summarizer failure must never break context building
        return replace(obs, summary_rejected=f"summarizer failed: {type(exc).__name__}")
    if not summary:
        return replace(obs, summary_rejected="empty summary")
    guard = number_guard(summary, source)
    if not guard.ok:
        return replace(
            obs, summary_rejected="numbers not in source: " + ", ".join(guard.unknown_numbers)
        )
    return replace(obs, summary=_one_line(summary, max_chars))
