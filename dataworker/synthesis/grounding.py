"""The deterministic grounding check: a model-written sentence survives only if every number in
it appears (within rounding) in the findings it may rest on, and a key point only if it cites
existing, non-rejected findings.

The numbers of a finding are those of its claim, its caveat, its key figures text and the raw
numeric cells behind the figures. Rounding is the number's own (half a unit of its last printed
digit; `numbers.ParsedNumber.abs_tol`), a percentage also matches a fraction, and counts of the
supplied findings and hypotheses are always allowed ("3 of 4 hypotheses"). Dates, years and ids are
not numbers (`verification.numbers.extract_numbers`).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from dataworker.synthesis.models import FindingFacts, HypothesisFacts
from dataworker.verification.numbers import ParsedNumber, extract_numbers

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(" ".join(text.split())) if s.strip()]


@dataclass(frozen=True)
class Known:
    """Every value a sentence may quote: (value, tolerance) pairs."""

    values: tuple[tuple[float, float], ...]

    @classmethod
    def of(cls, findings: Iterable[FindingFacts], extra: Iterable[float] = ()) -> Known:
        out: list[tuple[float, float]] = [(float(v), 0.0) for v in extra]
        for f in findings:
            text = " ".join(t for t in (f.claim, f.caveat or "", f.figures) if t)
            out += [(p.value, p.abs_tol) for p in extract_numbers(text, skip_years=False)]
            out += [(v, 0.0) for v in f.numbers]
        return cls(tuple(out))

    def has(self, n: ParsedNumber) -> bool:
        target = abs(n.value)
        for v, tol in self.values:
            # float noise only: an absolute floor would swallow tiny values (5.83e-10 vs 7e-10)
            t = max(n.abs_tol, tol, 1e-9 * max(target, abs(v)))
            if abs(target - abs(v)) <= t:
                return True
            # a share written as a percentage may be stored as a fraction (0.123 for 12.3%)
            frac = 0.0 < abs(v) < 1.0 and abs(target - abs(v) * 100.0) <= max(
                n.abs_tol, tol * 100.0
            )
            if n.is_percent and frac:
                return True
        return False


def count_facts(
    findings: Sequence[FindingFacts], hypotheses: Sequence[HypothesisFacts]
) -> list[float]:
    """Counts the answer may state: findings and hypotheses, in total and per status."""
    counts: list[float] = [len(findings), len(hypotheses)]
    for status in ("supported", "refuted", "inconclusive"):
        counts.append(sum(1 for f in findings if f.status == status))
        counts.append(sum(1 for h in hypotheses if h.status == status))
    return counts


def ungrounded(text: str, known: Known) -> list[str]:
    """Numbers of `text` that no known value backs (as written)."""
    return [n.raw for n in extract_numbers(text) if not known.has(n)]


@dataclass(frozen=True)
class Grounded:
    kept: tuple[str, ...]
    dropped: tuple[str, ...]  # "<sentence> (not in the findings: 12.5)"


def ground_text(text: str, known: Known) -> Grounded:
    kept: list[str] = []
    dropped: list[str] = []
    for sentence in split_sentences(text):
        bad = ungrounded(sentence, known)
        if bad:
            dropped.append(f"{_clip(sentence)} (not in the findings: {', '.join(bad)})")
        else:
            kept.append(sentence)
    return Grounded(tuple(kept), tuple(dropped))


def check_key_point(
    text: str,
    ids: Sequence[str],
    by_id: dict[str, FindingFacts],
    counts: Collection[float],
    *,
    rejected: Collection[str] = (),
) -> tuple[tuple[str, ...], str | None]:
    """`(cited ids, reason to drop)` for one key point (reason None: it stands)."""
    cited = tuple(dict.fromkeys(ids))
    if not cited:
        return cited, "cites no finding"
    missing = [i for i in cited if i not in by_id]
    if missing:
        why = "a rejected finding" if any(i in rejected for i in missing) else "unknown findings"
        return cited, f"cites {why}: {', '.join(missing)}"
    bad = ungrounded(text, Known.of((by_id[i] for i in cited), counts))
    if bad:
        return cited, f"not in the cited findings: {', '.join(bad)}"
    return cited, None


def _clip(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
