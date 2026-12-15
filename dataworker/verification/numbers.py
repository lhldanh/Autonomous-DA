"""Pull numbers out of prose and match them against table cells.

Shared by L1 (claim vs artifact) and L3 (report sentence vs findings). Pure functions.

A parsed number remembers how precisely it was written: "1.2 million" is a rounded figure, so
it matches any cell within half a unit of its last printed digit, while "9,406" must match to
the unit. Percentages match either the raw cell (a `pct` column holding 12.3) or the cell as a
fraction (a `rate` column holding 0.123). Signs are ignored when matching: "revenue fell 12%"
is backed by a cell of -12.
"""

from __future__ import annotations

import enum
import math
import re
from dataclasses import dataclass

import polars as pl

_SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b")
_ID_TOKEN = re.compile(r"\b(?:f|art|run|r\d+)[-.][\w.-]*\w", re.IGNORECASE)
_NUMBER = re.compile(
    r"""(?<![\w.])
    (?P<sign>[-\u2212])?
    (?P<cur>R\$|\$|€|£)?\s?
    (?P<int>\d{1,3}(?:,\d{3})+|\d+)
    (?:\.(?P<frac>\d+))?
    (?P<suf>%|\s?percent\b|\s?(?:thousand|million|billion)\b|(?:k|mn|bn|m|b)\b)?
    (?![\w])""",
    re.VERBOSE | re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ParsedNumber:
    raw: str
    value: float  # scaled by k/m/b; a percentage keeps its face value (12.3 for "12.3%")
    decimals: int
    scale: float
    is_percent: bool
    is_currency: bool
    start: int
    end: int

    @property
    def abs_tol(self) -> float:
        """Half a unit of the last printed digit, in the number's own units."""
        return 0.5 * 10.0**-self.decimals * self.scale


def _mask(text: str, *patterns: re.Pattern[str]) -> str:
    for p in patterns:
        text = p.sub(lambda m: " " * len(m.group(0)), text)
    return text


def extract_numbers(text: str, *, skip_years: bool = True) -> list[ParsedNumber]:
    """Numbers in `text`, in order. Dates, ids (`f-12ab`, `art-..`), `Q2`, `1st` and (by default)
    bare four-digit years are not numbers for this purpose."""
    masked = _mask(text, _ISO_DATE, _ID_TOKEN)
    out: list[ParsedNumber] = []
    for m in _NUMBER.finditer(masked):
        int_part = m.group("int")
        frac = m.group("frac")
        suf = (m.group("suf") or "").strip().lower()
        is_percent = suf in ("%", "percent")
        scale = 1.0 if is_percent else _SCALES.get(suf, 1.0)
        if (
            skip_years
            and frac is None
            and not suf
            and not m.group("cur")
            and "," not in int_part
            and len(int_part) == 4
            and 1900 <= int(int_part) <= 2100
        ):
            continue
        value = float(int_part.replace(",", "") + (f".{frac}" if frac else ""))
        if m.group("sign"):
            value = -value
        out.append(
            ParsedNumber(
                raw=m.group(0).strip(),
                value=value * scale,
                decimals=len(frac) if frac else 0,
                scale=scale,
                is_percent=is_percent,
                is_currency=bool(m.group("cur")),
                start=m.start(),
                end=m.end(),
            )
        )
    return out


class MatchKind(enum.StrEnum):
    DIRECT = "direct"  # cell == number
    FRACTION = "fraction"  # number is a percentage and the cell holds it as a fraction (0.123)
    ROW_COUNT = "row_count"  # number equals the number of rows


@dataclass(frozen=True, slots=True)
class CellMatch:
    number: ParsedNumber
    kind: MatchKind
    column: str | None
    artifact_id: str | None = None


def numeric_columns(df: pl.DataFrame) -> list[str]:
    return [c for c, t in df.schema.items() if t.is_numeric()]


def _as_float(s: pl.Series) -> pl.Series:
    return s.cast(pl.Float64, strict=False)


def match_in_frame(
    num: ParsedNumber,
    df: pl.DataFrame,
    *,
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
) -> list[tuple[str, MatchKind]]:
    """Columns of `df` holding a cell that matches `num` (and how). Tolerance is the largest of
    the number's own rounding, `abs_tol`, and `rel_tol * |value|`."""
    tol = max(num.abs_tol, abs_tol, rel_tol * abs(num.value))
    target = abs(num.value)
    hits: list[tuple[str, MatchKind]] = []
    for col in numeric_columns(df):
        s = _as_float(df[col]).drop_nulls().drop_nans().abs()
        if s.len() == 0:
            continue
        if bool(((s - target).abs() <= tol).any()):
            hits.append((col, MatchKind.DIRECT))
        elif num.is_percent and bool((((s * 100.0) - target).abs() <= tol).any()):
            hits.append((col, MatchKind.FRACTION))
    return hits


def approx_equal(a: float, b: float, *, rel_tol: float = 0.005, abs_tol: float = 1e-9) -> bool:
    return math.isclose(abs(a), abs(b), rel_tol=rel_tol, abs_tol=abs_tol)


def numbers_match(a: ParsedNumber, b: ParsedNumber, *, rel_tol: float = 0.005) -> bool:
    """Two written numbers denote the same quantity (rounding-aware, sign-insensitive).
    "12.3%" matches "12.3 percent" but not "12.3"."""
    if a.is_percent != b.is_percent:
        return False
    tol = max(a.abs_tol, b.abs_tol, rel_tol * max(abs(a.value), abs(b.value)))
    return abs(abs(a.value) - abs(b.value)) <= tol
