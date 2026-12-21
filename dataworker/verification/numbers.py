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
    (?P<exp>[eE][-+\u2212]?\d+)?
    (?P<pow>\s?[x\u00d7*\u22c5\u00b7]\s?10\s?(?:\^\s?[-+\u2212]?\d+|[\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+))?
    (?P<suf>%|\s?percent\b|\s?(?:thousand|million|billion)\b|(?:k|mn|bn|m|b)\b)?
    (?![\w])""",
    re.VERBOSE | re.IGNORECASE,
)


_PCT = r"\d+(?:\.\d+)?\s?(?:%|percent\b)"
_LEVEL_WORD = r"(?:confidence|credible|prediction|significance)"
# Numbers that parameterise an analysis (a confidence level, a threshold, a window, a cut-off) and
# are not results the claim reports. Deliberately narrow: each pattern needs the number right next
# to its own cue word, so a real "late share 5%" or "p = 0.003" is still compared.
_PARAMETER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # "95% CI", "95% confidence interval", "95 % interval", "99% confidence level"
        rf"\b(?:{_PCT}|0?\.\d+)[\s-]*(?:{_LEVEL_WORD}[\s-]+)?(?:intervals?|levels?|bands?|CIs?)\b",
        # "confidence level of 95%", "CI = 95%", "confidence interval at 0.95"
        rf"\b(?:{_LEVEL_WORD}[\s-]+(?:intervals?|levels?)|CIs?)\s*(?:of|at|=|:)\s*(?:{_PCT}|0?\.\d+)",
        # "at the 5% level", "at the 5% significance level", "at 1% significance"
        rf"\bat\s+(?:the\s+)?{_PCT}\s+(?:{_LEVEL_WORD}\s+)?level\b",
        rf"\bat\s+(?:the\s+)?{_PCT}\s+significance\b",
        # "alpha = 0.05", "alpha < 0.01", "significance level of 0.05"
        r"(?:\balpha|\u03b1|\bsignificance\s+level|\bsignificance\s+threshold)\s*(?:of|=|:|<|\u2264|<=)?\s*0?\.\d+",
        # "p < 0.05" as a threshold (an exact "p = 0.003" is a result and is kept)
        r"\bp(?:-value)?\s*(?:<|\u2264|<=)\s*0?\.\d+",
        # "top 10", "bottom 5"
        r"\b(?:top|bottom)[\s-]+\d+\b",
        # "last 6 months", "past 30 days", "first 3 quarters"
        r"\b(?:last|past|previous|trailing|first|next)\s+\d+\s+(?:calendar\s+)?(?:hours?|days?|weeks?|months?|quarters?|years?)\b",
        # "at least 100 orders", "at most 5 groups" (not "at least 5%": that is a result)
        r"\b(?:at\s+least|at\s+most|minimum\s+of|a\s+minimum\s+of|no\s+fewer\s+than|no\s+more\s+than)\s+\d[\d,]*(?!\d|,\d|\.\d|[\d,.]*\s?(?:%|percent\b|thousand\b|million\b|billion\b|k\b|mn?\b|bn?\b))",
        # "n >= 30", "n ≥ 100"
        r"\bn\s*(?:>=|\u2265|>)\s*\d[\d,]*",
        # "F=137.42", "F(3, 3838.8) = 137.42", "t = -12.3", "chi-square = 12.5": a test statistic
        # is the output of a stats tool run on the artifact's group summaries, not one of its cells
        r"\b(?-i:[FtzHUWQ])(?:\s*\(\s*[\d.,\s]+\))?\s*(?:=|:)\s*[-\u2212]?\d[\d,]*(?:\.\d+)?(?:e[-+\u2212]?\d+)?",
        r"(?:\bchi[-\s]?squared?|\bchi2|\u03c7\u00b2|\u03c72)\s*(?:\([^)]*\))?\s*(?:=|:)\s*\d[\d,]*(?:\.\d+)?",
    )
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


_SUPERSCRIPTS = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)


def _power(written: str) -> int:
    """The exponent of a written power of ten ("\u00d710^-83", "x10\u207b\u2078")."""
    tail = re.sub(r"^\s?[x\u00d7*\u22c5\u00b7]\s?10\s?\^?\s?", "", written)
    sign = -1 if tail[:1] in ("-", "\u2212", "\u207b") else 1
    digits = tail.lstrip("-+\u2212\u207a\u207b").translate(_SUPERSCRIPTS)
    return sign * int(digits)


def _mask(text: str, *patterns: re.Pattern[str]) -> str:
    for p in patterns:
        text = p.sub(lambda m: " " * len(m.group(0)), text)
    return text


def extract_numbers(
    text: str, *, skip_years: bool = True, skip_parameters: bool = False
) -> list[ParsedNumber]:
    """Numbers in `text`, in order. Dates, ids (`f-12ab`, `art-..`), `Q2`, `1st` and (by default)
    bare four-digit years are not numbers for this purpose. With `skip_parameters`, neither are
    the analysis parameters and test statistics of `_PARAMETER_PATTERNS` ('95% CI', 'at the 5%
    level', 'alpha=0.05', 'p<0.05', 'F=137.4', 'top 10', 'last 6 months', 'at least 100 orders'):
    they are not claimed results."""
    masked = _mask(text, _ISO_DATE, _ID_TOKEN)
    if skip_parameters:
        masked = _mask(masked, *_PARAMETER_PATTERNS)
    out: list[ParsedNumber] = []
    for m in _NUMBER.finditer(masked):
        int_part = m.group("int")
        frac = m.group("frac")
        suf = (m.group("suf") or "").strip().lower()
        is_percent = suf in ("%", "percent")
        scale = 1.0 if is_percent else _SCALES.get(suf, 1.0)
        if m.group("exp"):  # scientific notation: 5.83e-10 is one number, not "5" and "10"
            scale *= 10.0 ** int(m.group("exp")[1:].replace("\u2212", "-"))
        elif m.group("pow"):  # "9.50\u00d710^-83", "3.2x10\u207b\u2078": the same, written out
            scale *= 10.0 ** _power(m.group("pow"))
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


# "p=1.43e-84", "p-value of 0.003", "p_adj \u2264 1.04e-32", "adjusted p < 1e-5": the number right
# after a p-value cue. A test output comes from a stats tool run on the artifact, not from a cell.
_P_CUE = re.compile(
    r"\b(?:p|pval|p[-_ ]?value|p[-_ ]?adj(?:usted)?|adjusted\s+p(?:[-_ ]?value)?)"
    r"\s*(?:(?:of|is|was|=|:|~|\u2248)\s*)?(?P<op><=|>=|<|>|\u2264|\u2265|=)?\s*$",
    re.IGNORECASE,
)
P_COLUMN = re.compile(
    r"(?:^|_)p(?:_?val(?:ue)?s?|_?adj\w*|_?holm|_?bonf\w*)?$|pvalue", re.IGNORECASE
)
UNDERFLOW_P = 1e-300  # below this a float p-value is stored as 0.0


def p_value_cue(text: str, num: ParsedNumber) -> str | None:
    """None when `num` is not a p-value; else its comparison: "=", "<" (an upper bound; also
    "\u2264") or ">" (a lower bound)."""
    m = _P_CUE.search(text[max(0, num.start - 32) : num.start])
    if m is None:
        return None
    op = m.group("op") or "="
    return "<" if op in ("<", "<=", "\u2264") else ">" if op in (">", ">=", "\u2265") else "="


def p_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in numeric_columns(df) if P_COLUMN.search(str(c))]


def p_value_backed(num: ParsedNumber, cue: str, df: pl.DataFrame) -> bool:
    """A claimed p-value that a p-value column of `df` backs: equal within rounding, below a
    claimed upper bound (`p < 1e-300` is backed by a p-value that underflowed to 0.0), or above a
    claimed lower bound."""
    claimed = abs(num.value)
    for col in p_columns(df):
        s = _as_float(df[col]).drop_nulls().drop_nans().abs()
        if s.len() == 0:
            continue
        if cue == "<" and bool((s <= claimed).any()):
            return True
        if cue == ">" and bool((s >= claimed).any()):
            return True
        if claimed <= UNDERFLOW_P and bool((s == 0.0).any()):
            return True
    return False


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


# -- derived values ---------------------------------------------------------------------------

MAX_DERIVE_CELLS = 120  # distinct numeric cells of one artifact tried as operands


@dataclass(frozen=True, slots=True)
class DerivedMatch:
    """A claimed number that is not a cell but follows from two cells of one artifact."""

    number: ParsedNumber
    op: str  # difference | sum | ratio | pct_change | share
    a: float
    b: float
    artifact_id: str | None = None

    def describe(self) -> str:
        sym = {
            "difference": f"{self.a:g} - {self.b:g}",
            "sum": f"{self.a:g} + {self.b:g}",
            "ratio": f"{self.a:g} / {self.b:g}",
            "pct_change": f"({self.a:g} - {self.b:g}) / {self.b:g} * 100",
            "share": f"{self.a:g} / ({self.a:g} + {self.b:g}) * 100",
        }[self.op]
        where = f" in {self.artifact_id}" if self.artifact_id else ""
        return f"{self.number.raw} derived ({self.op}: {sym}){where}"


def _cells(df: pl.DataFrame) -> list[float]:
    seen: dict[float, None] = {}
    for col in numeric_columns(df):
        for v in _as_float(df[col]).drop_nulls().drop_nans().head(MAX_DERIVE_CELLS).to_list():
            seen.setdefault(float(v), None)
            if len(seen) >= MAX_DERIVE_CELLS:
                return list(seen)
    return list(seen)


def derive_from_cells(
    num: ParsedNumber,
    df: pl.DataFrame,
    *,
    rel_tol: float = 0.005,
    artifact_id: str | None = None,
) -> DerivedMatch | None:
    """The first way `num` is the difference, sum, ratio, percentage change or share of two
    numbers present in `df`, within rounding (the number's own precision or `rel_tol`). The
    operands are cells of the same artifact; signs are ignored, like in `match_in_frame`."""
    cells = _cells(df)
    if len(cells) < 2:
        return None
    target = abs(num.value)
    tol = max(num.abs_tol, rel_tol * target)

    def hit(x: float) -> bool:
        return math.isfinite(x) and abs(abs(x) - target) <= tol

    pairs = [(a, b) for i, a in enumerate(cells) for b in cells[i + 1 :]]

    def additive() -> DerivedMatch | None:  # difference, sum (percentage points for a percent)
        for a, b in pairs:
            hi, lo = (a, b) if abs(a) >= abs(b) else (b, a)
            if hit(a - b):
                return DerivedMatch(num, "difference", hi, lo, artifact_id)
            if hit(a + b):
                return DerivedMatch(num, "sum", a, b, artifact_id)
        return None

    def relative() -> DerivedMatch | None:  # ratio, percentage change, share
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                if y == 0:
                    continue
                if num.is_percent:
                    if hit((x - y) / y * 100.0):
                        return DerivedMatch(num, "pct_change", x, y, artifact_id)
                    if x + y != 0 and hit(x / (x + y) * 100.0):
                        return DerivedMatch(num, "share", x, y, artifact_id)
                    if hit(x / y * 100.0) or hit(x / y):
                        return DerivedMatch(num, "ratio", x, y, artifact_id)
                elif hit(x / y):
                    return DerivedMatch(num, "ratio", x, y, artifact_id)
        return None

    # a percentage is more likely a relative figure than a difference of two cells
    order = (relative, additive) if num.is_percent else (additive, relative)
    return order[0]() or order[1]()
