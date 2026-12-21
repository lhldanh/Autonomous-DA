"""Time windows: what period the claim states vs what period the SQL filters on.

Windows are half-open `[start, end)`. Only simple, conjunctive predicates are understood
(`col >= 'd'`, `col < 'd'`, `BETWEEN`, `col = 'd'`, `year(col) = 2017`,
`EXTRACT(YEAR FROM col) = 2017`); anything else yields no window, and the check stays silent
rather than guessing.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.verification.models import Severity

NEG_INF = datetime.min
POS_INF = datetime.max
_DAY1 = timedelta(days=1)


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime  # exclusive
    # The claim named an explicit day range ("Jan 1-Jul 1, 2017"): whether its last day is
    # inside is ambiguous, so one day of slack is allowed on a comparison. Not part of equality.
    loose: bool = field(default=False, compare=False)

    def contains(self, other: Window) -> bool:
        return self.start <= other.start and other.end <= self.end

    def overlaps(self, other: Window) -> bool:
        return self.start < other.end and other.start < self.end

    def label(self) -> str:
        lo = "-inf" if self.start == NEG_INF else self.start.date().isoformat()
        hi = "+inf" if self.end == POS_INF else self.end.date().isoformat()
        return f"[{lo}, {hi})"


def _year(y: int) -> Window:
    return Window(datetime(y, 1, 1), datetime(y + 1, 1, 1))


def _month(y: int, m: int) -> Window:
    nxt = datetime(y + (m == 12), m % 12 + 1, 1)
    return Window(datetime(y, m, 1), nxt)


def _quarter(y: int, q: int) -> Window:
    start = datetime(y, 3 * q - 2, 1)
    end = datetime(y + (q == 4), (3 * q) % 12 + 1, 1)
    return Window(start, end)


_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_QUARTER_A = re.compile(r"\bQ([1-4])\s*(?:of\s+|,\s*)?((?:19|20)\d{2})\b", re.IGNORECASE)
_QUARTER_B = re.compile(r"\b((?:19|20)\d{2})\s*Q([1-4])\b", re.IGNORECASE)
_QUARTER_C = re.compile(
    r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter(?:\s+of)?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_EXCL_PREFIX = r"e(?:x(?:c(?:l(?:u(?:s(?:i(?:v(?:e)?)?)?)?)?)?)?)?"
_MONTH_YEAR = re.compile(
    rf"\b({_MON})\.?(?:\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?)?,?\s+((?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_SEP = r"(?P<sep>\s*[\u2013\u2014-]\s*|\s+(?:to|through|thru|until|till)\s+)"
_DAY = r"(?P<{n}>\d{{1,2}})(?:st|nd|rd|th)?"
# "Jan 1-Jul 1, 2017", "Jan 1, 2017 to Jul 1, 2017", "Dec 1 - Jan 1, 2018"
_MD_RANGE = re.compile(
    rf"\b(?P<m1>{_MON})\.?\s+{_DAY.format(n='d1')}(?:,?\s+(?P<y1>(?:19|20)\d{{2}}))?{_SEP}"
    rf"(?P<m2>{_MON})\.?\s+{_DAY.format(n='d2')},?\s+(?P<y2>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
# "Jan-Mar 2017", "Jan 2017 to Mar 2017", "through Jan 2018" (month granularity: to month end)
_M_RANGE = re.compile(
    rf"\b(?P<m1>{_MON})\.?(?:\s+(?P<y1>(?:19|20)\d{{2}}))?{_SEP}"
    rf"(?P<m2>{_MON})\.?,?\s+(?P<y2>(?:19|20)\d{{2}})\b(?!\s+\d{{1,2}}\b)",
    re.IGNORECASE,
)
_ISO_RANGE = re.compile(
    r"\b(?P<a>(?:19|20)\d{2}-\d{2}-\d{2})"
    r"(?P<sep>\s*[\u2013\u2014]\s*|\s+(?:to|through|thru|until|till)\s+)"
    rf"(?P<b>(?:19|20)\d{{2}}-\d{{2}}-\d{{2}})\b(?P<post>\s*\(\s*{_EXCL_PREFIX}(?:\)|\.{{3}}|$)|\s+exclusive\b)?",
    re.IGNORECASE,
)
# A day that ends the period without belonging to it: "< 2018-01-01", "before 2018-01-01",
# "2018-01-01 (exclusive)". Claims are clipped to a short length upstream, so a cut-off marker
# ("(e...", "(exclu...") counts too.
_ISO_DAY = re.compile(
    r"(?P<pre><\s*|\b(?:before|until|prior to)\s+)?"
    r"\b(?P<y>(?:19|20)\d{2})-(?P<m>\d{2})-(?P<d>\d{2})\b"
    rf"(?P<post>\s*\(\s*{_EXCL_PREFIX}(?:\)|\.{{3}}|$)|\s+exclusive\b)?",
    re.IGNORECASE,
)
_ISO_MONTH = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])\b(?!-)")
_YEAR = re.compile(r"(?<![\w$.,-])((?:19|20)\d{2})(?![\w%]|[.,]\d)")


def _plus(d: datetime, delta: timedelta) -> datetime:
    """`d + delta`, saturating at the datetime range ('<= 9999-12-31' is open-ended)."""
    try:
        return d + delta
    except OverflowError:
        return POS_INF if delta > timedelta(0) else NEG_INF


def _ordered(w: Window) -> Window:
    """A claimed range written backwards ('Dec 2018 to Dec 2017') names no usable window."""
    if w.end < w.start:
        raise ValueError("inverted window")
    return w


def _month_or_day(m: re.Match[str]) -> Window:
    """'July 2017' is the month; 'Jul 1, 2017' (explicit day) is that day only."""
    y, mon = int(m.group(3)), _MONTHS[m.group(1).lower().rstrip(".")]
    if m["d"]:
        d = datetime(y, mon, int(m["d"]))
        return Window(d, d + timedelta(days=1))
    return _month(y, mon)


def _inclusive(sep: str) -> bool:
    return sep.strip().lower() in {"through", "thru"}


def _md_range(m: re.Match[str]) -> Window:
    y2 = int(m["y2"])
    m1, m2 = _MONTHS[m["m1"].lower()], _MONTHS[m["m2"].lower()]
    y1 = int(m["y1"]) if m["y1"] else (y2 - 1 if (m1, int(m["d1"])) > (m2, int(m["d2"])) else y2)
    end = datetime(y2, m2, int(m["d2"]))
    start = datetime(y1, m1, int(m["d1"]))
    return _ordered(Window(start, _plus(end, timedelta(days=_inclusive(m["sep"]))), loose=True))


def _m_range(m: re.Match[str]) -> Window:
    y2 = int(m["y2"])
    m1, m2 = _MONTHS[m["m1"].lower()], _MONTHS[m["m2"].lower()]
    y1 = int(m["y1"]) if m["y1"] else (y2 - 1 if m1 > m2 else y2)
    return _ordered(Window(_month(y1, m1).start, _month(y2, m2).end))


def _iso_range(m: re.Match[str]) -> Window:
    a, b = (datetime.fromisoformat(m[k]) for k in ("a", "b"))
    exclusive = bool(m["post"]) or m["sep"].strip().lower() in {"until", "till"}
    end = b if exclusive or not _inclusive(m["sep"]) else _plus(b, _DAY1)
    return _ordered(Window(a, end, loose=True))


def claim_groups(text: str) -> list[Window]:
    """Distinct periods the claim names. A comparison of halves/years yields one window per
    period (a range like 'Jan 1-Jul 1, 2017' is ONE period), each to be checked on its own;
    day-level bounds of a single filter-like phrase ('>= d1 and < d2') stay one hull."""
    groups: list[Window] = []
    masked = text
    for pattern, build in ((_MD_RANGE, _md_range), (_ISO_RANGE, _iso_range), (_M_RANGE, _m_range)):
        for m in pattern.finditer(masked):
            try:
                groups.append(build(m))
            except ValueError:
                continue
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    rest = claim_periods(masked)
    if any(w.end - w.start <= timedelta(days=1) for w in rest):
        if (h := hull(rest)) is not None:
            groups.append(h)
    else:
        groups.extend(rest)
    return sorted(groups, key=lambda w: (w.start, w.end))


def claim_periods(text: str) -> list[Window]:
    """Periods the claim text names: quarters, months, ISO days/months, then bare years."""
    found: list[Window] = []
    masked = text

    def take(pattern: re.Pattern[str], build) -> None:
        nonlocal masked
        for m in pattern.finditer(masked):
            try:
                found.append(build(m))
            except ValueError:
                continue
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)

    take(_QUARTER_A, lambda m: _quarter(int(m.group(2)), int(m.group(1))))
    take(_QUARTER_B, lambda m: _quarter(int(m.group(1)), int(m.group(2))))
    take(_QUARTER_C, lambda m: _quarter(int(m.group(2)), _ORD[m.group(1).lower()]))
    take(_MONTH_YEAR, _month_or_day)
    # An exclusive bound ends the period but is not part of it: it contributes the empty window
    # [d, d), so the hull still reaches it without covering a day too many.
    take(
        _ISO_DAY,
        lambda m: Window(
            (d := datetime(int(m["y"]), int(m["m"]), int(m["d"]))),
            d if m["pre"] or m["post"] else d + timedelta(days=1),
        ),
    )
    take(_ISO_MONTH, lambda m: _month(int(m.group(1)), int(m.group(2))))
    take(_YEAR, lambda m: _year(int(m.group(1))))
    return found


def hull(windows: list[Window]) -> Window | None:
    if not windows:
        return None
    return Window(min(w.start for w in windows), max(w.end for w in windows))


# ---------------------------------------------------------------------------------- SQL side


def _lit_str(node: exp.Expr) -> str | None:
    while isinstance(node, exp.Cast | exp.TryCast | exp.TsOrDsToDate | exp.Date | exp.Paren):
        node = node.this
    if isinstance(node, exp.Literal) and node.is_string:
        return node.this
    return None


def _parse_dt(s: str) -> tuple[datetime, bool] | None:
    """(datetime, date_only)."""
    s = s.strip()
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        return None
    return d, bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s))


def _col_key(node: exp.Expr) -> str | None:
    while isinstance(node, exp.Cast | exp.TryCast | exp.Paren):
        node = node.this
    return node.sql().lower() if isinstance(node, exp.Column) else None


def _year_target(node: exp.Expr) -> str | None:
    if isinstance(node, exp.Year):
        return _col_key(node.this)
    if isinstance(node, exp.Extract) and node.this.name.upper() == "YEAR":
        return _col_key(node.expression)
    return None


def _bound(node: exp.Expr, op: type[exp.Expr], col_left: bool):
    """(column, lower, upper) contributed by one comparison, or None."""
    col_side, val_side = (node.this, node.expression) if col_left else (node.expression, node.this)
    ycol = _year_target(col_side)
    if ycol is not None:
        if isinstance(val_side, exp.Literal) and not val_side.is_string and op is exp.EQ:
            y = int(float(val_side.this))
            return ycol, _year(y).start, _year(y).end
        return None
    col = _col_key(col_side)
    s = _lit_str(val_side)
    if col is None or s is None:
        return None
    parsed = _parse_dt(s)
    if parsed is None:
        return None
    d, date_only = parsed
    one = timedelta(days=1) if date_only else timedelta(microseconds=1)
    # Normalise to "col <op> d" regardless of which side the column was on.
    if not col_left:
        op = {exp.GT: exp.LT, exp.GTE: exp.LTE, exp.LT: exp.GT, exp.LTE: exp.GTE}.get(op, op)
    if op is exp.GTE:
        return col, d, POS_INF
    if op is exp.GT:
        return col, _plus(d, one), POS_INF
    if op is exp.LT:
        return col, NEG_INF, d
    if op is exp.LTE:
        return col, NEG_INF, _plus(d, one)
    if op is exp.EQ:
        return col, d, _plus(d, one)
    return None


_CMP = (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ)


def _scope_id(node: exp.Expr) -> int:
    """What a predicate is intersected with: its SELECT, or, under an OR, its own branch of the
    outermost OR ("(ts in Jan-Apr 2017) OR (ts in Jan-Apr 2018)" is a union, not an empty AND)."""
    cur, branch, parent = node, None, node.parent
    while parent is not None and not isinstance(parent, exp.Select):
        if isinstance(parent, exp.Or):
            branch = cur
        cur, parent = parent, parent.parent
    return id(branch if branch is not None else parent)


def _in_case(node: exp.Expr) -> bool:
    parent = node.parent
    while parent is not None and not isinstance(parent, exp.Select):
        if isinstance(parent, exp.Case | exp.If):
            return True
        parent = parent.parent
    return False


_PERIOD_FUNCS = (
    exp.DateTrunc,
    exp.TimestampTrunc,
    exp.Extract,
    exp.Year,
    exp.Month,
    exp.TimeToStr,
)


def sql_split_columns(sql: str, dialect: str | None = None) -> set[str]:
    """Columns the SQL uses to split rows into periods (CASE WHEN date < ..., GROUP BY
    date_trunc/EXTRACT(date)): they define periods, they do not restrict the window."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return set()
    cols: set[str] = set()
    for node in tree.find_all(*_CMP, exp.Between):
        if _in_case(node):
            for c in node.find_all(exp.Column):
                cols.add(c.sql().lower())
    for grp in tree.find_all(exp.Group):
        for fn in grp.find_all(*_PERIOD_FUNCS):
            for c in fn.find_all(exp.Column):
                cols.add(c.sql().lower())
    return cols


def sql_windows(sql: str, dialect: str | None = None) -> dict[str, Window]:
    """Per-column time window of the statement.

    Predicates of one SELECT intersect (``ts >= a AND ts < b``). A statement with several SELECTs
    (CTEs for 2017 and for 2018, a UNION) restricts the same column in each of them, and their
    intersection would be empty, so the windows of different SELECTs are combined by hull.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return {}
    scoped: dict[tuple[int, str], tuple[datetime, datetime]] = {}

    def add(node: exp.Expr, col: str, lo: datetime, hi: datetime) -> None:
        if _in_case(node):  # a CASE branch labels rows, it does not restrict them
            return
        key = (_scope_id(node), col)
        cur_lo, cur_hi = scoped.get(key, (NEG_INF, POS_INF))
        scoped[key] = (max(cur_lo, lo), min(cur_hi, hi))

    for node in tree.find_all(*_CMP):
        for col_left in (True, False):
            b = _bound(node, type(node), col_left)
            if b is not None:
                add(node, *b)
                break
    for node in tree.find_all(exp.Between):
        col = _col_key(node.this)
        lo_s, hi_s = _lit_str(node.args["low"]), _lit_str(node.args["high"])
        lo_p = _parse_dt(lo_s) if lo_s else None
        hi_p = _parse_dt(hi_s) if hi_s else None
        if col and lo_p and hi_p:
            hi = _plus(hi_p[0], timedelta(days=1) if hi_p[1] else timedelta(microseconds=1))
            add(node, col, lo_p[0], hi)
    bounds: dict[str, tuple[datetime, datetime]] = {}
    for (_, col), (lo, hi) in scoped.items():
        if col in bounds:
            cur_lo, cur_hi = bounds[col]
            bounds[col] = (min(cur_lo, lo), max(cur_hi, hi))
        else:
            bounds[col] = (lo, hi)
    return {c: Window(lo, hi) for c, (lo, hi) in bounds.items() if (lo, hi) != (NEG_INF, POS_INF)}


def _slack(w: Window) -> Window:
    """One day of slack on each finite edge: 'Jan 1-Jul 1' may or may not include Jul 1."""
    return Window(
        w.start if w.start == NEG_INF else _plus(w.start, -_DAY1),
        w.end if w.end == POS_INF else _plus(w.end, _DAY1),
    )


def _near(win: Window, claim: Window) -> bool:
    return win == claim or (
        claim.loose and _slack(win).contains(claim) and _slack(claim).contains(win)
    )


def compare_windows(
    claim: Window, sql: dict[str, Window], periods: list[Window] | None = None
) -> tuple[Severity, str]:
    """Judge the SQL window (the best-overlapping column) against the claimed period."""
    periods = periods or [claim]
    col, win = max(
        sql.items(),
        key=lambda kv: (
            kv[1].overlaps(claim),
            min(kv[1].end, claim.end) - max(kv[1].start, claim.start)
            if kv[1].overlaps(claim)
            else timedelta(0),
        ),
    )
    if not win.overlaps(claim):
        return Severity.FAIL, (
            f"claim period {claim.label()} does not overlap the SQL filter on {col} {win.label()}"
        )
    if _near(win, claim):
        return Severity.INFO, f"SQL filter on {col} matches the claimed period {claim.label()}"
    if (_slack(win) if claim.loose else win).contains(claim):
        if len(periods) > 1:
            return Severity.INFO, (
                f"SQL filter on {col} {win.label()} covers the claimed period {claim.label()}"
            )
        return Severity.WARN, (
            f"SQL filter on {col} {win.label()} is wider than the claimed period "
            f"{claim.label()}; fine only if the result is split by period"
        )
    return Severity.FAIL, (
        f"SQL filter on {col} {win.label()} does not cover the claimed period {claim.label()}"
    )
