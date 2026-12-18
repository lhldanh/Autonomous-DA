"""The figures the synthesizer sees for one evidence artifact, computed only from the artifact.

A small table is given whole (marked `complete`): every row as a compact CSV block. A larger one
is given as a deterministic digest (marked `partial`): row count, min/max/mean of the numeric
columns, the top and bottom rows by the first numeric column and distinct counts of the text
columns. A time-ordered series additionally gets a `trend` line (first/last value, change,
peak/trough label, month-over-month sign sequence) so the answer can state a change without doing
arithmetic. Every number printed here is one the grounding check accepts.
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import polars as pl

MAX_TABLE_ROWS = 60
MAX_TABLE_COLS = 12
MAX_TABLE_CHARS = 3_000
MAX_CELL_CHARS = 24
TOP_ROWS = 10
BOTTOM_ROWS = 5
DIGEST_COLS = 6
TREND_COLS = 3
MAX_SIGNS = 36
_TIME_LABEL = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?(?:[ T].*)?$")


@dataclass(frozen=True)
class ArtifactFigures:
    text: str
    complete: bool
    numbers: tuple[float, ...] = ()


def _is_num(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) or isinstance(v, Decimal)


def _fmt(v: Any) -> str:
    """A cell as plain text, numbers without thousands separators (CSV-safe, exact)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, Decimal):
        v = float(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return str(v)
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.2f}" if abs(v) >= 1 else f"{v:.4f}"
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat(sep=" ")[:19] if isinstance(v, dt.datetime) else v.isoformat()
    text = " ".join(str(v).replace(",", ";").split())
    return text if len(text) <= MAX_CELL_CHARS else text[: MAX_CELL_CHARS - 3] + "..."


def _csv(columns: list[str], rows: list[list[Any]]) -> str:
    head = ",".join(_fmt(c) for c in columns)
    return "\n".join([head, *(",".join(_fmt(v) for v in r) for r in rows)])


def _numeric_cols(df: pl.DataFrame) -> list[str]:
    return [c for c, t in df.schema.items() if t.is_numeric()]


def _num_values(df: pl.DataFrame, limit: int) -> list[float]:
    out: list[float] = []
    for col in _numeric_cols(df):
        out += [float(v) for v in df[col].drop_nulls().to_list() if _is_num(v)]
        if len(out) >= limit:
            break
    return out[:limit]


def _time_ordered(df: pl.DataFrame) -> str | None:
    """The first column when it is a time label sorted ascending (and not constant)."""
    if df.width < 2 or df.height < 3:
        return None
    col = df.columns[0]
    s = df[col]
    if s.null_count():
        return None
    if s.dtype in (pl.Date, pl.Datetime):
        vals: list[Any] = s.to_list()
    elif s.dtype == pl.String and all(_TIME_LABEL.match(str(v)) for v in s.to_list()):
        vals = [str(v) for v in s.to_list()]
    else:
        return None
    ok = all(a <= b for a, b in itertools.pairwise(vals)) and vals[0] != vals[-1]
    return col if ok else None


def _label(v: Any) -> str:
    return _fmt(v)


def trend_lines(df: pl.DataFrame) -> list[str]:
    """`trend` lines for a time-ordered series, from the artifact only."""
    tcol = _time_ordered(df)
    if tcol is None:
        return []
    out: list[str] = []
    labels = [_label(v) for v in df[tcol].to_list()]
    for col in [c for c in _numeric_cols(df) if c != tcol][:TREND_COLS]:
        vals = [None if v is None else float(v) for v in df[col].to_list()]
        pts = [(lab, v) for lab, v in zip(labels, vals, strict=True) if v is not None]
        if len(pts) < 3:
            continue
        (l0, v0), (l1, v1) = pts[0], pts[-1]
        peak = max(pts, key=lambda p: p[1])
        low = min(pts, key=lambda p: p[1])
        signs = "".join(
            "+" if b > a else "-" if b < a else "=" for (_, a), (_, b) in itertools.pairwise(pts)
        )
        if len(signs) > MAX_SIGNS:
            signs = signs[:MAX_SIGNS] + "..."
        change = f"{(v1 - v0) / abs(v0) * 100:+.1f}%" if v0 else "n/a"
        out.append(
            f"trend {_fmt(col)}: first {l0}={_fmt(v0)}, last {l1}={_fmt(v1)}, change first-to-last "
            f"{change}, peak {peak[0]}={_fmt(peak[1])}, trough {low[0]}={_fmt(low[1])}, "
            f"step signs (each period vs the previous) {signs}"
        )
    return out


def _digest(df: pl.DataFrame, row_count: int, columns: list[str]) -> list[str]:
    lines = [f"rows: {row_count}; columns: {', '.join(_fmt(c) for c in columns[:MAX_TABLE_COLS])}"]
    nums = _numeric_cols(df)
    for c in nums[:DIGEST_COLS]:
        s = df[c].drop_nulls().cast(pl.Float64)
        if s.len():
            lines.append(
                f"{_fmt(c)}: min {_fmt(s.min())}, max {_fmt(s.max())}, mean {_fmt(s.mean())}"
            )
    texty = [c for c in df.columns if c not in nums]
    distinct = [f"{_fmt(c)}={df[c].n_unique()}" for c in texty[:DIGEST_COLS]]
    if distinct:
        lines.append("distinct values: " + ", ".join(distinct))
    if nums:
        key = nums[0]
        shown = [c for c in df.columns][:MAX_TABLE_COLS]
        ranked = df.select(shown).drop_nulls(key).sort(key, descending=True)
        top = ranked.head(TOP_ROWS)
        lines.append(
            f"top {top.height} rows by {_fmt(key)}:\n" + _csv(shown, [list(r) for r in top.rows()])
        )
        if ranked.height > TOP_ROWS:
            tail = ranked.tail(min(BOTTOM_ROWS, ranked.height - TOP_ROWS))
            lines.append(
                f"bottom {tail.height} rows by {_fmt(key)}:\n"
                + _csv(shown, [list(r) for r in tail.reverse().rows()])
            )
    return lines


def artifact_figures(
    aid: str, df: pl.DataFrame, row_count: int, *, truncated: bool = False
) -> ArtifactFigures:
    """Figures of one artifact (`df` its whole stored table)."""
    columns = list(df.columns)
    if row_count == 0 or df.height == 0:
        return ArtifactFigures(f"{aid}: no rows", True)
    small = df.height <= MAX_TABLE_ROWS and df.width <= MAX_TABLE_COLS
    rows = [list(r) for r in df.rows()]
    body = _csv(columns, rows) if small else ""
    if small and len(body) <= MAX_TABLE_CHARS and not truncated and df.height == row_count:
        text = f"{aid}: complete table, all {row_count} rows:\n{body}"
        numbers = tuple(_num_values(df, 1_000))
        complete = True
    else:
        why = "rows cut by the row cap" if truncated else "digest only, not the whole table"
        parts = _digest(df, row_count, columns)
        text = f"{aid}: PARTIAL ({why}); the figures below do not cover every row:\n" + "\n".join(
            parts
        )
        numbers = tuple(_num_values(df, 300))
        complete = False
    trend = trend_lines(df)
    if trend:
        text += "\n" + "\n".join(trend)
    return ArtifactFigures(text, complete, (float(row_count), *numbers))
