"""Additional L1 checks found by the fault-injection suite (ADA-127, docs/verification-gaps.md).

Each closes a gap the injected faults exposed with a cheap deterministic test, and none changes
an existing check: they are appended to the default list (`ALL_CHECKS`) and run beside it.

- `limit_truncation`: the SQL's LIMIT n produced exactly n rows and the claim counts/totals them.
- `ratio_bounds`: a claimed share/rate is above 100%, or a share/rate column holds a value > 100.
- `near_miss_number`: a claimed figure (>= 100) is within 15% of an artifact cell yet matches none.
- `direction_consistency`: "rose/fell X%" beside a signed change column of the opposite sign.
- `distinct_claim`: the claim says "unique/distinct" but the SQL has COUNT without any DISTINCT.
- `duplicate_rows`: a row-level artifact repeats rows and keys and the claim counts its rows
  (no join needed).

Every check follows the L1 severity policy: FAIL = the evidence cannot support the claim as
written; WARN = it might not. All of them stay silent (INFO) when they cannot tell.
"""

from __future__ import annotations

import re

import polars as pl
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.verification.checks import (
    DEFAULT_CHECKS,
    Check,
    CheckContext,
    _key_duplicates,
    _parse,
)
from dataworker.verification.models import CheckResult, Severity
from dataworker.verification.numbers import ParsedNumber, numeric_columns

CHECK_LIMIT = "limit_truncation"
CHECK_RATIO = "ratio_bounds"
CHECK_NEAR_MISS = "near_miss_number"
CHECK_DIRECTION = "direction_consistency"
CHECK_DISTINCT = "distinct_claim"
CHECK_DUPLICATES = "duplicate_rows"

# ------------------------------------------------------------------------------ LIMIT vs rows

_SUBSET_WORDS = re.compile(
    r"\b(top|first|sample|example|preview|highest|lowest|best|worst|largest|smallest|latest|"
    r"earliest|most|least|leading|bottom)\b",
    re.IGNORECASE,
)
_COUNT_WORDS = re.compile(
    r"\b(total|sum|overall|all|every|average|mean|median|share|count|number of|how many)\b",
    re.IGNORECASE,
)


def _limit_of(sql: str | None, dialect: str | None) -> int | None:
    tree = _parse(sql, dialect)
    if tree is None:
        return None
    limit = tree.args.get("limit")
    if limit is None:
        return None
    lit = limit.args.get("expression")
    if isinstance(lit, exp.Literal) and not lit.is_string:
        try:
            return int(lit.name)
        except ValueError:
            return None
    return None


def check_limit_truncation(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for art in ctx.artifacts:
        n = _limit_of(art.sql, art.dialect)
        if n is None or n <= 1 or art.table.height != n:
            continue
        counted = any(abs(x.value) == n for x in ctx.numbers)
        subset = bool(_SUBSET_WORDS.search(ctx.claim))
        if (counted or _COUNT_WORDS.search(ctx.claim)) and not subset:
            out.append(
                CheckResult(
                    name=CHECK_LIMIT,
                    severity=Severity.FAIL,
                    message=(
                        f"{art.artifact_id} returned exactly LIMIT {n} rows, so the result is "
                        "probably cut off, but the claim counts or totals it"
                    ),
                    evidence_refs=[art.artifact_id],
                )
            )
        elif not subset:
            out.append(
                CheckResult(
                    name=CHECK_LIMIT,
                    severity=Severity.WARN,
                    message=f"{art.artifact_id} hit its LIMIT {n}: rows beyond it were not read",
                    evidence_refs=[art.artifact_id],
                )
            )
    return out or [ctx.result(CHECK_LIMIT, Severity.INFO, "no LIMIT cut off the result")]


# ------------------------------------------------------------------------------ ratio bounds

_SHARE_WORDS = re.compile(
    r"(\bshare\b|\brate\b|\bproportion\b|\bfraction\b|\bpercent(?:age)? of\b|%\s+of\b|"
    r"\bconversion\b|\bratio of\b)",
    re.IGNORECASE,
)
_GROWTH_WORDS = re.compile(
    r"\b(grew|grow|growth|rose|rise|increase[ds]?|up|higher|more|change[ds]?|jump(?:ed)?|"
    r"surge[ds]?|fell|drop(?:ped)?|decline[ds]?|lower|less|times|vs|versus|compared|margin|"
    r"roi|return)\b",
    re.IGNORECASE,
)
_BOUNDED_COL = re.compile(r"(share|rate|proportion|fraction)", re.IGNORECASE)
_UNBOUNDED_COL = re.compile(r"(growth|change|delta|diff|per_|_per|avg|mean|ratio)", re.IGNORECASE)
# A column that only mentions a rate ("min_rate_orders": the orders needed to rate a seller) but is
# a count or a threshold is not itself a share.
_COUNT_COL = re.compile(
    r"((_|^)(orders|count|cnt|n|customers|sellers|items|total|threshold)$|^(min|max|n|num)_)",
    re.IGNORECASE,
)


def check_ratio_bounds(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    if _SHARE_WORDS.search(ctx.claim) and not _GROWTH_WORDS.search(ctx.claim):
        for num in ctx.numbers:
            if num.is_percent and abs(num.value) > 100.0 + 1e-9:
                out.append(
                    ctx.result(
                        CHECK_RATIO,
                        Severity.FAIL,
                        f"claimed share/rate {num.raw} is above 100%: the denominator is "
                        "probably not a superset of the numerator",
                    )
                )
    for art in ctx.artifacts:
        for col in numeric_columns(art.table):
            if not _BOUNDED_COL.search(col) or _UNBOUNDED_COL.search(col) or _COUNT_COL.search(col):
                continue
            s = art.table[col].cast(pl.Float64, strict=False).drop_nulls().drop_nans()
            if s.len() and float(s.max()) > 100.0 + 1e-9:  # type: ignore[arg-type]
                out.append(
                    CheckResult(
                        name=CHECK_RATIO,
                        severity=Severity.FAIL,
                        message=(
                            f"share/rate column {col!r} in {art.artifact_id} reaches "
                            f"{float(s.max()):g}, above 100%"  # type: ignore[arg-type]
                        ),
                        evidence_refs=[art.artifact_id],
                    )
                )
    return out or [ctx.result(CHECK_RATIO, Severity.INFO, "claimed shares and rates are bounded")]


# ------------------------------------------------------------------- claim vs. cell near miss

NEAR_MISS_REL = 0.15
NEAR_MISS_MIN = 100.0


def _is_entity_count(value: float, ctx: CheckContext) -> bool:
    """The claimed figure equals an artifact's row count or a column's distinct count."""
    target = abs(value)
    if target != int(target):
        return False
    for art in ctx.artifacts:
        df = art.table
        if df.height == target:
            return True
        for col in df.columns:
            try:
                if df[col].n_unique() == target:
                    return True
            except Exception:  # an unhashable column type has no distinct count
                continue
    return False


def check_near_miss(ctx: CheckContext) -> list[CheckResult]:
    """A figure that matches no cell but sits close to one that no other number accounts for:
    the signature of a nudged or misquoted value rather than a derived one."""
    matched_numbers = {id(m.number) for m in ctx.matches} | {id(d.number) for d in ctx.derived}
    used_cells = {
        (m.artifact_id, m.column, round(abs(m.number.value), 6))
        for m in ctx.matches
        if m.column is not None
    }
    out: list[CheckResult] = []
    for num in ctx.numbers:
        if id(num) in matched_numbers or num.is_percent or abs(num.value) < NEAR_MISS_MIN:
            continue
        if _is_entity_count(num.value, ctx):
            continue  # "429 sellers" is the row count (or distinct keys) of the artifact
        best: tuple[float, str, float, str] | None = None
        for art in ctx.artifacts:
            for col in numeric_columns(art.table):
                for cell in art.table[col].cast(pl.Float64, strict=False).drop_nulls().to_list():
                    c = abs(float(cell))
                    if c == 0 or (art.artifact_id, col, round(c, 6)) in used_cells:
                        continue
                    gap = abs(abs(num.value) - c) / c
                    if 0 < gap <= NEAR_MISS_REL and (best is None or gap < best[0]):
                        best = (gap, col, c, art.artifact_id)
        if best is not None:
            gap, col, cell_value, aid = best
            out.append(
                CheckResult(
                    name=CHECK_NEAR_MISS,
                    severity=Severity.FAIL,
                    message=(
                        f"claimed {num.raw} is {gap:.1%} away from {cell_value:g} in "
                        f"{col!r} but matches no cell: altered or misquoted figure"
                    ),
                    evidence_refs=[aid],
                )
            )
    return out or [ctx.result(CHECK_NEAR_MISS, Severity.INFO, "no figure sits near a cell")]


# --------------------------------------------------------------------------------- direction

_UP = re.compile(
    r"\b(rose|risen|rise[sn]?|grew|grown|grow[s]?|increase[ds]?|climbed|jumped|surged|"
    r"gained|up|higher|improved)\b",
    re.IGNORECASE,
)
_DOWN = re.compile(
    r"\b(fell|fallen|falls?|dropped|declined?|decrease[ds]?|shrank|shrunk|plunged|lost|down|"
    r"lower|worsened|dipped)\b",
    re.IGNORECASE,
)
_SIGNED_COL = re.compile(r"(growth|change|delta|diff|variance|net|pct_chg)", re.IGNORECASE)
_LOOKBACK = 24


def _direction_before(text: str, num: ParsedNumber) -> int:
    """+1 for an up word, -1 for a down word right before the number (0 if none/both)."""
    window = text[max(0, num.start - _LOOKBACK) : num.start]
    up = bool(_UP.search(window))
    down = bool(_DOWN.search(window))
    return 1 if up and not down else -1 if down and not up else 0


def check_direction(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for num in ctx.numbers:
        if num.value < 0:
            continue
        direction = _direction_before(ctx.claim, num)
        if direction == 0:
            continue
        signs: list[int] = []
        refs: list[str] = []
        tol = max(num.abs_tol, 0.005 * num.value)
        for art in ctx.artifacts:
            for col in numeric_columns(art.table):
                if not _SIGNED_COL.search(col):
                    continue
                for cell in art.table[col].cast(pl.Float64, strict=False).drop_nulls().to_list():
                    for cand in (cell, cell * 100.0) if num.is_percent else (cell,):
                        if cand != 0 and abs(abs(cand) - num.value) <= tol:
                            signs.append(1 if cand > 0 else -1)
                            refs.append(art.artifact_id)
        if signs and all(s != direction for s in signs):
            word = "up" if direction > 0 else "down"
            out.append(
                CheckResult(
                    name=CHECK_DIRECTION,
                    severity=Severity.FAIL,
                    message=(
                        f"claim says {num.raw} went {word}, but the matching signed column "
                        f"holds {'a negative' if direction > 0 else 'a positive'} value"
                    ),
                    evidence_refs=sorted(set(refs)),
                )
            )
    return out or [ctx.result(CHECK_DIRECTION, Severity.INFO, "claimed directions agree")]


# ----------------------------------------------------------------------------------- distinct

_UNIQUE_WORDS = re.compile(r"\b(unique|distinct|different|individual)\b", re.IGNORECASE)


def _counts_without_distinct(sql: str | None, dialect: str | None) -> bool:
    if not sql:
        return False
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return False
    if tree.find(exp.Count) is None:
        return False
    if tree.find(exp.Distinct) is not None:  # COUNT(DISTINCT x) or SELECT DISTINCT
        return False
    return tree.find(exp.Group) is None  # GROUP BY de-duplicates the grouped keys


def check_distinct_claim(ctx: CheckContext) -> list[CheckResult]:
    if not _UNIQUE_WORDS.search(ctx.claim):
        return [ctx.result(CHECK_DISTINCT, Severity.INFO, "claim does not ask for unique counts")]
    out = [
        CheckResult(
            name=CHECK_DISTINCT,
            severity=Severity.FAIL,
            message=(
                f"claim counts unique/distinct entities but the SQL of {a.artifact_id} counts "
                "without DISTINCT"
            ),
            evidence_refs=[a.artifact_id],
        )
        for a in ctx.artifacts
        if _counts_without_distinct(a.sql, a.dialect)
    ]
    return out or [ctx.result(CHECK_DISTINCT, Severity.INFO, "unique counts use DISTINCT")]


# -------------------------------------------------------------------------------- duplicates


def check_duplicate_rows(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for art in ctx.artifacts:
        df = art.table
        if df.height < 2:
            continue
        exact = int(df.is_duplicated().sum())
        key = _key_duplicates(df)
        if key is None:
            continue  # no repeated id: repeated category rows are not entity duplication

        tree = _parse(art.sql, art.dialect)
        if tree is not None and tree.find(exp.Join) is not None and exact == 0:
            continue  # joined, repeated key but rows differ: `fan_out` already judges this
        counted = any(abs(x.value) == df.height for x in ctx.numbers)
        if exact and counted:
            col, _ = key
            out.append(
                CheckResult(
                    name=CHECK_DUPLICATES,
                    severity=Severity.FAIL,
                    message=(
                        f"{exact} duplicated rows in {art.artifact_id} ({col!r} repeats) and the "
                        f"claim counts its {df.height} rows: entities are double counted"
                    ),
                    evidence_refs=[art.artifact_id],
                )
            )
        elif exact:
            out.append(
                CheckResult(
                    name=CHECK_DUPLICATES,
                    severity=Severity.WARN,
                    message=f"{exact} fully duplicated rows in {art.artifact_id}",
                    evidence_refs=[art.artifact_id],
                )
            )
    return out or [ctx.result(CHECK_DUPLICATES, Severity.INFO, "no duplicated rows")]


NEW_CHECKS: tuple[tuple[str, Check], ...] = (
    (CHECK_LIMIT, check_limit_truncation),
    (CHECK_RATIO, check_ratio_bounds),
    (CHECK_NEAR_MISS, check_near_miss),
    (CHECK_DIRECTION, check_direction),
    (CHECK_DISTINCT, check_distinct_claim),
    (CHECK_DUPLICATES, check_duplicate_rows),
)
ALL_CHECKS: tuple[tuple[str, Check], ...] = (*DEFAULT_CHECKS, *NEW_CHECKS)
