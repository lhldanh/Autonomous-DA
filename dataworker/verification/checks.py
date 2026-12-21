"""Deterministic (L1) checks. Each takes a `CheckContext` and returns `CheckResult`s.

A check that finds nothing wrong returns one INFO result, so the report shows what was looked at.
Severity policy: FAIL means the evidence cannot support the claim as written; WARN means it
might not (a heuristic fired, or something could not be established).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, cast

import polars as pl
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.verification.models import (
    CheckConfig,
    CheckResult,
    EvidenceArtifact,
    Severity,
)
from dataworker.verification.numbers import (
    CellMatch,
    DerivedMatch,
    MatchKind,
    ParsedNumber,
    derive_from_cells,
    extract_numbers,
    match_in_frame,
    numeric_columns,
    p_columns,
    p_value_backed,
    p_value_cue,
)
from dataworker.verification.timewindow import (
    claim_groups,
    compare_windows,
    hull,
    sql_split_columns,
    sql_windows,
)

CHECK_ROW_COUNT = "row_count"
CHECK_NULLS = "null_rate"
CHECK_FAN_OUT = "fan_out"
CHECK_NUMERIC = "numeric_sanity"
CHECK_CLAIM_NUMBER = "claim_number"
CHECK_UNITS = "units"
CHECK_TIME_WINDOW = "time_window"
CHECK_ERROR = "check_error"


@dataclass(frozen=True)
class CheckContext:
    claim: str
    artifacts: tuple[EvidenceArtifact, ...]
    config: CheckConfig

    @property
    def refs(self) -> list[str]:
        return [a.artifact_id for a in self.artifacts]

    @cached_property
    def numbers(self) -> list[ParsedNumber]:
        return extract_numbers(self.claim, skip_parameters=True)

    @cached_property
    def matches(self) -> list[CellMatch]:
        """Every (claim number, artifact column/row-count) pairing found within tolerance."""
        out: list[CellMatch] = []
        for num in self.numbers:
            cue = p_value_cue(self.claim, num)
            for art in self.artifacts:
                if cue is not None and p_value_backed(num, cue, art.table):
                    out.append(CellMatch(num, MatchKind.DIRECT, None, art.artifact_id))
                for col, kind in match_in_frame(
                    num,
                    art.table,
                    rel_tol=self.config.number_rel_tol,
                    abs_tol=self.config.number_abs_tol,
                ):
                    out.append(CellMatch(num, kind, col, art.artifact_id))
                if art.table.height > 1 and float(art.table.height) == abs(num.value):
                    out.append(CellMatch(num, MatchKind.ROW_COUNT, None, art.artifact_id))
        return out

    @cached_property
    def derived(self) -> list[DerivedMatch]:
        """Claimed numbers that are no cell but the difference, sum, ratio, percentage change or
        share of two cells of one artifact (a figure the model computed)."""
        matched = {id(m.number) for m in self.matches}
        out: list[DerivedMatch] = []
        for num in self.numbers:
            if id(num) in matched:
                continue
            for art in self.artifacts:
                d = derive_from_cells(
                    num,
                    art.table,
                    rel_tol=self.config.number_rel_tol,
                    artifact_id=art.artifact_id,
                )
                if d is not None:
                    out.append(d)
                    break
        return out

    def result(self, name: str, severity: Severity, message: str) -> CheckResult:
        return CheckResult(
            name=name, severity=severity, message=message[:500], evidence_refs=self.refs
        )


Check = Callable[[CheckContext], list[CheckResult]]


def _parse(sql: str | None, dialect: str | None) -> exp.Expr | None:
    if not sql:
        return None
    try:
        return sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return None


# ------------------------------------------------------------------------------- row counts

_TOTAL_WORDS = re.compile(
    r"\b(total|sum|overall|all|every|average|mean|median|share|count|number of|how many)\b",
    re.IGNORECASE,
)
_MANY_WORDS = re.compile(
    r"\b(each|per|across|monthly|weekly|quarterly|yearly|daily|trend|breakdown|distribution|"
    r"ranking|ranked|compare[ds]?|comparison)\b",
    re.IGNORECASE,
)
_TOP_N = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)


def _expects_many(claim: str) -> bool:
    top = _TOP_N.search(claim)
    if top and int(top.group(1)) > 1:
        return True
    return bool(_MANY_WORDS.search(claim))


def check_row_count(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for art in ctx.artifacts:
        n = art.table.height
        ref = f"artifact {art.artifact_id}"
        if n == 0:
            out.append(
                CheckResult(
                    name=CHECK_ROW_COUNT,
                    severity=Severity.FAIL,
                    message=f"{ref} is empty: nothing supports the claim",
                    evidence_refs=[art.artifact_id],
                )
            )
            continue
        if art.truncated:
            sev = Severity.FAIL if _TOTAL_WORDS.search(ctx.claim) else Severity.WARN
            cap = f" (cap {art.row_cap})" if art.row_cap else ""
            out.append(
                CheckResult(
                    name=CHECK_ROW_COUNT,
                    severity=sev,
                    message=f"{ref} was truncated at {n} rows{cap}; totals/rankings may be partial",
                    evidence_refs=[art.artifact_id],
                )
            )
            continue
        if n == 1 and _expects_many(ctx.claim):
            out.append(
                CheckResult(
                    name=CHECK_ROW_COUNT,
                    severity=Severity.WARN,
                    message=f"{ref} has a single row but the claim reads like a multi-row result",
                    evidence_refs=[art.artifact_id],
                )
            )
    return out or [ctx.result(CHECK_ROW_COUNT, Severity.INFO, "row counts look plausible")]


# ---------------------------------------------------------------------------------- nulls


def check_nulls(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for art in ctx.artifacts:
        df = art.table
        if df.height == 0:
            continue
        for col, dtype in df.schema.items():
            nulls = df[col].null_count()
            if nulls == df.height:
                numeric_like = dtype.is_numeric() or dtype == pl.Null
                out.append(
                    CheckResult(
                        name=CHECK_NULLS,
                        severity=Severity.FAIL if numeric_like else Severity.WARN,
                        message=f"column {col!r} in {art.artifact_id} is entirely NULL",
                        evidence_refs=[art.artifact_id],
                    )
                )
            elif nulls / df.height > ctx.config.null_rate_warn:
                out.append(
                    CheckResult(
                        name=CHECK_NULLS,
                        severity=Severity.WARN,
                        message=(
                            f"column {col!r} in {art.artifact_id} is {nulls / df.height:.0%} NULL"
                        ),
                        evidence_refs=[art.artifact_id],
                    )
                )
    return out or [ctx.result(CHECK_NULLS, Severity.INFO, "no all-null or mostly-null columns")]


# ------------------------------------------------------------------------------- fan-out

_ROWS_COL = re.compile(r"^(count_?\(?\*\)?|n_?rows|row_?count|rows|total_?rows|cnt_?all)$", re.I)
_DISTINCT_COL = re.compile(r"(distinct|n_?unique|unique_?count|uniq)", re.I)
_KEY_COL = re.compile(r"(^id$|_id$|^id_|_key$|^key$)", re.I)
_COUNTING = re.compile(r"\b(how many|number of|count|counts|total number|orders|customers)\b", re.I)


def _own_aggregates(select: exp.Select) -> list[exp.Expr]:
    """Aggregate calls of this SELECT's projections, not those of nested subqueries."""
    found: list[exp.Expr] = []

    def walk(node: exp.Expr) -> None:
        if isinstance(node, exp.Select):
            return
        if isinstance(node, exp.Sum | exp.Avg | exp.Count):
            found.append(node)
        for child in node.iter_expressions():
            walk(child)

    for proj in select.expressions:
        walk(proj)
    return found


def _joins_before(select: exp.Select) -> bool:
    if select.args.get("joins"):
        return True
    src = select.args.get("from_") or select.args.get("from")
    return bool(
        src
        and any(isinstance(s, exp.Select) and s.args.get("joins") for s in src.find_all(exp.Select))
    )


def _join_key_names(select: exp.Select) -> set[str]:
    """Column names equated in the ON clauses of this SELECT's joins (the join keys)."""
    keys: set[str] = set()
    for join in select.args.get("joins") or []:
        on = join.args.get("on")
        if on is None:
            continue
        for eq in on.find_all(exp.EQ):
            keys.update(c.name.lower() for c in eq.find_all(exp.Column))
    return keys


def _grouped_by_join_key(select: exp.Select) -> bool:
    group = select.args.get("group")
    if group is None:
        return False
    keys = _join_key_names(select)
    return any(c.name.lower() in keys for e in group.expressions for c in e.find_all(exp.Column))


def _grouped_relations(select: exp.Select, tree: exp.Expr) -> dict[str, set[str]]:
    """Relations of `select` that are a subquery or CTE which is itself aggregated with a GROUP
    BY (one row per group, so joining it repeats nothing): alias or name -> its output columns."""
    ctes = {
        c.alias_or_name.lower(): c.this
        for c in tree.find_all(exp.CTE)
        if isinstance(c.this, exp.Select) and c.this.args.get("group") is not None
    }
    out: dict[str, set[str]] = {}
    sources: list[exp.Expr] = []
    src = select.args.get("from_") or select.args.get("from")
    if src is not None:
        sources.append(src.this if hasattr(src, "this") else src)
    sources += [j.this for j in select.args.get("joins") or []]
    for node in sources:
        inner: exp.Expr | None = None
        if isinstance(node, exp.Subquery):
            inner = node.this
        elif isinstance(node, exp.Table) and node.name.lower() in ctes:
            inner = ctes[node.name.lower()]
        if isinstance(inner, exp.Select) and inner.args.get("group") is not None:
            out[node.alias_or_name.lower()] = {e.alias_or_name.lower() for e in inner.expressions}
    return out


def _agg_input_is_pre_aggregated(agg: exp.Expr, select: exp.Select, tree: exp.Expr) -> bool:
    """The aggregate reads only columns of relations that are already grouped (a CTE or subquery
    with GROUP BY), so the join cannot repeat their rows. An unqualified column counts when it is
    an output column of a grouped relation."""
    grouped = _grouped_relations(select, tree)
    cols = list(agg.find_all(exp.Column))
    if not grouped or not cols:
        return False
    for c in cols:
        if c.table:
            if c.table.lower() not in grouped:
                return False
        elif not any(c.name.lower() in outs for outs in grouped.values()):
            return False
    return True


def static_fan_out_risks(sql: str | None, dialect: str | None = None) -> list[str]:
    """Aggregates (SUM/AVG/COUNT without DISTINCT) computed over a join: the fan-out shape."""
    tree = _parse(sql, dialect)
    if tree is None:
        return []
    risks: list[str] = []
    for select in tree.find_all(exp.Select):
        if not _joins_before(select):
            continue
        for agg in _own_aggregates(select):
            if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
                continue
            # not a fan-out: the input is already aggregated per join key (a CTE / subquery with
            # GROUP BY), or an AVG per join key (repeated parent rows do not move an average)
            if _agg_input_is_pre_aggregated(agg, select, tree) or (
                isinstance(agg, exp.Avg) and _grouped_by_join_key(select)
            ):
                continue
            risks.append(agg.sql()[:60])
    return risks


def _key_duplicates(df: pl.DataFrame) -> tuple[str, int] | None:
    for col in df.columns:
        if _KEY_COL.search(col) and df[col].null_count() < df.height:
            dups = df.height - df[col].n_unique()
            if dups > 0:
                return col, dups
    return None


def check_fan_out(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    for art in ctx.artifacts:
        df = art.table
        # Evidence: the artifact itself reports both count(*) and a distinct count.
        rows_cols = [c for c in df.columns if _ROWS_COL.match(c)]
        dist_cols = [c for c in df.columns if _DISTINCT_COL.search(c)]
        proven = False
        if df.height and rows_cols and dist_cols:
            for rc in rows_cols:
                for dc in dist_cols:
                    for r, d in zip(df[rc].to_list(), df[dc].to_list(), strict=False):
                        if isinstance(r, int | float) and isinstance(d, int | float) and r > d > 0:
                            proven = True
                            out.append(
                                CheckResult(
                                    name=CHECK_FAN_OUT,
                                    severity=Severity.FAIL,
                                    message=(
                                        f"{rc}={r} but {dc}={d} in {art.artifact_id}: "
                                        f"rows are duplicated (join fan-out)"
                                    ),
                                    evidence_refs=[art.artifact_id],
                                )
                            )
                            break
                    if proven:
                        break
                if proven:
                    break
        if proven:
            continue
        tree = _parse(art.sql, art.dialect)
        has_join = tree is not None and tree.find(exp.Join) is not None
        risks = static_fan_out_risks(art.sql, art.dialect)
        dup = _key_duplicates(df) if has_join else None
        if dup is not None and not risks:
            col, n = dup
            counted = any(abs(x.value) == df.height for x in ctx.numbers)
            if counted and _COUNTING.search(ctx.claim):
                out.append(
                    CheckResult(
                        name=CHECK_FAN_OUT,
                        severity=Severity.FAIL,
                        message=(
                            f"claim counts the {df.height} rows of {art.artifact_id}, but "
                            f"{col!r} repeats {n} times after a join: entities are double counted"
                        ),
                        evidence_refs=[art.artifact_id],
                    )
                )
            else:
                out.append(
                    CheckResult(
                        name=CHECK_FAN_OUT,
                        severity=Severity.WARN,
                        message=f"{col!r} repeats {n} times in a joined result ({art.artifact_id})",
                        evidence_refs=[art.artifact_id],
                    )
                )
        elif risks:
            out.append(
                CheckResult(
                    name=CHECK_FAN_OUT,
                    severity=Severity.WARN,
                    message=(
                        f"aggregate over a join without DISTINCT ({', '.join(risks[:3])}): may "
                        "repeat rows per matching child; compare with COUNT(DISTINCT key)"
                    ),
                    evidence_refs=[art.artifact_id],
                )
            )
    return out or [ctx.result(CHECK_FAN_OUT, Severity.INFO, "no fan-out evidence or risky shape")]


# ------------------------------------------------------------------------- numeric sanity

_NONNEG = re.compile(
    r"(count|cnt|^n_|_n$|num_|number|qty|quantity|revenue|sales|price|amount|total|orders|"
    r"customers|freight|volume|installments)",
    re.I,
)
_SIGNED = re.compile(r"(delta|diff|change|growth|net|profit|margin|variance|balance)", re.I)
# A statistic computed FROM a non-negative measure ("corr_gap_freight") or the reported extreme of a
# raw column ("min_fare_amount": data-quality questions ask for exactly the impossible value) is not
# itself a quantity that cannot go below zero, whatever measure its name mentions.
_SIGNED_STAT = re.compile(
    r"(corr|pearson|spearman|kendall|coef|slope|zscore|z_score|residual|covar|"
    r"(^|_)(rho|tau|beta|lift)($|_)|(^|_)(min|max|minimum|maximum|lowest|smallest)($|_))",
    re.I,
)
_PCT = re.compile(r"(pct|percent|percentage|share|proportion|fraction)", re.I)
# Only a share OF A TOTAL partitions it, so only such columns must sum to at most 100%. A rate per
# group ("same_state_pct", "late_pct") has its own denominator in every row and may sum to far more.
_PART_OF_WHOLE = re.compile(r"(share|proportion|fraction|of_total|pct_total|contribution)", re.I)
# A column named like a per-row rate, a comparison pair or a gap is not a partition even if it
# says "share" ("late_share", "share_a" / "share_b" of a pairwise table, "share_diff").
_NOT_PARTITION = re.compile(
    r"(late|rate|ratio|within|conversion|churn|retention|growth|diff|delta|gap|lift|(^|_)vs(_|$)|per_"
    r"|cancel|corr|pearson|spearman|kendall|coef|slope|zscore|z_score"
    r"|(^|_)[ab]($|_)|(^|_)(a|b|first|second|before|after|old|new)_(share|pct|percent))",
    re.I,
)
# A column whose whole name says "share"/"pct": only then are a few out-of-range values an error
# rather than a sign that the column is something else (a correlation, a z-score, a delta).
_PLAIN_SHARE = re.compile(
    r"^(share|pct|percent|percentage|proportion)(_(pct|percent|share))?$"
    r"|^(pct|percent|percentage)_share$",
    re.I,
)
# The claim speaks of composition: the rows are meant to add up to one whole.
_COMPOSITION = re.compile(
    r"(share of (the )?total|of (the )?total|mix\b|breakdown|composition|makes? up|"
    r"account(s|ed)? for|split (of|across|between)|distribution of|proportion of)",
    re.I,
)


def _minmax(s: pl.Series) -> tuple[float, float]:
    return float(cast(Any, s.min())), float(cast(Any, s.max()))


def _is_partition_table(df: pl.DataFrame, col: str) -> bool:
    """One key column (or none) and `col` the only share-like column: rows split a single whole."""
    others = [c for c in numeric_columns(df) if c != col]
    if any(_PART_OF_WHOLE.search(c) or _PCT.search(c) for c in others):
        return False
    keys = [c for c in df.columns if c not in numeric_columns(df)]
    if len(keys) > 1:
        return False
    return not keys or df[keys[0]].n_unique() == df.height


def check_numeric_sanity(ctx: CheckContext) -> list[CheckResult]:
    out: list[CheckResult] = []
    slack = ctx.config.share_sum_slack
    for art in ctx.artifacts:
        df = art.table
        for col in numeric_columns(df):
            s = df[col].cast(pl.Float64, strict=False).drop_nulls()
            if s.len() == 0:
                continue
            ref = [art.artifact_id]
            bad = s.filter(s.is_nan() | s.is_infinite()).len()
            if bad:
                out.append(
                    CheckResult(
                        name=CHECK_NUMERIC,
                        severity=Severity.FAIL,
                        message=f"column {col!r} in {art.artifact_id} has {bad} NaN/inf value(s)",
                        evidence_refs=ref,
                    )
                )
                continue
            lo, hi = _minmax(s)
            if (
                lo < 0
                and _NONNEG.search(col)
                and not _SIGNED.search(col)
                and not _SIGNED_STAT.search(col)
            ):
                out.append(
                    CheckResult(
                        name=CHECK_NUMERIC,
                        severity=Severity.FAIL,
                        message=f"column {col!r} in {art.artifact_id} has a negative value "
                        f"({lo:g})",
                        evidence_refs=ref,
                    )
                )
            # A signed change in percent (growth, delta, ...) legitimately leaves 0..100.
            if _PCT.search(col) and not _SIGNED.search(col) and not _NOT_PARTITION.search(col):
                in_unit, in_hundred = lo >= 0 and hi <= 1.0, lo >= 0 and hi <= 100.0
                if not in_hundred:
                    # Negative or >100: this is not a share (a correlation, a lift ...), unless
                    # the column is plainly named one and nearly every value is in range.
                    inside = s.filter((s >= 0) & (s <= 100)).len() / s.len()
                    if _PLAIN_SHARE.search(col) and 0.8 <= inside < 1.0:
                        out.append(
                            CheckResult(
                                name=CHECK_NUMERIC,
                                severity=Severity.FAIL,
                                message=(
                                    f"share/percent column {col!r} in {art.artifact_id} is "
                                    f"outside 0..100% (min {lo:g}, max {hi:g})"
                                ),
                                evidence_refs=ref,
                            )
                        )
                elif (
                    (in_unit or in_hundred)
                    and s.len() > 1
                    and df[col].null_count() == 0
                    and _PART_OF_WHOLE.search(col)
                ):
                    total = float(s.sum())
                    limit = 1.0 + slack if in_unit else 100.0 * (1.0 + slack)
                    if total > limit:
                        pct = total * (100.0 if in_unit else 1.0)
                        # Surely a partition only for one dimension of distinct categories, a
                        # lone share column, and a claim that speaks of composition; anything
                        # else is a caveat, not a rejection.
                        sure = _is_partition_table(df, col) and bool(_COMPOSITION.search(ctx.claim))
                        out.append(
                            CheckResult(
                                name=CHECK_NUMERIC,
                                severity=Severity.FAIL if sure else Severity.WARN,
                                message=(
                                    f"shares in {col!r} ({art.artifact_id}) sum to {pct:.1f}%, "
                                    "above 100%"
                                    + ("" if sure else " (not clearly a partition of one whole)")
                                ),
                                evidence_refs=ref,
                            )
                        )
    return out or [ctx.result(CHECK_NUMERIC, Severity.INFO, "numeric columns are sane")]


# ---------------------------------------------------------------------- claim vs. artifact


def _is_tool_p_value(ctx: CheckContext, num: ParsedNumber) -> bool:
    cue = p_value_cue(ctx.claim, num)
    if cue is None:
        return False
    return not any(p_columns(a.table) for a in ctx.artifacts)


def check_claim_numbers(ctx: CheckContext) -> list[CheckResult]:
    if not ctx.numbers:
        return [ctx.result(CHECK_CLAIM_NUMBER, Severity.INFO, "claim states no numbers")]
    matched = {id(m.number) for m in ctx.matches}
    missing = [n for n in ctx.numbers if id(n) not in matched]
    derived = ctx.derived
    got = {id(d.number) for d in derived}
    missing = [n for n in missing if id(n) not in got]
    note = f" ({'; '.join(d.describe() for d in derived)})" if derived else ""
    if not missing:
        return [
            ctx.result(
                CHECK_CLAIM_NUMBER,
                Severity.INFO,
                f"every claimed number is in the evidence{note}",
            )
        ]
    # a p-value is the output of a stats tool run on the artifact (the artifact holds the group
    # summaries it was computed from): absent from every cell, it is not a missing number, unless
    # the artifact has a p-value column of its own that disagrees with it
    p_missing = [n for n in missing if _is_tool_p_value(ctx, n)]
    if p_missing:
        pids = {id(n) for n in p_missing}
        missing = [n for n in missing if id(n) not in pids]
        note += f" (p-value(s) {', '.join(n.raw for n in p_missing)} come from a stats tool)"
        if not missing:
            return [
                ctx.result(
                    CHECK_CLAIM_NUMBER,
                    Severity.INFO if len(p_missing) < len(ctx.numbers) else Severity.WARN,
                    f"claimed p-value(s) are not cells of the artifact{note}"
                    if len(p_missing) == len(ctx.numbers)
                    else f"every other claimed number is in the evidence{note}",
                )
            ]
    names = ", ".join(n.raw for n in missing)
    if len(missing) == len(ctx.numbers) - len(p_missing):
        return [
            ctx.result(
                CHECK_CLAIM_NUMBER,
                Severity.FAIL,
                f"no claimed number appears in the artifact: {names}",
            )
        ]
    return [
        ctx.result(
            CHECK_CLAIM_NUMBER,
            Severity.WARN,
            f"claimed number(s) not found in the artifact (derived?): {names}{note}",
        )
    ]


_FRACTION_NAME = re.compile(r"(rate|share|ratio|pct|percent|fraction|proportion)", re.I)


def check_units(ctx: CheckContext) -> list[CheckResult]:
    """A claimed "x%" that only matches the raw value of a column holding fractions (0..1)."""
    out: list[CheckResult] = []
    by_number: dict[int, list[CellMatch]] = {}
    for m in ctx.matches:
        by_number.setdefault(id(m.number), []).append(m)
    for num in ctx.numbers:
        ms = by_number.get(id(num), [])
        if not num.is_percent or not ms or num.value == 0:
            continue  # 0% is 0 in either unit: nothing to confuse
        if any(m.kind is MatchKind.FRACTION for m in ms):
            continue  # consistent: 12.3% against 0.123
        for m in ms:
            if m.kind is not MatchKind.DIRECT or m.column is None:
                continue
            art = next(a for a in ctx.artifacts if a.artifact_id == m.artifact_id)
            s = art.table[m.column].cast(pl.Float64, strict=False).drop_nulls()
            if (
                s.len()
                and _minmax(s)[0] >= 0.0
                and _minmax(s)[1] <= 1.0
                and _FRACTION_NAME.search(m.column)
                and abs(num.value) < 1.0
            ):
                out.append(
                    CheckResult(
                        name=CHECK_UNITS,
                        severity=Severity.FAIL,
                        message=(
                            f"claim says {num.raw} but column {m.column!r} holds fractions: "
                            f"the value is {num.value * 100:g}%, not {num.value:g}%"
                        ),
                        evidence_refs=[art.artifact_id],
                    )
                )
                break
    return out or [ctx.result(CHECK_UNITS, Severity.INFO, "percent units are consistent")]


# --------------------------------------------------------------------------- time window


def check_time_window(ctx: CheckContext) -> list[CheckResult]:
    groups = claim_groups(ctx.claim)
    claimed = hull(groups)
    if claimed is None:
        return [ctx.result(CHECK_TIME_WINDOW, Severity.INFO, "claim states no period")]
    sql_texts = [(a.sql, a.dialect) for a in ctx.artifacts if a.sql]
    if not sql_texts:
        return [ctx.result(CHECK_TIME_WINDOW, Severity.INFO, "no SQL to compare the period with")]
    out: list[CheckResult] = []
    any_window = False
    for art in ctx.artifacts:
        if not art.sql:
            continue
        windows = sql_windows(art.sql, art.dialect)
        if not windows:
            if sql_split_columns(art.sql, art.dialect):
                any_window = True
                out.append(
                    CheckResult(
                        name=CHECK_TIME_WINDOW,
                        severity=Severity.INFO,
                        message="SQL splits rows into periods (CASE/GROUP BY on a date) "
                        "without restricting the window",
                        evidence_refs=[art.artifact_id],
                    )
                )
            continue
        any_window = True
        for group in groups:
            sev, msg = compare_windows(group, windows, groups)
            out.append(
                CheckResult(
                    name=CHECK_TIME_WINDOW,
                    severity=sev,
                    message=msg,
                    evidence_refs=[art.artifact_id],
                )
            )
    if not any_window:
        return [
            ctx.result(
                CHECK_TIME_WINDOW,
                Severity.WARN,
                f"claim states the period {claimed.label()} but the SQL has no parseable "
                "time filter",
            )
        ]
    return out


DEFAULT_CHECKS: tuple[tuple[str, Check], ...] = (
    (CHECK_ROW_COUNT, check_row_count),
    (CHECK_NULLS, check_nulls),
    (CHECK_FAN_OUT, check_fan_out),
    (CHECK_NUMERIC, check_numeric_sanity),
    (CHECK_CLAIM_NUMBER, check_claim_numbers),
    (CHECK_UNITS, check_units),
    (CHECK_TIME_WINDOW, check_time_window),
)
