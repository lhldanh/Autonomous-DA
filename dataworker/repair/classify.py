"""Failure classification (ADA-64): turn "something went wrong" into an actionable class.

WHY: the repair loop must decide three different things from one failure -- is the model able to
fix it (repairable), what should it be told (evidence + hint), and what to do otherwise (stop,
retry later, escalate). Retrying everything blindly burns tokens and, worse, lets a model keep
poking at a policy wall. The class is therefore the single input of the loop's decisions; the
mapping table is documented in ``docs/repair-loop.md``.

Everything here is pure and cheap: no model calls, no connector access except an optional,
injectable :class:`ValueProbe` (a one-row existence check run by the caller through the safe
executor) used to explain empty results.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.connectors.sql_guard import IssueCode
from dataworker.execution import ExecutionError, ExecutionErrorCode, ExecutionResult

MAX_EVIDENCE_CHARS = 400
MAX_SUGGESTIONS = 5


class FailureClass(StrEnum):
    OK = "ok"
    SYNTAX = "syntax"
    UNKNOWN_REFERENCE = "unknown_reference"
    SEMANTIC = "semantic"
    POLICY = "policy"
    TIMEOUT_OR_COST = "timeout_or_cost"
    SOURCE_UNAVAILABLE = "source_unavailable"
    EMPTY_RESULT = "empty_result"
    SUSPICIOUS_RESULT = "suspicious_result"


@dataclass(frozen=True)
class Classification:
    failure_class: FailureClass
    # True only if asking the model to rewrite the SQL can plausibly help.
    repairable: bool
    evidence: str = ""  # short, data-free explanation shown to the model
    error_code: str | None = None  # ExecutionErrorCode / IssueCode value, for events
    suggestions: tuple[str, ...] = ()  # e.g. "Did you mean" candidates, or probe findings

    @property
    def ok(self) -> bool:
        return self.failure_class is FailureClass.OK


class ValueProbe(Protocol):
    """Cheap existence check: does ``column`` contain ``value`` at all?

    Implementations run something like ``SELECT 1 FROM t WHERE col = :v LIMIT 1`` through the
    safe executor. Return ``None`` when unknown (column not resolvable, probe failed): an
    unknown is never treated as evidence.
    """

    def value_exists(self, column: str, value: str) -> bool | None: ...


@dataclass(frozen=True)
class TaskContext:
    """Optional facts about the data that make heuristics sharper. All fields are optional."""

    question: str = ""
    # column (lower-case, unqualified) -> (min, max) as ISO strings; used for date literals.
    data_ranges: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    # Fallback range for any date-like literal when the column has no entry in ``data_ranges``.
    date_range: tuple[str, str] | None = None
    # column (lower-case) -> known categorical values, for casing / unknown-value checks.
    enum_values: Mapping[str, Sequence[str]] = field(default_factory=dict)
    # Distinct count of the left (driving) table's key; enables the join fan-out check.
    left_key_distinct: int | None = None
    # Result column that should be unique per row if the join did not fan out.
    key_column: str | None = None
    probe: ValueProbe | None = None


@dataclass(frozen=True)
class ClassifierConfig:
    fan_out_ratio: float = 1.5  # rows / distinct left keys above which we call it fan-out
    min_fan_out_rows: int = 20  # ignore tiny results: ratios are noise there
    inner_join_limit: int = 3  # this many inner joins + zero rows => "over-specific joins"
    max_probes: int = 3


class Classifier(Protocol):
    def classify(
        self,
        sql: str | None,
        outcome: ExecutionError | ExecutionResult | None,
        ctx: TaskContext | None = None,
    ) -> Classification: ...


_POLICY_ISSUES = {
    IssueCode.NOT_SELECT,
    IssueCode.FORBIDDEN_CONSTRUCT,
    IssueCode.PATH_READ,
    IssueCode.DENIED_FUNCTION,
}
_SYNTAX_ISSUES = {
    IssueCode.EMPTY,
    IssueCode.PARSE_ERROR,
    IssueCode.MULTIPLE_STATEMENTS,
    IssueCode.TABLE_FUNCTION,
}
_REFERENCE_ISSUES = {IssueCode.UNKNOWN_TABLE, IssueCode.UNKNOWN_COLUMN, IssueCode.QUALIFIED_TABLE}

_SYNTAX_RE = re.compile(
    r"parseexception|syntax error|mismatched input|extraneous input|no viable alternative"
    r"|unexpected token|PARSE_SYNTAX_ERROR",
    re.IGNORECASE,
)
_REFERENCE_RE = re.compile(
    r"cannot resolve|UNRESOLVED_COLUMN|UNRESOLVED_ROUTINE|TABLE_OR_VIEW_NOT_FOUND"
    r"|column .* (does not exist|not found)|undefined function|unknown (table|column|function)"
    r"|function .* (not found|does not exist)",
    re.IGNORECASE,
)
_DID_YOU_MEAN_RE = re.compile(r"Did you mean: ([^?]+)\?")


def _clip(text: str, limit: int = MAX_EVIDENCE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _suggestions(texts: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for text in texts:
        for match in _DID_YOU_MEAN_RE.finditer(text):
            out.extend(s.strip() for s in match.group(1).split(",") if s.strip())
    return tuple(dict.fromkeys(out))[:MAX_SUGGESTIONS]


def classify_error(error: ExecutionError) -> Classification:
    """Map a typed executor error to a class. Validator issue codes beat message sniffing."""
    info = error.info
    code = info.code.value
    issues = info.issues
    texts = [f"{i.message} {i.hint or ''}" for i in issues]

    if issues:
        codes = {i.code for i in issues}
        evidence = _clip("; ".join(f"[{i.code}] {i.message}" for i in issues))
        # Policy wins even if the SQL also has typos: fixing the typos cannot make it legal.
        if codes & _POLICY_ISSUES:
            return Classification(FailureClass.POLICY, False, evidence, code)
        if codes & _SYNTAX_ISSUES:
            return Classification(FailureClass.SYNTAX, True, evidence, code)
        if codes & _REFERENCE_ISSUES:
            return Classification(
                FailureClass.UNKNOWN_REFERENCE, True, evidence, code, _suggestions(texts)
            )

    message = info.message
    if info.code is ExecutionErrorCode.VALIDATION_FAILED:
        # Connector-reported read-only violation: same wall as the validator's policy codes.
        return Classification(FailureClass.POLICY, False, _clip(message), code)
    if info.code is ExecutionErrorCode.NOT_FOUND:
        return Classification(
            FailureClass.UNKNOWN_REFERENCE, True, _clip(message), code, _suggestions([message])
        )
    if info.code in (ExecutionErrorCode.TIMEOUT, ExecutionErrorCode.COST_LIMIT_EXCEEDED):
        return Classification(FailureClass.TIMEOUT_OR_COST, True, _clip(message), code)
    if info.code is ExecutionErrorCode.INVALID_QUERY:
        if _SYNTAX_RE.search(message):
            return Classification(FailureClass.SYNTAX, True, _clip(message), code)
        if _REFERENCE_RE.search(message):
            return Classification(
                FailureClass.UNKNOWN_REFERENCE, True, _clip(message), code, _suggestions([message])
            )
        # Type mismatch, ambiguous reference, group-by, divide by zero, cast failure, ...
        return Classification(FailureClass.SEMANTIC, True, _clip(message), code)
    # source_unavailable, cancelled, artifact_write_failed, internal: not the SQL's fault.
    return Classification(FailureClass.SOURCE_UNAVAILABLE, False, _clip(message), code)


def _parse(sql: str) -> exp.Expr | None:
    try:
        return sqlglot.parse_one(sql, dialect="spark")
    except SqlglotError:
        return None


def _col_name(node: exp.Expr) -> str | None:
    return node.name.lower() if isinstance(node, exp.Column) else None


def _comparisons(tree: exp.Expr) -> list[tuple[str, str, str, str]]:
    """``(column, op, literal, kind)`` for ``column <op> 'literal'`` predicates."""
    ops: dict[type[exp.Expr], str] = {
        exp.EQ: "=",
        exp.GT: ">",
        exp.GTE: ">=",
        exp.LT: "<",
        exp.LTE: "<=",
    }
    found: list[tuple[str, str, str, str]] = []
    for node in tree.find_all(*ops):
        left, right = node.args.get("this"), node.args.get("expression")
        op = ops[type(node)]
        if isinstance(left, exp.Literal) and isinstance(right, exp.Column):
            left, right = right, left
            op = {">": "<", ">=": "<=", "<": ">", "<=": ">="}.get(op, op)
        col = _col_name(left) if left is not None else None
        if col and isinstance(right, exp.Literal) and right.is_string:
            found.append((col, op, str(right.this), "str"))
    for node in tree.find_all(exp.In):
        col = _col_name(node.this)
        if col:
            for item in node.expressions:
                if isinstance(item, exp.Literal) and item.is_string:
                    found.append((col, "=", str(item.this), "str"))
    return found


_ISO_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?")


class FailureClassifier:
    """Default :class:`Classifier`. Thresholds live in :class:`ClassifierConfig`."""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self.config = config or ClassifierConfig()

    def classify(
        self,
        sql: str | None,
        outcome: ExecutionError | ExecutionResult | None,
        ctx: TaskContext | None = None,
    ) -> Classification:
        ctx = ctx or TaskContext()
        if outcome is None:
            # Nothing ran: the model produced no usable SQL. Asking again is the repair.
            return Classification(FailureClass.SYNTAX, True, "no SQL statement was produced")
        if isinstance(outcome, ExecutionError):
            return classify_error(outcome)
        if outcome.summary.row_count == 0:
            return self._empty(sql, ctx)
        return self._suspicious(sql, outcome, ctx)

    # -- empty results ---------------------------------------------------------------------
    def _empty(self, sql: str | None, ctx: TaskContext) -> Classification:
        tree = _parse(sql) if sql else None
        evidence: list[str] = []
        if tree is not None:
            evidence += self._literal_evidence(tree, ctx)
            joins = [j for j in tree.find_all(exp.Join) if not j.side and j.kind != "CROSS"]
            if len(joins) >= self.config.inner_join_limit:
                evidence.append(
                    f"{len(joins)} inner joins: any one missing match removes the row; "
                    "try LEFT JOIN to find which join drops everything"
                )
        if not evidence:
            # Valid SQL, zero rows, nothing suggests a mistake: it may be a true "none".
            return Classification(
                FailureClass.EMPTY_RESULT,
                False,
                "query returned 0 rows and no filter looks suspicious",
            )
        return Classification(
            FailureClass.EMPTY_RESULT,
            True,
            _clip("query returned 0 rows; filters may be too narrow: " + "; ".join(evidence)),
            suggestions=tuple(evidence[:MAX_SUGGESTIONS]),
        )

    def _literal_evidence(self, tree: exp.Expr, ctx: TaskContext) -> list[str]:
        out: list[str] = []
        probes = 0
        for col, op, lit, _ in _comparisons(tree):
            known = ctx.enum_values.get(col)
            if known is not None:
                if lit not in known:
                    ci = [k for k in known if k.lower() == lit.lower()]
                    if ci:
                        out.append(f"{col} = '{lit}' has wrong casing; the data uses '{ci[0]}'")
                    else:
                        out.append(f"'{lit}' is not a known value of {col}")
                continue
            if _ISO_DATE.match(lit):
                rng = ctx.data_ranges.get(col) or ctx.date_range
                if rng and _date_outside(op, lit, rng):
                    out.append(f"{col} {op} '{lit}' is outside the data range {rng[0]}..{rng[1]}")
                continue
            if ctx.probe is not None and op == "=" and probes < self.config.max_probes:
                probes += 1
                if ctx.probe.value_exists(col, lit) is False:
                    out.append(f"value '{lit}' does not occur in {col}")
        return out

    # -- suspicious results ----------------------------------------------------------------
    def _suspicious(
        self, sql: str | None, result: ExecutionResult, ctx: TaskContext
    ) -> Classification:
        summary = result.summary
        n = summary.row_count
        cols = summary.columns
        sql_text = sql or ""

        if cols and all(c.null_count == n for c in cols):
            return Classification(
                FailureClass.SUSPICIOUS_RESULT,
                True,
                f"every column is NULL in all {n} rows; a join or column choice likely misses",
            )

        if n == 1 and cols and re.search(r"\b(sum|avg)\s*\(", sql_text, re.IGNORECASE):
            vals = [_as_float(c.min) for c in cols], [_as_float(c.max) for c in cols]
            if all(v == 0.0 for v in vals[0] + vals[1]):
                return Classification(
                    FailureClass.SUSPICIOUS_RESULT,
                    True,
                    "a SUM/AVG over the filtered rows is exactly 0 in a single row; "
                    "the filter or join probably matches nothing",
                )

        fan = self._fan_out(sql_text, result, ctx)
        if fan:
            return Classification(FailureClass.SUSPICIOUS_RESULT, True, fan)
        return Classification(FailureClass.OK, False)

    def _fan_out(self, sql: str, result: ExecutionResult, ctx: TaskContext) -> str | None:
        n = result.summary.row_count
        tree = _parse(sql) if sql else None
        if tree is None or n < self.config.min_fan_out_rows or not tree.find(exp.Join):
            return None
        if tree.find(exp.Group) or tree.find(exp.Distinct) or tree.find(exp.AggFunc):
            return None  # rows are already collapsed; fan-out would show in sums, not counts
        bound = "at least " if result.summary.truncated else ""
        if ctx.left_key_distinct and n > self.config.fan_out_ratio * ctx.left_key_distinct:
            return (
                f"{bound}{n} rows but the left table has only {ctx.left_key_distinct} distinct "
                "keys; the join multiplies rows (join fan-out). Aggregate the many-side first "
                "or join on a unique key"
            )
        if ctx.key_column:
            for c in result.summary.columns:
                if (
                    c.name.lower() == ctx.key_column.lower()
                    and c.distinct_count * self.config.fan_out_ratio < n
                ):
                    return (
                        f"{ctx.key_column} has {c.distinct_count} distinct values in {bound}{n} "
                        "rows; the join duplicates keys (join fan-out)"
                    )
        return None


def _as_float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _date_outside(op: str, lit: str, rng: tuple[str, str]) -> bool:
    lo, hi = rng
    lit = lit[: len(hi)] if len(lit) > len(hi) else lit
    if op in (">", ">="):
        return lit > hi
    if op in ("<", "<="):
        return lit < lo
    return lit < lo or lit > hi


_DEFAULT = FailureClassifier()


def classify(
    sql: str | None,
    outcome: ExecutionError | ExecutionResult | None,
    ctx: TaskContext | None = None,
) -> Classification:
    """Classify with default thresholds (see :class:`FailureClassifier` to tune them)."""
    return _DEFAULT.classify(sql, outcome, ctx)
