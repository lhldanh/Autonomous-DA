"""Shared building blocks of the toolset: argument types, structured conditions, cell clipping.

Conditions are *structured* (column, operator, literal) so the model never writes a WHERE clause
for these tools: trusted code renders the SQL (``sql_where``) or the polars expression
(``polars_predicate``) and re-validates through the normal SQL validator.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from typing import Annotated, Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlglot import exp

from dataworker.tools.results import ToolHandlerError

ArtifactId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
ColumnName = Annotated[str, StringConstraints(min_length=1, max_length=128)]
TableName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")]
Scalar = str | int | float | bool

MAX_LITERAL_CHARS = 200
MAX_CONDITIONS = 8
MAX_IN_VALUES = 50
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_PLAIN_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

Op = Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "not_in", "is_null", "not_null", "like"]
_NEEDS_VALUE = {"eq", "ne", "lt", "le", "gt", "ge", "like"}
_NEEDS_VALUES = {"in", "not_in"}


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(StrictArgs):
    column: ColumnName = Field(description="Column to test, exactly as spelled in the schema.")
    op: Op = Field(
        description="eq, ne, lt, le, gt, ge compare with `value`; in/not_in use `values`; "
        "is_null/not_null take no value; like uses SQL % and _ wildcards in `value`."
    )
    value: Scalar | None = Field(default=None, description="Literal to compare with.")
    values: list[Scalar] | None = Field(
        default=None, max_length=MAX_IN_VALUES, description="Literals for in / not_in."
    )

    @model_validator(mode="after")
    def _shape(self) -> Condition:
        if self.op in _NEEDS_VALUE and self.value is None:
            raise ValueError(f"op '{self.op}' needs `value`")
        if self.op in _NEEDS_VALUES and not self.values:
            raise ValueError(f"op '{self.op}' needs a non-empty `values` list")
        if self.op not in _NEEDS_VALUE | _NEEDS_VALUES and (self.value or self.values):
            raise ValueError(f"op '{self.op}' takes no value")
        return self


def bad_condition(message: str, hint: str | None = None) -> ToolHandlerError:
    return ToolHandlerError("invalid_condition", message, repairable=True, hint=hint)


def _check_literal(v: Scalar) -> Scalar:
    if isinstance(v, str) and (len(v) > MAX_LITERAL_CHARS or _CONTROL.search(v)):
        raise bad_condition(
            f"A string literal is longer than {MAX_LITERAL_CHARS} characters or has control "
            "characters.",
            "Use a shorter plain-text value.",
        )
    return v


def column_exp(name: str) -> exp.Expr:
    return exp.column(name, quoted=not _PLAIN_IDENT.match(name))


def sql_where(conds: list[Condition], known_columns: list[str]) -> exp.Expr | None:
    """AND of the conditions as a sqlglot expression; columns must exist (repairable error)."""
    by_lower = {c.lower(): c for c in known_columns}
    parts: list[exp.Expr] = []
    for c in conds:
        real = by_lower.get(c.column.lower())
        if real is None:
            raise bad_condition(
                f"Unknown column '{c.column}'.",
                f"Available columns: {', '.join(known_columns[:40])}.",
            )
        col = column_exp(real)
        match c.op:
            case "is_null":
                parts.append(exp.Is(this=col, expression=exp.Null()))
            case "not_null":
                parts.append(exp.Not(this=exp.Is(this=col, expression=exp.Null())))
            case "in" | "not_in":
                items = [exp.convert(_check_literal(v)) for v in c.values or []]
                node: exp.Expr = exp.In(this=col, expressions=items)
                parts.append(node if c.op == "in" else exp.Not(this=node))
            case "like":
                if not isinstance(c.value, str):
                    raise bad_condition("op 'like' needs a string `value`.")
                parts.append(exp.Like(this=col, expression=exp.convert(_check_literal(c.value))))
            case _:
                lit = exp.convert(_check_literal(c.value))  # type: ignore[arg-type]
                cls = {"eq": exp.EQ, "ne": exp.NEQ, "lt": exp.LT, "le": exp.LTE}.get(
                    c.op, {"gt": exp.GT, "ge": exp.GTE}.get(c.op)
                )
                assert cls is not None
                parts.append(cls(this=col, expression=lit))
    if not parts:
        return None
    return exp.and_(*parts) if len(parts) > 1 else parts[0]


def _coerce(dtype: pl.DataType, v: Scalar, column: str) -> Any:
    try:
        if dtype.is_integer():
            if isinstance(v, bool):
                raise ValueError
            f = float(v)
            return int(f) if f == int(f) else f
        if dtype.is_float() or dtype.is_decimal():
            return float(v)
        if dtype == pl.Boolean:
            if isinstance(v, bool):
                return v
            if str(v).lower() in {"true", "false"}:
                return str(v).lower() == "true"
            raise ValueError
        if dtype == pl.Date:
            return dt.date.fromisoformat(str(v)[:10])
        if dtype == pl.Datetime:
            return dt.datetime.fromisoformat(str(v))
        return str(v)
    except (TypeError, ValueError):
        raise bad_condition(
            f"Value {str(v)[:40]!r} does not fit column '{column}' of type {dtype}.",
            "Pass a value of the column's type (ISO dates as YYYY-MM-DD).",
        ) from None


def _like_regex(pattern: str) -> str:
    out = []
    for ch in pattern:
        out.append(".*" if ch == "%" else "." if ch == "_" else re.escape(ch))
    return "(?s)^" + "".join(out) + "$"


def polars_predicate(df: pl.DataFrame, conds: list[Condition]) -> pl.Expr:
    """AND of the conditions over ``df`` (types coerced; unknown columns are repairable)."""
    by_lower = {c.lower(): c for c in df.columns}
    expr: pl.Expr = pl.lit(True)
    for c in conds:
        real = by_lower.get(c.column.lower())
        if real is None:
            raise bad_condition(
                f"Unknown column '{c.column}'.",
                f"Available columns: {', '.join(df.columns[:40])}.",
            )
        col, dtype = pl.col(real), df.schema[real]
        match c.op:
            case "is_null":
                e = col.is_null()
            case "not_null":
                e = col.is_not_null()
            case "in" | "not_in":
                vals = [_coerce(dtype, _check_literal(v), real) for v in c.values or []]
                e = col.is_in(vals)
                e = e if c.op == "in" else ~e
            case "like":
                if dtype != pl.String:
                    raise bad_condition(f"op 'like' needs a text column; '{real}' is {dtype}.")
                e = col.str.contains(_like_regex(str(c.value)))
            case _:
                lit = _coerce(dtype, _check_literal(c.value), real)  # type: ignore[arg-type]
                e = {
                    "eq": col == lit,
                    "ne": col != lit,
                    "lt": col < lit,
                    "le": col <= lit,
                    "gt": col > lit,
                    "ge": col >= lit,
                }[c.op]
        # null never satisfies a comparison (SQL semantics); is_null/not_null decide themselves
        expr = expr & e.fill_null(False)
    return expr


TEXT_ACCEPT_MAX = 1200  # free text the schema accepts; the model is told the (smaller) limit


def free_text(
    limit: int, description: str, *, accept: int = TEXT_ACCEPT_MAX, min_length: int = 1, **kw: Any
) -> Any:
    """A free-text argument: the model is told `limit`, but up to `accept` characters are
    accepted and shortened by the handler (`fit_text`) instead of failing the call."""
    return Field(
        min_length=min_length,
        max_length=accept,
        description=f"{description} (at most {limit} characters).",
        json_schema_extra={"maxLength": limit},
        **kw,
    )


def shorten_text(text: str, limit: int) -> str:
    """`text` with whitespace collapsed, cut to `limit` characters at a sentence end (else at a
    word, with an ellipsis)."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[:limit]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", head)]
    if ends and ends[-1] >= limit // 3:
        return head[: ends[-1]].rstrip()
    cut = head[: limit - 1].rsplit(" ", 1)[0] if " " in head else head[: limit - 1]
    return cut.rstrip(" ,;:-") + "\u2026"


def fit_text(text: str, limit: int, label: str, notes: list[str]) -> str:
    """`text` shortened to `limit`; when it was cut, a note on how to avoid it goes to `notes`."""
    out = shorten_text(text, limit)
    if out != " ".join(text.split()):
        notes.append(
            f"{label} shortened from {len(text)} to {len(out)} chars (limit {limit}): "
            "put the key point first and keep it brief"
        )
    return out


def fit_list(items: list[Any], limit: int, label: str, notes: list[str]) -> list[Any]:
    """`items` without duplicates, at most `limit` of them; what was dropped is noted."""
    unique = list(dict.fromkeys(items))
    if len(unique) < len(items):
        notes.append(f"{label}: {len(items) - len(unique)} duplicate(s) ignored")
    if len(unique) > limit:
        notes.append(f"{label}: kept the first {limit} of {len(unique)}; the rest were ignored")
        unique = unique[:limit]
    return unique


def clip(value: Any, n: int = 80) -> Any:
    """JSON-safe scalar for model-facing output, long text cut."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= n else text[: n - 1] + "…"


_ROW_KEYS = frozenset({"rows", "head", "values", "items", "memories", "preview"})


def _scrub_args(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (
                f"<sha256:{hashlib.sha256(repr(v).encode()).hexdigest()[:10]}>"
                if k in {"value", "values"} and v is not None
                else _scrub_args(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_scrub_args(v) for v in obj]
    return obj


def redact_values_event(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Event-log view for tools whose arguments or results carry data values: literals become
    digests and row-like result fields become counts (the rows live in the artifact)."""
    if kind == "args":
        return _scrub_args(payload)
    if kind == "data":
        out: dict[str, Any] = {}
        for k, v in payload.items():
            if k in _ROW_KEYS:
                out[f"{k}_count"] = len(v) if isinstance(v, list | dict | str) else None
            else:
                out[k] = v
        return out
    keep = ("tool", "call_id", "code", "retryable", "repairable", "ok")
    out = {k: payload[k] for k in keep if k in payload}
    for key in ("message", "hint"):
        if isinstance(payload.get(key), str):
            out[key] = payload[key][:300]
    return out
