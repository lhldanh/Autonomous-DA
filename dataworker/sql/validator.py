"""Static SQL validator for agent-written queries (ADA-54).

Security model: this is an *application-level* check, one layer of several (see
``docs/sql-safety.md``). It parses with sqlglot (Spark dialect, the one dialect the agent
writes) and never executes anything. It answers two different questions:

* Is this statement allowed at all? (single SELECT, no path reads, no denied functions.)
  Delegated to :func:`dataworker.connectors.sql_guard.parse_select_only` so the connectors and
  the validator can never disagree about what "read-only" means.
* Will it run against *this* schema? (known tables and columns.) A repair aid for the LLM, not
  a security control, so when the analysis cannot be sure (``LATERAL VIEW``, table functions,
  struct field access) it stays quiet rather than reject a valid query.

The result is a structured :class:`ValidationResult` so the agent gets all problems at once,
each with a code and an actionable hint, instead of one exception message.
"""

from __future__ import annotations

import difflib
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace

from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from dataworker.connectors.sql_cost import DEFAULT_POLICY
from dataworker.connectors.sql_guard import (
    GuardError,
    IssueCode,
    find_denied_functions,
    find_unknown_functions,
    parse_select_only,
    unknown_function_message,
)
from dataworker.sql.catalog import SchemaCatalog

__all__ = ["IssueCode", "ValidationIssue", "ValidationResult", "validate_sql"]

_MAX_LISTED = 30


class ValidationIssue(BaseModel):
    code: IssueCode
    message: str
    hint: str | None = None


class ValidationResult(BaseModel):
    ok: bool
    # Present only when ok. Single SELECT in the Spark dialect, with LIMIT enforced if asked.
    normalized_sql: str | None = None
    errors: list[ValidationIssue] = Field(default_factory=list)
    # Catalog tables referenced (CTE names excluded), declared spelling, sorted.
    tables: list[str] = Field(default_factory=list)
    # Catalog columns referenced as ``table.column``, sorted. Best effort (see module doc).
    columns: list[str] = Field(default_factory=list)
    # The LIMIT the output carries when one was enforced; None if not asked for.
    limit: int | None = None
    # True if an existing LIMIT was missing, non-literal or larger than the enforced one.
    limit_added_or_lowered: bool = False

    def error_text(self) -> str:
        return "; ".join(
            f"[{e.code}] {e.message}" + (f" ({e.hint})" if e.hint else "") for e in self.errors
        )


def validate_sql(
    sql: str, catalog: SchemaCatalog, *, enforce_limit: int | None = None
) -> ValidationResult:
    """Validate ``sql`` against the read-only policy and ``catalog``; never raises on bad SQL.

    ``enforce_limit`` makes the outermost query return at most that many rows (preview mode):
    a missing, larger or non-literal LIMIT is replaced. Aggregates are limited too: proving
    "exactly one row" statically is fragile and a redundant LIMIT 1000 costs nothing.
    """
    if enforce_limit is not None and enforce_limit < 1:
        raise ValueError("enforce_limit must be >= 1")
    try:
        # a LIMIT the preview replaces anyway must not fail the cost check
        policy = DEFAULT_POLICY
        if enforce_limit is not None:
            policy = replace(policy, max_limit=sys.maxsize)
        root = parse_select_only(sql, check_functions=False, cost_policy=policy)
    except GuardError as exc:
        hint = _hint(exc.code)
        if exc.code in (IssueCode.NOT_SELECT, IssueCode.QUALIFIED_TABLE):
            hint = (
                f"{hint + ' ' if hint else ''}SHOW, DESCRIBE and information_schema are not "
                f"available; use the describe_schema tool. Available tables: "
                f"{_listing(catalog.table_names)}"
            )
        return _failed([ValidationIssue(code=exc.code, message=exc.info.message, hint=hint)])

    errors: list[ValidationIssue] = []
    denied = find_denied_functions(root)
    if denied:
        errors.append(
            ValidationIssue(
                code=IssueCode.DENIED_FUNCTION,
                message=f"function(s) not allowed: {', '.join(denied)}",
                hint=_hint(IssueCode.DENIED_FUNCTION),
            )
        )

    unknown = find_unknown_functions(root)
    if unknown:
        errors.append(
            ValidationIssue(
                code=IssueCode.UNKNOWN_FUNCTION,
                message=unknown_function_message(unknown),
                hint=_hint(IssueCode.UNKNOWN_FUNCTION),
            )
        )

    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    tables = _check_tables(root, catalog, ctes, errors)
    columns: set[str] = set()
    _check_columns(root, catalog, ctes, errors, columns)

    if errors:
        return _failed(errors)

    limited, applied = _apply_limit(root, enforce_limit)
    return ValidationResult(
        ok=True,
        normalized_sql=limited.sql(dialect="spark"),
        tables=sorted({catalog.canonical_name(t) for t in tables}),
        columns=sorted(columns),
        limit=enforce_limit,
        limit_added_or_lowered=applied,
    )


def _failed(errors: list[ValidationIssue]) -> ValidationResult:
    return ValidationResult(ok=False, errors=errors)


_HINTS = {
    IssueCode.EMPTY: "Send exactly one SELECT statement.",
    IssueCode.PARSE_ERROR: "Fix the syntax; write Spark SQL.",
    IssueCode.MULTIPLE_STATEMENTS: "Send one statement only; remove extra ';' statements.",
    IssueCode.NOT_SELECT: "Only SELECT (optionally WITH ... SELECT) is allowed; data is read-only.",
    IssueCode.FORBIDDEN_CONSTRUCT: "Remove it: only plain read-only SELECT queries are allowed.",
    IssueCode.PATH_READ: "Query registered tables by name; reading files by path is not allowed.",
    IssueCode.TABLE_FUNCTION: "Only range/explode/posexplode/inline/stack/VALUES work in FROM.",
    IssueCode.DENIED_FUNCTION: "Use plain SQL functions (aggregates, string/date/math functions).",
    IssueCode.UNKNOWN_FUNCTION: (
        "Use a built-in Spark SQL function (see the suggestions); user-defined functions are not "
        "available. A deployment can allow one with register_allowed_functions."
    ),
    IssueCode.RESOURCE_LIMIT: (
        "Make the query smaller: literal generator sizes within the limit, join tables on a key "
        "(cross join only a one-row aggregate), and a modest LIMIT/OFFSET."
    ),
}


def _hint(code: IssueCode) -> str | None:
    return _HINTS.get(code)


def _close(name: str, candidates: Iterable[str]) -> list[str]:
    pool = {c.lower(): c for c in candidates}
    return [pool[m] for m in difflib.get_close_matches(name.lower(), list(pool), n=3, cutoff=0.6)]


def _listing(items: Iterable[str]) -> str:
    items = sorted(items)
    shown = ", ".join(items[:_MAX_LISTED])
    return shown + (f", ... (+{len(items) - _MAX_LISTED} more)" if len(items) > _MAX_LISTED else "")


# -- tables -------------------------------------------------------------------------------
def _table_name(table: exp.Table) -> str:
    # TABLESAMPLE and similar suffixes can leak into the parsed name; use the first token.
    name = table.name or ""
    return name.split()[0].strip("`") if name.strip() else ""


def _real_tables(root: exp.Expr, ctes: set[str]) -> Iterable[exp.Table]:
    for table in root.find_all(exp.Table):
        if table.find_ancestor(exp.Hint) is not None or not isinstance(table.this, exp.Identifier):
            continue
        if not (table.db or table.catalog) and _table_name(table).lower() in ctes:
            continue
        yield table


def _check_tables(
    root: exp.Expr, catalog: SchemaCatalog, ctes: set[str], errors: list[ValidationIssue]
) -> set[str]:
    seen: set[str] = set()
    reported: set[str] = set()
    for table in _real_tables(root, ctes):
        name = _table_name(table)
        if table.db or table.catalog:
            if name.lower() not in reported:
                reported.add(name.lower())
                errors.append(
                    ValidationIssue(
                        code=IssueCode.QUALIFIED_TABLE,
                        message=f"qualified table {table.sql(dialect='spark')} is not supported",
                        hint="Use the bare table name (information_schema is not available: "
                        f"use the describe_schema tool). Available tables: "
                        f"{_listing(catalog.table_names)}",
                    )
                )
            continue
        if catalog.has_table(name):
            seen.add(name.lower())
        elif name.lower() not in reported:
            reported.add(name.lower())
            near = _close(name, catalog.table_names)
            hint = f"Did you mean: {', '.join(near)}? " if near else ""
            errors.append(
                ValidationIssue(
                    code=IssueCode.UNKNOWN_TABLE,
                    message=f"unknown table {name!r}",
                    hint=f"{hint}Available tables: {_listing(catalog.table_names)}",
                )
            )
    return seen


# -- columns ------------------------------------------------------------------------------
# Output columns of a source; ``None`` means "cannot tell" (accept anything).
_Cols = set[str] | None


@dataclass
class _Analysis:
    catalog: SchemaCatalog
    ctes: set[str]
    scopes: dict[int, Scope]
    out_cache: dict[int, _Cols]

    def source_columns(self, source: exp.Table | Scope) -> _Cols:
        if isinstance(source, Scope):
            return self.output_columns(source)
        if isinstance(source.this, exp.Identifier) and not (source.db or source.catalog):
            cols = self.catalog.columns(_table_name(source))
            if cols is not None:
                return {c.lower() for c in cols}
        return None

    def output_columns(self, scope: Scope) -> _Cols:
        key = id(scope)
        if key in self.out_cache:
            return self.out_cache[key]
        self.out_cache[key] = None  # recursion guard
        expr = scope.expression
        result: _Cols
        if isinstance(expr, exp.SetOperation):
            result = (
                self.output_columns(scope.set_operation_scopes[0])
                if scope.set_operation_scopes
                else None
            )
        elif isinstance(expr, exp.Select):
            result = set()
            for sel in expr.selects:
                if isinstance(sel, exp.Star) or (
                    isinstance(sel, exp.Column) and isinstance(sel.this, exp.Star)
                ):
                    qualifier = sel.table if isinstance(sel, exp.Column) else ""
                    expanded = self._expand_star(scope, qualifier)
                    if expanded is None:
                        result = None
                        break
                    result |= expanded
                else:
                    result.add(sel.alias_or_name.lower())
        else:
            result = None
        self.out_cache[key] = result
        return result

    def _expand_star(self, scope: Scope, qualifier: str) -> _Cols:
        sources = (
            {qualifier.lower(): scope.sources[qualifier]}
            if qualifier and qualifier in scope.sources
            else {k.lower(): v for k, v in scope.sources.items()}
        )
        if qualifier and not sources:
            return None
        if _is_open(scope):
            return None
        out: set[str] = set()
        for src in sources.values():
            cols = self.source_columns(src)
            if cols is None:
                return None
            out |= cols
        return out


def _is_open(scope: Scope) -> bool:
    """Scope has FROM items whose columns are unknowable (LATERAL VIEW, TVFs, VALUES, ...)."""
    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return False

    def prune(node: exp.Expr) -> bool:
        return node is not expr and isinstance(node, (exp.Select, exp.SetOperation))

    for node in expr.walk(prune=prune):
        if isinstance(node, (exp.Lateral, exp.Unnest, exp.Values, exp.UDTF)):
            return True
        if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
            return True
    return False


def _owner(node: exp.Expr, scopes: dict[int, Scope]) -> Scope | None:
    cur: exp.Expr | None = node.parent
    while cur is not None:
        if id(cur) in scopes:
            return scopes[id(cur)]
        cur = cur.parent
    return None


def _lambda_params(col: exp.Column) -> set[str]:
    params: set[str] = set()
    cur: exp.Expr | None = col.parent
    while cur is not None:
        if isinstance(cur, exp.Lambda):
            params |= {e.name.lower() for e in cur.expressions}
        cur = cur.parent
    return params


def _check_columns(
    root: exp.Expr,
    catalog: SchemaCatalog,
    ctes: set[str],
    errors: list[ValidationIssue],
    referenced: set[str],
) -> None:
    scope_list = traverse_scope(root)
    scopes = {id(s.expression): s for s in scope_list}
    analysis = _Analysis(catalog, ctes, scopes, {})
    reported: set[tuple[str, str]] = set()

    for col in root.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            continue
        name = col.name
        qualifier = col.table
        scope = _owner(col, scopes)
        if scope is None or name.lower() in _lambda_params(col):
            continue

        chain: list[Scope] = []
        cur: Scope | None = scope
        while cur is not None:
            chain.append(cur)
            cur = cur.parent

        if qualifier:
            _check_qualified(
                col, qualifier, name, chain, analysis, catalog, errors, reported, referenced
            )
        else:
            _check_unqualified(
                col, name, scope, chain, analysis, catalog, errors, reported, referenced
            )


def _find_source(qualifier: str, chain: list[Scope]) -> exp.Table | Scope | None:
    for sc in chain:
        for key, src in sc.sources.items():
            if key.lower() == qualifier.lower():
                return src
    return None


def _record(
    src: exp.Table | Scope, name: str, catalog: SchemaCatalog, referenced: set[str]
) -> None:
    if isinstance(src, exp.Table) and isinstance(src.this, exp.Identifier):
        table = _table_name(src)
        if catalog.has_table(table):
            referenced.add(f"{catalog.canonical_name(table)}.{name}")


def _check_qualified(
    col: exp.Column,
    qualifier: str,
    name: str,
    chain: list[Scope],
    analysis: _Analysis,
    catalog: SchemaCatalog,
    errors: list[ValidationIssue],
    reported: set[tuple[str, str]],
    referenced: set[str],
) -> None:
    src = _find_source(qualifier, chain)
    if src is None:
        # ``s.field`` where ``s`` is a struct column, or a qualifier of an open scope: tolerate.
        return
    cols = analysis.source_columns(src)
    if cols is None:
        return
    if name.lower() in cols:
        _record(src, _canonical(src, name, catalog), catalog, referenced)
        return
    key = (qualifier.lower(), name.lower())
    if key in reported:
        return
    reported.add(key)
    pool = _declared(src, cols, catalog)
    near = _close(name, pool)
    hint = f"Did you mean: {', '.join(f'{qualifier}.{n}' for n in near)}? " if near else ""
    errors.append(
        ValidationIssue(
            code=IssueCode.UNKNOWN_COLUMN,
            message=f"unknown column {qualifier}.{name}",
            hint=f"{hint}Columns of {qualifier}: {_listing(pool)}",
        )
    )


def _check_unqualified(
    col: exp.Column,
    name: str,
    scope: Scope,
    chain: list[Scope],
    analysis: _Analysis,
    catalog: SchemaCatalog,
    errors: list[ValidationIssue],
    reported: set[tuple[str, str]],
    referenced: set[str],
) -> None:
    lname = name.lower()
    open_seen = False
    pool: dict[str, str] = {}
    for sc in chain:
        # Select-list aliases are visible in GROUP BY/HAVING/ORDER BY (and Spark lateral aliases).
        if isinstance(sc.expression, exp.Select) and lname in {
            sel.alias.lower() for sel in sc.expression.selects if isinstance(sel, exp.Alias)
        }:
            return
        if _is_open(sc):
            open_seen = True
        for src in sc.sources.values():
            cols = analysis.source_columns(src)
            if cols is None:
                open_seen = True
                continue
            if lname in cols:
                _record(src, _canonical(src, name, catalog), catalog, referenced)
                return
            for c in _declared(src, cols, catalog):
                pool.setdefault(c.lower(), c)
    if open_seen:
        return
    key = ("", lname)
    if key in reported:
        return
    reported.add(key)
    near = _close(name, pool.values())
    hint = f"Did you mean: {', '.join(near)}? " if near else ""
    errors.append(
        ValidationIssue(
            code=IssueCode.UNKNOWN_COLUMN,
            message=f"unknown column {name!r}",
            hint=f"{hint}Available columns: {_listing(pool.values())}",
        )
    )


def _declared(src: exp.Table | Scope, cols: set[str], catalog: SchemaCatalog) -> list[str]:
    """Columns of ``src`` in declared spelling when it is a catalog table."""
    if isinstance(src, exp.Table):
        declared = catalog.columns(_table_name(src))
        if declared is not None:
            return declared
    return sorted(cols)


def _canonical(src: exp.Table | Scope, name: str, catalog: SchemaCatalog) -> str:
    if isinstance(src, exp.Table):
        for c in catalog.columns(_table_name(src)) or []:
            if c.lower() == name.lower():
                return c
    return name


# -- LIMIT --------------------------------------------------------------------------------
def _apply_limit(root: exp.Expr, limit: int | None) -> tuple[exp.Expr, bool]:
    if limit is None:
        return root, False
    if isinstance(root, exp.Subquery):
        # ``(SELECT ...) ORDER BY ... LIMIT`` shapes: wrapping is always correct.
        wrapped = exp.select("*").from_(root.copy().subquery("q")).limit(limit)
        return wrapped, True
    existing = root.args.get("limit")
    if isinstance(existing, exp.Limit):
        value = existing.expression
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) <= limit:
            return root, False
    if not isinstance(root, (exp.Select, exp.SetOperation)):  # unreachable: guard allows no more
        raise ValueError(f"cannot limit {type(root).__name__}")
    out = root.copy()
    out.set("limit", None)
    return out.limit(limit), True
