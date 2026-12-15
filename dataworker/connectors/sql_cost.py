"""Static cost/shape check for read-only SELECTs (SEC-05): reject queries whose *text* already
shows they will generate or combine an absurd number of rows, before anything is executed.

What it catches (all decidable without data):

* row generators with a literal size over the bound: ``range(1e12)``, ``sequence(1, 2e9)``,
  ``explode(sequence(...))``, ``array_repeat(x, 2e9)``;
* string blow-ups with a literal size over the bound: ``repeat('a', 2e9)``, ``lpad``/``rpad``,
  ``space``;
* cross joins (``CROSS JOIN``, comma joins without a linking WHERE, ``JOIN`` without ``ON``,
  ``ON 1 = 1``) unless one side is provably a single row (a scalar aggregate, ``LIMIT 1``, a one
  row ``VALUES``, a ``range`` of at most one row), which is the normal "compare to the overall
  figure" pattern;
* an absurd ``LIMIT`` or ``OFFSET`` literal.

What it cannot catch, and is left to the execution budget (executor timeout, row cap, the cost
gate on the dry-run plan, Spark's own limits): sizes that depend on data (``sequence(min_d,
max_d)``, ``explode(col)``), generators whose bounds are not literals (date ranges, expressions the
folder cannot evaluate), many-to-many equi-joins that multiply rows, and a join predicate that
exists but is useless. A cross or comma join counts as linked when the WHERE compares columns of two
different relations; that is a heuristic, not a proof.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sqlglot import exp


@dataclass(frozen=True)
class CostPolicy:
    max_generated_rows: int = 1_000_000  # range / sequence / array_repeat
    max_repeat_times: int = 1_000_000  # repeat(s, n), space(n), lpad/rpad length
    max_string_chars: int = 10_000_000  # repeat(literal, n): len(literal) * n
    max_limit: int = 1_000_000
    max_offset: int = 10_000_000
    check_joins: bool = True


DEFAULT_POLICY = CostPolicy()

_MAX_FOLD = 1e30


def fold_number(node: exp.Expr | None) -> float | None:
    """Value of a constant numeric expression (literals, signs, + - * / **, casts, ``power``),
    or ``None`` if it is not constant or not numeric."""
    if node is None:
        return None
    if isinstance(node, exp.Paren):
        return fold_number(node.this)
    if isinstance(node, (exp.Cast, exp.TryCast)):
        return fold_number(node.this)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return None
        try:
            return float(node.this)
        except ValueError:
            return None
    if isinstance(node, exp.Neg):
        v = fold_number(node.this)
        return -v if v is not None else None
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Pow)):
        a, b = fold_number(node.this), fold_number(node.expression)
        if a is None or b is None:
            return None
        try:
            if isinstance(node, exp.Add):
                r = a + b
            elif isinstance(node, exp.Sub):
                r = a - b
            elif isinstance(node, exp.Mul):
                r = a * b
            elif isinstance(node, exp.Div):
                r = a / b
            else:
                r = a**b
        except (ZeroDivisionError, OverflowError, ValueError):
            return None
        return r if isinstance(r, float) and abs(r) < _MAX_FOLD else None
    return None


def _count(start: float, end: float, step: float) -> float:
    if step == 0:
        return math.inf
    n = (end - start) / step
    return max(math.floor(n) + 1, 0) if n >= 0 else 0


def _series_rows(node: exp.Expr) -> float | None:
    """Rows produced by ``range`` / ``sequence`` with literal bounds (``None``: unknown)."""
    if isinstance(node, exp.GenerateSeries):
        args = [node.args.get("start"), node.args.get("end"), node.args.get("step")]
        exclusive = bool(node.args.get("is_end_exclusive"))
    else:  # range(end) | range(start, end[, step[, partitions]])
        a = list(node.expressions)
        if not 1 <= len(a) <= 4:
            return None
        args = (
            [exp.Literal.number(0), a[0], None]
            if len(a) == 1
            else [a[0], a[1], a[2] if len(a) > 2 else None]
        )
        exclusive = True
    start, end = fold_number(args[0]), fold_number(args[1])
    if start is None or end is None:
        return None
    if args[2] is not None:
        step = fold_number(args[2])
        if step is None:
            return None
    else:  # sequence() counts down when end < start; range() always steps by 1
        step = -1.0 if isinstance(node, exp.GenerateSeries) and end < start else 1.0
    n = _count(start, end, step)
    if exclusive and n > 0 and start + (n - 1) * step == end:
        n -= 1
    return n


def _is_range(node: exp.Expr) -> bool:
    return isinstance(node, exp.Anonymous) and str(node.name).lower() == "range"


def _single_row(src: exp.Expr, ctes: dict[str, exp.Expr]) -> bool:
    """True if the relation provably has at most one row."""
    if isinstance(src, exp.Table):
        this = src.this
        if _is_range(this) or isinstance(this, exp.GenerateSeries):
            rows = _series_rows(this)
            return rows is not None and rows <= 1
        if isinstance(this, exp.Values):
            return len(this.expressions) <= 1
        if isinstance(this, exp.Identifier) and not src.db:
            body = ctes.get(src.name.lower())
            return body is not None and _single_row(body, ctes)
        return False
    if isinstance(src, exp.Subquery):
        return _single_row(src.unnest(), ctes)
    if isinstance(src, exp.Values):
        return len(src.expressions) <= 1
    if isinstance(src, exp.Select):
        limit = src.args.get("limit")
        if limit is not None and (v := fold_number(limit.expression)) is not None and v <= 1:
            return True
        if src.args.get("group") or src.args.get("distinct") or src.args.get("windows"):
            return False
        return bool(src.expressions) and all(
            e.find(exp.AggFunc) is not None or fold_number(e.unalias()) is not None
            for e in src.expressions
        )
    return False


def _qualifiers(node: exp.Expr) -> set[str]:
    return {c.table.lower() for c in node.find_all(exp.Column) if c.table}


def _has_link(where: exp.Expr | None) -> bool:
    """WHERE has a comparison between columns of two different relations."""
    if where is None:
        return False
    for cmp in where.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NullSafeEQ):
        left, right = _qualifiers(cmp.this), _qualifiers(cmp.expression)
        if left and right and left != right:
            return True
    return False


def _check_join(
    join: exp.Join,
    select: exp.Select,
    ctes: dict[str, exp.Expr],
) -> str | None:
    if join.args.get("method") == "NATURAL" or join.args.get("using"):
        return None
    if isinstance(join.this, exp.Lateral):
        return None
    on = join.args.get("on")
    if on is not None and join.kind != "CROSS" and on.find(exp.Column) is not None:
        return None
    # cross-like: CROSS JOIN, JOIN without ON, comma join, or an ON that names no column
    if _single_row(join.this, ctes):
        return None
    from_ = select.args.get("from_")
    others = [s for s in ([from_.this] if from_ is not None else [])]
    others += [j.this for j in select.args.get("joins") or [] if j is not join]
    if len(others) == 1 and _single_row(others[0], ctes):
        return None
    # a comma join is parsed as a CROSS JOIN; a WHERE linking the relations makes it an inner join
    if _has_link(select.args.get("where")):
        return None
    what = "CROSS JOIN" if join.kind == "CROSS" else "a join with no predicate linking the tables"
    return (
        f"{what} of two relations that are not single-row can multiply the row count; "
        "join on a key, or cross join only a one-row aggregate"
    )


def check_cost(root: exp.Expr, policy: CostPolicy = DEFAULT_POLICY) -> str | None:
    """A message describing the first cost/shape problem found under ``root``, or ``None``."""
    ctes = {c.alias_or_name.lower(): c.this for c in root.find_all(exp.CTE)}
    for node in root.walk():
        if node.find_ancestor(exp.Hint) is not None:
            continue
        if isinstance(node, exp.GenerateSeries) or _is_range(node):
            rows = _series_rows(node)
            if rows is not None and rows > policy.max_generated_rows:
                return (
                    f"generator would produce about {rows:.3g} rows; the limit is "
                    f"{policy.max_generated_rows:,}"
                )
            if _is_range(node) and rows is None and isinstance(node.parent, exp.Table):
                return (
                    "range() needs literal numeric bounds (at most "
                    f"{policy.max_generated_rows:,} rows)"
                )
        elif isinstance(node, exp.Anonymous) and str(node.name).lower() == "array_repeat":
            n = fold_number(node.expressions[1]) if len(node.expressions) == 2 else None
            if n is not None and n > policy.max_generated_rows:
                return f"array_repeat count {n:.3g} is over {policy.max_generated_rows:,}"
        elif isinstance(node, exp.Repeat):
            n = fold_number(node.args.get("times"))
            text = node.this
            if n is not None and n > policy.max_repeat_times:
                return f"repeat count {n:.3g} is over {policy.max_repeat_times:,}"
            if n is not None and isinstance(text, exp.Literal) and text.is_string:
                size = n * max(len(text.name), 1)
                if size > policy.max_string_chars:
                    return f"repeat would build a {size:.3g}-character string"
        elif isinstance(node, (exp.Space, exp.Pad)):
            n = fold_number(node.this if isinstance(node, exp.Space) else node.expression)
            if n is not None and n > policy.max_repeat_times:
                return f"string length {n:.3g} is over {policy.max_repeat_times:,}"
        elif isinstance(node, exp.Limit):
            n = fold_number(node.expression)
            if n is not None and n > policy.max_limit:
                return f"LIMIT {n:.0f} is over {policy.max_limit:,}"
        elif isinstance(node, exp.Offset):
            n = fold_number(node.expression)
            if n is not None and n > policy.max_offset:
                return f"OFFSET {n:.0f} is over {policy.max_offset:,}"
        elif isinstance(node, exp.Select) and policy.check_joins:
            for join in node.args.get("joins") or []:
                if (msg := _check_join(join, node, ctes)) is not None:
                    return msg
    return None
