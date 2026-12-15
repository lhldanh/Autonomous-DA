"""Static read-only check for Spark SQL (second layer; mounts and DB roles are the first).

Allows exactly one statement that is a SELECT (optionally with CTEs, set operations, subqueries).
Rejects DDL/DML, ``INSERT OVERWRITE DIRECTORY``, ``ADD JAR``, ``SET``, UDF registration,
path-based reads such as ``parquet.`/data/x```, table-valued functions other than a small
allowlist, reflection functions and multi-statement input. When ``allowed_tables`` is given,
every table reference must be an unqualified registered view or a CTE defined in the query.
"""

from __future__ import annotations

import re
from collections.abc import Collection

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.connectors.base import ConnectorError, ErrorKind

# Datasource prefixes usable as ``<fmt>.`path```.
_DATASOURCES = (
    "parquet|csv|json|orc|delta|text|avro|binaryfile|jdbc|iceberg|hudi|xml|image|libsvm|org"
)
_PATH_PREFIX = re.compile(rf"^\s*({_DATASOURCES})\s*\.", re.IGNORECASE)

# Functions that can reach the JVM or arbitrary code.
_DENIED_FUNCTIONS = frozenset(
    {"reflect", "java_method", "try_reflect", "call_function", "python_udf", "scala_udf"}
)
# Table-valued functions allowed in FROM (anything else, e.g. read_files, is rejected).
_ALLOWED_TVFS = frozenset({"range", "explode", "posexplode", "inline", "stack", "values"})
_ALLOWED_TVF_NODES = (exp.Explode, exp.Inline, exp.Values, exp.Unnest)

_ROOTS = (exp.Select, exp.SetOperation, exp.Subquery)


def _violation(message: str) -> ConnectorError:
    return ConnectorError(ErrorKind.READ_ONLY_VIOLATION, message)


def validate_select_only(sql: str, *, allowed_tables: Collection[str] | None = None) -> str:
    """Return the normalized single SELECT statement or raise ``ConnectorError``.

    Raises ``READ_ONLY_VIOLATION`` for anything outside the allowlist and ``INVALID_QUERY``
    for input that does not parse.
    """
    if not sql or not sql.strip():
        raise ConnectorError(ErrorKind.INVALID_QUERY, "empty query")
    try:
        statements = [s for s in sqlglot.parse(sql, read="spark") if s is not None]
    except SqlglotError as exc:
        raise ConnectorError(ErrorKind.INVALID_QUERY, f"cannot parse query: {exc}") from exc
    if not statements:
        raise ConnectorError(ErrorKind.INVALID_QUERY, "empty query")
    if len(statements) > 1:
        raise _violation("multiple statements are not allowed")

    root = statements[0]
    if not isinstance(root, _ROOTS):
        raise _violation(f"only SELECT is allowed, got {type(root).__name__.upper()}")
    if isinstance(root, exp.Subquery) and not isinstance(
        root.unnest(), (exp.Select, exp.SetOperation)
    ):
        raise _violation("only SELECT is allowed")

    allowed = {t.lower() for t in allowed_tables} if allowed_tables is not None else None
    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}

    for node in root.walk():
        if isinstance(node, (exp.Command, exp.Into, exp.Insert, exp.Create, exp.Set, exp.Use)):
            raise _violation(f"{type(node).__name__.upper()} is not allowed")
        if isinstance(node, exp.Anonymous) and str(node.name).lower() in _DENIED_FUNCTIONS:
            raise _violation(f"function {node.name} is not allowed")
        if isinstance(node, exp.Table) and node.find_ancestor(exp.Hint) is None:
            _check_table(node, allowed, ctes)

    return root.sql(dialect="spark")


def _check_table(table: exp.Table, allowed: set[str] | None, ctes: set[str]) -> None:
    source = table.this
    if isinstance(source, exp.Anonymous):
        if str(source.name).lower() not in _ALLOWED_TVFS:
            raise _violation(f"table function {source.name} is not allowed")
        return
    if isinstance(source, _ALLOWED_TVF_NODES):
        return
    if source is not None and not isinstance(source, exp.Identifier):
        raise _violation("unsupported table expression")

    name = table.name or ""
    if (
        _PATH_PREFIX.match(name)
        or "/" in name
        or "\\" in name
        or table.db.lower() in _DATASOURCES.split("|")
        or table.catalog.lower() in _DATASOURCES.split("|")
    ):
        raise _violation("path-based reads are not allowed")
    if allowed is None:
        return
    if table.db or table.catalog:
        raise _violation(f"qualified table {table.sql(dialect='spark')} is not allowed")
    # TABLESAMPLE and similar suffixes can leak into the parsed name; use the first token.
    base = name.split()[0].strip("`").lower() if name.strip() else ""
    if base not in allowed and base not in ctes:
        raise _violation(f"unknown table {base!r}")
