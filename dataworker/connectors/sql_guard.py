"""Static read-only check for Spark SQL (second layer; mounts and DB roles are the first).

Allows exactly one statement that is a SELECT (optionally with CTEs, set operations, subqueries).
Rejects DDL/DML, ``INSERT OVERWRITE DIRECTORY``, ``ADD JAR``, ``SET``, UDF registration,
path-based reads such as ``parquet.`/data/x```, table-valued functions other than a small
allowlist, reflection functions and multi-statement input. When ``allowed_tables`` is given,
every table reference must be an unqualified registered view or a CTE defined in the query.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from enum import StrEnum

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.connectors.base import ConnectorError, ErrorKind
from dataworker.connectors.sql_cost import DEFAULT_POLICY, CostPolicy, check_cost
from dataworker.connectors.sql_functions import is_allowed_function, suggest

# Datasource prefixes usable as ``<fmt>.`path```.
_DATASOURCES = (
    "parquet|csv|json|orc|delta|text|avro|binaryfile|jdbc|iceberg|hudi|xml|image|libsvm|org"
)
_PATH_PREFIX = re.compile(rf"^\s*({_DATASOURCES})\s*\.", re.IGNORECASE)


class IssueCode(StrEnum):
    """Machine-readable reason a statement was rejected (stable: the agent keys repairs on it)."""

    EMPTY = "empty"
    PARSE_ERROR = "parse_error"
    MULTIPLE_STATEMENTS = "multiple_statements"
    NOT_SELECT = "not_select"
    FORBIDDEN_CONSTRUCT = "forbidden_construct"
    PATH_READ = "path_read"
    TABLE_FUNCTION = "table_function"
    DENIED_FUNCTION = "denied_function"
    UNKNOWN_TABLE = "unknown_table"
    QUALIFIED_TABLE = "qualified_table"
    UNKNOWN_COLUMN = "unknown_column"
    UNKNOWN_FUNCTION = "unknown_function"
    RESOURCE_LIMIT = "resource_limit"


class GuardError(ConnectorError):
    """``ConnectorError`` that also carries the :class:`IssueCode` (kind stays unchanged)."""

    def __init__(self, kind: ErrorKind, message: str, code: IssueCode) -> None:
        super().__init__(kind, message)
        self.code = code


# Functions that must never run, whatever the dialect: they reach the JVM, the file system,
# the network, other sessions, server configuration, or let a query smuggle in other SQL text.
# Deliberately a deny list on top of a SELECT-only allowlist (it is not the primary control: the
# read-only DB role and the connector mounts are). Names are lower-case.
DENIED_FUNCTIONS = frozenset(
    {
        # Spark: JVM / arbitrary code
        "reflect",
        "java_method",
        "try_reflect",
        "call_function",
        "python_udf",
        "scala_udf",
        # Spark: raise on purpose / report the caller (no data, no place in an analysis)
        "assert_true",
        "raise_error",
        "current_user",
        "session_user",
        # Spark: leak physical file paths / read arbitrary files
        "input_file_name",
        "input_file_block_start",
        "input_file_block_length",
        "read_files",
        # Postgres: file system and large objects
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_ls_logdir",
        "pg_ls_waldir",
        "pg_ls_tmpdir",
        "pg_ls_archive_statusdir",
        "pg_stat_file",
        "pg_file_write",
        "pg_file_rename",
        "pg_file_unlink",
        "lo_import",
        "lo_export",
        "lo_get",
        "lo_put",
        "lo_from_bytea",
        "lo_open",
        "lo_unlink",
        "lo_create",
        "lo_creat",
        "loread",
        "lowrite",
        # Postgres: network / other databases
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_connect_u",
        "dblink_send_query",
        "dblink_get_result",
        "postgres_fdw_handler",
        # Postgres: denial of service, session and server control, side effects
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_switch_wal",
        "pg_create_restore_point",
        "pg_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_xact_lock",
        "pg_try_advisory_lock",
        "pg_notify",
        "set_config",
        "nextval",
        "setval",
        # Postgres: execute SQL text passed as a string (bypasses the static check)
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "query_to_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "table_to_xml",
        "database_to_xml",
        "schema_to_xml",
    }
)

# Table-valued functions allowed in FROM (anything else, e.g. read_files, is rejected).
_ALLOWED_TVFS = frozenset({"range", "explode", "posexplode", "inline", "stack", "values"})
_ALLOWED_TVF_NODES = (exp.Explode, exp.Inline, exp.Values, exp.Unnest)

_ROOTS = (exp.Select, exp.SetOperation, exp.Subquery)

# Statement nodes that sqlglot also parses *inside* a query (for example the body of a CTE:
# ``WITH x AS (CACHE TABLE t) SELECT * FROM x``). Spark's own parser rejects those shapes, but the
# guard must not depend on that parser difference, so none of them may appear anywhere in the tree.
_STATEMENT_NODE_NAMES = (
    "Describe",
    "Cache",
    "Uncache",
    "Refresh",
    "Analyze",
    "LoadData",
    "Kill",
    "Commit",
    "Rollback",
    "Transaction",
    "Pragma",
    "Copy",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Declare",
    "Export",
    "Attach",
    "Detach",
    "Install",
    "Comment",
    "Execute",
    "Directory",
)
_STATEMENT_NODES: tuple[type[exp.Expr], ...] = tuple(
    getattr(exp, n) for n in _STATEMENT_NODE_NAMES if hasattr(exp, n)
)


_MAX_LISTED_TABLES = 30


def _known_tables(tables: Iterable[str] | None) -> str:
    """ "; known tables: a, b, c" (capped), or nothing when no table list is configured."""
    if tables is None:
        return ""
    names = sorted(tables)
    if not names:
        return ""
    shown = ", ".join(names[:_MAX_LISTED_TABLES])
    more = (
        f", ... (+{len(names) - _MAX_LISTED_TABLES} more)"
        if len(names) > _MAX_LISTED_TABLES
        else ""
    )
    return f"; known tables: {shown}{more}"


def _violation(message: str, code: IssueCode = IssueCode.FORBIDDEN_CONSTRUCT) -> GuardError:
    return GuardError(ErrorKind.READ_ONLY_VIOLATION, message, code)


def function_name(node: exp.Expr) -> str | None:
    """Lower-case SQL name of a function call node, or ``None`` for non-functions.

    sqlglot maps well-known functions to typed nodes and keeps the rest as ``Anonymous``;
    the deny list must see both, so it cannot look at ``Anonymous`` alone.
    """
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    if isinstance(node, exp.Func):
        return node.sql_name().lower()
    return None


def find_denied_functions(root: exp.Expr) -> list[str]:
    """Names (sorted, unique) of denied functions called anywhere under ``root``."""
    found = {n for node in root.walk() if (n := function_name(node)) in DENIED_FUNCTIONS}
    return sorted(found)


def find_unknown_functions(root: exp.Expr) -> list[str]:
    """Names (sorted, unique) of calls outside the allowlist (see ``sql_functions``).

    Functions sqlglot has a typed node for are Spark/ANSI built-ins by construction; the calls
    that stay ``Anonymous`` (UDFs, other dialects, typos, built-ins without a node) are checked
    against the allowlist. A qualified call (``db.fn(x)``) is always unknown.
    """
    found: set[str] = set()
    for node in root.walk():
        if not isinstance(node, exp.Anonymous) or node.find_ancestor(exp.Hint) is not None:
            continue
        name = str(node.name).lower()
        if name in DENIED_FUNCTIONS:
            continue  # reported as denied, not as unknown
        qualified = isinstance(node.parent, exp.Dot) and node.parent.expression is node
        if qualified or not is_allowed_function(name):
            found.add(f"{'<qualified>.' if qualified else ''}{name}")
    return sorted(found)


def unknown_function_message(names: list[str]) -> str:
    parts = []
    for n in names:
        close = suggest(n.rsplit(".", 1)[-1])
        parts.append(n + (f" (did you mean {', '.join(close)}?)" if close else ""))
    return "unknown function(s): " + ", ".join(parts)


def validate_select_only(
    sql: str,
    *,
    allowed_tables: Collection[str] | None = None,
    cost_policy: CostPolicy | None = DEFAULT_POLICY,
) -> str:
    """Return the normalized single SELECT statement or raise ``ConnectorError``.

    Raises ``READ_ONLY_VIOLATION`` for anything outside the allowlist and ``INVALID_QUERY``
    for input that does not parse.
    """
    root = parse_select_only(sql, allowed_tables=allowed_tables, cost_policy=cost_policy)
    return root.sql(dialect="spark")


def parse_select_only(
    sql: str,
    *,
    allowed_tables: Collection[str] | None = None,
    check_functions: bool = True,
    cost_policy: CostPolicy | None = DEFAULT_POLICY,
) -> exp.Expr:
    """Parse ``sql`` and return its root if it is a single read-only SELECT, else raise.

    Raises :class:`GuardError` (a ``ConnectorError``) carrying an :class:`IssueCode`.
    ``check_functions=False`` leaves the deny list to the caller (the validator reports every
    denied or unknown function at once with the other problems). ``cost_policy=None`` turns the
    static cost/shape check (``sql_cost``) off.
    """
    if not sql or not sql.strip():
        raise GuardError(ErrorKind.INVALID_QUERY, "empty query", IssueCode.EMPTY)
    try:
        statements = [s for s in sqlglot.parse(sql, read="spark") if s is not None]
    except SqlglotError as exc:
        raise GuardError(
            ErrorKind.INVALID_QUERY, f"cannot parse query: {exc}", IssueCode.PARSE_ERROR
        ) from exc
    if not statements:
        raise GuardError(ErrorKind.INVALID_QUERY, "empty query", IssueCode.EMPTY)
    if len(statements) > 1:
        raise _violation("multiple statements are not allowed", IssueCode.MULTIPLE_STATEMENTS)

    root = statements[0]
    if not isinstance(root, _ROOTS):
        kind = type(root).__name__.upper()
        extra = ""
        if isinstance(root, (exp.Command, exp.Describe, exp.Show)):
            extra = (
                " (SHOW, DESCRIBE and EXPLAIN do not run here: use the describe_schema tool to "
                f"list tables and columns{_known_tables(allowed_tables)})"
            )
        raise _violation(f"only SELECT is allowed, got {kind}{extra}", IssueCode.NOT_SELECT)
    if isinstance(root, exp.Subquery) and not isinstance(
        root.unnest(), (exp.Select, exp.SetOperation)
    ):
        raise _violation("only SELECT is allowed", IssueCode.NOT_SELECT)

    allowed = {t.lower() for t in allowed_tables} if allowed_tables is not None else None
    ctes = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}

    for node in root.walk():
        if isinstance(
            node,
            (
                exp.Command,
                exp.Into,
                exp.Insert,
                exp.Create,
                exp.Set,
                exp.Use,
                exp.Lock,
                exp.Delete,
                exp.Update,
                exp.Merge,
                exp.Drop,
                exp.Alter,
                *_STATEMENT_NODES,
            ),
        ):
            raise _violation(f"{type(node).__name__.upper()} is not allowed")
        fn = function_name(node)
        if check_functions and fn in DENIED_FUNCTIONS:
            raise _violation(f"function {fn} is not allowed", IssueCode.DENIED_FUNCTION)
        if isinstance(node, exp.Table) and node.find_ancestor(exp.Hint) is None:
            _check_table(node, allowed, ctes)

    if check_functions and (unknown := find_unknown_functions(root)):
        raise GuardError(
            ErrorKind.INVALID_QUERY, unknown_function_message(unknown), IssueCode.UNKNOWN_FUNCTION
        )
    if cost_policy is not None and (problem := check_cost(root, cost_policy)) is not None:
        raise _violation(problem, IssueCode.RESOURCE_LIMIT)
    return root


def _check_table(table: exp.Table, allowed: set[str] | None, ctes: set[str]) -> None:
    source = table.this
    if isinstance(source, exp.Anonymous):
        if str(source.name).lower() in DENIED_FUNCTIONS:
            raise _violation(f"function {source.name} is not allowed", IssueCode.DENIED_FUNCTION)
        if str(source.name).lower() not in _ALLOWED_TVFS:
            raise _violation(
                f"table function {source.name} is not allowed", IssueCode.TABLE_FUNCTION
            )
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
        raise _violation("path-based reads are not allowed", IssueCode.PATH_READ)
    if allowed is None:
        return
    if table.db or table.catalog:
        raise _violation(
            f"qualified table {table.sql(dialect='spark')} is not allowed (no information_schema "
            f"or schema-qualified names: use a bare table name{_known_tables(allowed)} or the "
            "describe_schema tool)",
            IssueCode.QUALIFIED_TABLE,
        )
    # TABLESAMPLE and similar suffixes can leak into the parsed name; use the first token.
    base = name.split()[0].strip("`").lower() if name.strip() else ""
    if base not in allowed and base not in ctes:
        raise _violation(
            f"unknown table {base!r}{_known_tables(allowed)}; use the describe_schema tool",
            IssueCode.UNKNOWN_TABLE,
        )
