"""Failure classes for ``execute_python`` runs and the pre-flight AST gate (additive helpers).

Pure and cheap: no model calls, no I/O. The mapping from class to repair strategy is the single
input of the Python repair loop (``dataworker/repair/python_repair.py``); the table is documented
in ``docs/sandbox.md``. A class is *repairable* when a model can plausibly fix it by changing the
code. Policy violations, timeouts and memory limits are never repairable: re-running the same
code cannot help, and a model must not be encouraged to keep probing a wall.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from dataworker.sandbox.base import ErrorKind


class PythonFailure(StrEnum):
    SYNTAX_ERROR = "syntax_error"
    REFERENCE_ERROR = "reference_error"  # NameError, AttributeError, KeyError, missing column
    DTYPE_SHAPE = "dtype_shape"  # dtype / schema / shape mismatch
    IMPORT_NOT_ALLOWED = "import_not_allowed"  # a module outside the allowlist
    POLICY_VIOLATION = "policy_violation"  # forbidden operation (AST gate or sandbox)
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    OUTPUT_TOO_LARGE = "output_too_large"
    EMPTY_INPUT = "empty_input"  # the input artifact has no rows
    INVALID_DATA = "invalid_data"  # a statistics tool rejected the data (too few rows, ...)
    RUNTIME_OTHER = "runtime_other"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class FailureClassification:
    failure: PythonFailure
    repairable: bool
    strategy: str  # what to tell the model (repairable) or the investigator (not repairable)


_STRATEGY: dict[PythonFailure, tuple[bool, str]] = {
    PythonFailure.SYNTAX_ERROR: (
        True,
        "Fix the syntax error (brackets, quotes, indentation, colons); change nothing else.",
    ),
    PythonFailure.REFERENCE_ERROR: (
        True,
        "A name, attribute or column does not exist. Use only the column names and dtypes in "
        "the input schema, define every variable before use, and use polars API names.",
    ),
    PythonFailure.DTYPE_SHAPE: (
        True,
        "A dtype or shape does not match. Cast explicitly (e.g. pl.col('x').cast(pl.Float64, "
        "strict=False)), check the schema dtypes, and align lengths before combining.",
    ),
    PythonFailure.IMPORT_NOT_ALLOWED: (
        True,
        "That module is not available. Use polars (`pl`, already imported) and the standard "
        "library (math, statistics, json, re, datetime, collections, itertools, ...) only.",
    ),
    PythonFailure.POLICY_VIOLATION: (
        False,
        "The code tried something the sandbox forbids (files, network, processes, "
        "introspection). It is not retried. Use only polars and the standard library on the "
        "provided inputs.",
    ),
    PythonFailure.TIMEOUT: (
        False,
        "The code ran out of time and is not retried as is. Aggregate or sample the input "
        "first (in SQL), then pass the smaller artifact.",
    ),
    PythonFailure.MEMORY_LIMIT: (
        False,
        "The code ran out of memory and is not retried as is. Aggregate or sample the input "
        "first (in SQL), select only the needed columns, then pass the smaller artifact.",
    ),
    PythonFailure.OUTPUT_TOO_LARGE: (
        True,
        "The output was too large. Print far less (counts, summaries) and save fewer or smaller "
        "files; aggregate before save_table.",
    ),
    PythonFailure.EMPTY_INPUT: (
        False,
        "An input artifact has no rows, so no code change can help. Check the query that "
        "produced it (filters, dates, joins) and re-run it first.",
    ),
    PythonFailure.INVALID_DATA: (
        False,
        "The data is not suitable for this analysis (too few rows, no variation, too many "
        "categories). Change the query that produced the artifact.",
    ),
    PythonFailure.RUNTIME_OTHER: (
        True,
        "The code raised an error. Read the traceback and fix the cause with a minimal change.",
    ),
    PythonFailure.BACKEND_UNAVAILABLE: (False, "The code sandbox is not available right now."),
    PythonFailure.CANCELLED: (False, "The investigation was cancelled."),
}


def classification(failure: PythonFailure) -> FailureClassification:
    repairable, strategy = _STRATEGY[failure]
    return FailureClassification(failure, repairable, strategy)


_SYNTAX = re.compile(r"\b(SyntaxError|IndentationError|TabError)\b")
_IMPORT = re.compile(r"\b(ModuleNotFoundError|ImportError)\b|No module named")
_REFERENCE = re.compile(
    r"\b(NameError|UnboundLocalError|AttributeError|KeyError|ColumnNotFoundError"
    r"|SchemaFieldNotFoundError)\b|unable to find column|not found:|has no attribute"
)
_DTYPE = re.compile(
    r"\b(ComputeError|SchemaError|InvalidOperationError|ShapeError|DuplicateError"
    r"|TypeError|ValueError|OverflowError|InvalidOperation)\b|dtype|shape|cannot be cast"
)
_EMPTYISH = re.compile(
    r"\b(IndexError|ZeroDivisionError|StatisticsError|NoDataError)\b|empty|no rows|zero rows",
    re.IGNORECASE,
)

_KIND_CLASS = {
    ErrorKind.TIMEOUT: PythonFailure.TIMEOUT,
    ErrorKind.OOM: PythonFailure.MEMORY_LIMIT,
    ErrorKind.OUTPUT_TOO_LARGE: PythonFailure.OUTPUT_TOO_LARGE,
    ErrorKind.POLICY_VIOLATION: PythonFailure.POLICY_VIOLATION,
    ErrorKind.BACKEND_UNAVAILABLE: PythonFailure.BACKEND_UNAVAILABLE,
    ErrorKind.CANCELLED: PythonFailure.CANCELLED,
}


def classify_python_failure(
    kind: ErrorKind, text: str = "", *, input_rows: Collection[int] = ()
) -> FailureClassification:
    """Class of one failed sandbox run. ``text`` is the traceback tail (runtime errors only);
    ``input_rows`` are the row counts of the input artifacts (an empty one explains a failure
    that is not about names or syntax)."""
    mapped = _KIND_CLASS.get(kind)
    if mapped is not None:
        return classification(mapped)
    if _SYNTAX.search(text):
        return classification(PythonFailure.SYNTAX_ERROR)
    if _IMPORT.search(text):
        return classification(PythonFailure.IMPORT_NOT_ALLOWED)
    if _REFERENCE.search(text) and not _DTYPE.search(text.split("\n")[-1] if text else ""):
        return classification(PythonFailure.REFERENCE_ERROR)
    if any(n == 0 for n in input_rows) and (_EMPTYISH.search(text) or _DTYPE.search(text)):
        return classification(PythonFailure.EMPTY_INPUT)
    if _DTYPE.search(text):
        return classification(PythonFailure.DTYPE_SHAPE)
    return classification(PythonFailure.RUNTIME_OTHER)


# -- AST gate ---------------------------------------------------------------------------------

ALLOWED_MODULES = frozenset(
    {
        "polars", "math", "statistics", "json", "re", "datetime", "collections", "itertools",
        "functools", "decimal", "fractions", "random", "string", "typing", "dataclasses",
        "operator", "numbers", "enum", "heapq", "bisect", "textwrap", "calendar", "copy",
        "zoneinfo", "unicodedata", "abc", "contextlib", "time", "__future__",
    }
)  # fmt: skip
FORBIDDEN_MODULES = frozenset(
    {
        "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "importlib",
        "builtins", "multiprocessing", "threading", "signal", "pickle", "marshal", "shelve",
        "requests", "urllib", "http", "ftplib", "smtplib", "ssl", "asyncio", "select",
        "tempfile", "glob", "io", "gc", "inspect", "code", "codeop", "runpy", "pty",
        "webbrowser", "sqlite3", "resource", "posix", "nt", "fcntl", "mmap", "_thread",
    }
)  # fmt: skip
FORBIDDEN_CALLS = frozenset(
    {
        "eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "exit", "quit",
        "globals", "locals", "vars", "memoryview", "help",
    }
)  # fmt: skip
_REFLECTION = frozenset({"getattr", "setattr", "delattr"})
_ALLOWED_DUNDER = frozenset({"__name__", "__doc__", "__len__", "__init__"})
# Re-exports of dangerous modules on allowed ones (``typing.sys``, ``random._os``, ``pl.io``) and
# string based attribute lookup (``operator.attrgetter('__class__')``) reach the same objects the
# name checks above refuse, so the names themselves are refused as attributes and import targets.
_SENSITIVE_ATTRS = FORBIDDEN_MODULES - {"select", "code", "signal", "resource", "http", "glob"}
_BY_NAME_LOOKUPS = frozenset({"attrgetter", "methodcaller"})
_NAMEDTUPLE_HELPERS = frozenset({"_replace", "_asdict", "_fields", "_make", "_field_defaults"})
_DUNDER_IN_STRING = re.compile(r"__[A-Za-z][A-Za-z0-9_]*__")
_ALLOWED_DUNDER_STRINGS = _ALLOWED_DUNDER | {"__main__"}


@dataclass(frozen=True, slots=True)
class GateViolation:
    failure: PythonFailure
    detail: str


def _dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _private(name: str) -> bool:
    return name.startswith("_") and not _dunder(name) and name not in _NAMEDTUPLE_HELPERS


def check_code(code: str) -> list[GateViolation]:
    """Static pre-flight check of model-written code; empty list means it may run.

    A pre-filter, not the boundary: the sandbox still enforces everything at run time. It exists
    so that a rewritten program is inspected *before* it is run, and so that obviously hostile
    code never reaches a backend. Violations carry a class: ``SYNTAX_ERROR``,
    ``IMPORT_NOT_ALLOWED`` (a module that is merely unavailable, e.g. pandas) or
    ``POLICY_VIOLATION`` (a forbidden module, call or introspection)."""
    try:
        tree = ast.parse(code, filename="<sandbox>")
    except SyntaxError as exc:
        return [
            GateViolation(PythonFailure.SYNTAX_ERROR, f"SyntaxError: {exc.msg} (line {exc.lineno})")
        ]
    except (ValueError, RecursionError, MemoryError):
        return [GateViolation(PythonFailure.SYNTAX_ERROR, "SyntaxError: the code cannot be parsed")]
    found: list[GateViolation] = []

    def module(name: str, line: int) -> None:
        top = name.split(".")[0]
        if top in FORBIDDEN_MODULES:
            found.append(
                GateViolation(PythonFailure.POLICY_VIOLATION, f"import of '{top}' (line {line})")
            )
        elif top not in ALLOWED_MODULES:
            found.append(
                GateViolation(PythonFailure.IMPORT_NOT_ALLOWED, f"import of '{top}' (line {line})")
            )

    def policy(detail: str) -> None:
        found.append(GateViolation(PythonFailure.POLICY_VIOLATION, detail))

    def submodules(name: str, line: int) -> None:
        for part in name.split(".")[1:]:
            if part in _SENSITIVE_ATTRS or _private(part):
                policy(f"import of submodule '{part}' (line {line})")

    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}

    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                module(alias.name, line)
                submodules(alias.name, line)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                found.append(
                    GateViolation(PythonFailure.POLICY_VIOLATION, f"relative import (line {line})")
                )
            else:
                module(node.module or "", line)
                submodules(node.module or "", line)
                for alias in node.names:
                    if alias.name in _SENSITIVE_ATTRS or _private(alias.name):
                        policy(f"import of '{alias.name}' (line {line})")
                    elif alias.name in _BY_NAME_LOOKUPS:
                        policy(f"import of {alias.name} (line {line})")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn in FORBIDDEN_CALLS:
                found.append(
                    GateViolation(PythonFailure.POLICY_VIOLATION, f"call to {fn}() (line {line})")
                )
            elif fn in _REFLECTION:
                attr = node.args[1] if len(node.args) > 1 else None
                literal = isinstance(attr, ast.Constant) and isinstance(attr.value, str)
                if not literal or _dunder(str(getattr(attr, "value", ""))):
                    found.append(
                        GateViolation(
                            PythonFailure.POLICY_VIOLATION, f"dynamic {fn}() (line {line})"
                        )
                    )
        elif isinstance(node, ast.Attribute) and (
            (_dunder(node.attr) and node.attr not in _ALLOWED_DUNDER)
            or _private(node.attr)
            or node.attr in _SENSITIVE_ATTRS
            or node.attr in _BY_NAME_LOOKUPS
        ):
            policy(f"attribute {node.attr} (line {line})")
        elif isinstance(node, ast.Name) and _dunder(node.id) and node.id not in _ALLOWED_DUNDER:
            policy(f"name {node.id} (line {line})")
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in FORBIDDEN_CALLS | _REFLECTION
            and id(node) not in called
        ):  # an alias or a callback (``g = getattr``, ``map(eval, ...)``): the call is not seen
            policy(f"reference to {node.id} (line {line})")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(
                m not in _ALLOWED_DUNDER_STRINGS for m in _DUNDER_IN_STRING.findall(node.value)
            )
        ):
            policy(f"dunder name in a string (line {line})")
    return found


def gate_class(violations: list[GateViolation]) -> PythonFailure | None:
    """The worst class among violations (policy > import > syntax), or None."""
    for failure in (
        PythonFailure.POLICY_VIOLATION,
        PythonFailure.IMPORT_NOT_ALLOWED,
        PythonFailure.SYNTAX_ERROR,
    ):
        if any(v.failure is failure for v in violations):
            return failure
    return None
