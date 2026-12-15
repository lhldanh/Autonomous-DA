"""Declared-type driven coercion of connector cells (the single place that does it).

Connectors return DECIMAL (and anything JSON cannot carry exactly) as a string so their boundary
stays JSON-safe. Everything downstream (Parquet artifacts, verification, stats, reports) wants
numbers. The conversion is driven ONLY by the column's declared ``data_type``, never by sniffing
the cell: a string column holding ``'01310'`` stays a string.

Rule for ``decimal(p, s)`` (bare ``decimal`` means Spark's default ``decimal(10, 0)``):

* ``p <= 15``  -> ``float`` (every such value round-trips through float64 exactly);
* ``15 < p <= 38`` -> :class:`decimal.Decimal` (exact; stored as Parquet ``decimal128``);
* ``p > 38`` (polars cannot hold it) -> left as a string.

Integer types that arrive as strings are converted to ``int``. Anything else (string, boolean,
date, timestamp, nested) is returned untouched. A cell that does not parse is left as is.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

FLOAT_SAFE_PRECISION = 15
MAX_DECIMAL_PRECISION = 38
_DEFAULT_DECIMAL = (10, 0)
_INTEGER_TYPES = frozenset({"tinyint", "smallint", "int", "integer", "bigint", "long"})
_DECIMAL = re.compile(r"^(?:decimal|numeric|dec)\s*(?:\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\))?$")


def decimal_spec(data_type: str) -> tuple[int, int] | None:
    """``(precision, scale)`` of a declared decimal type, else ``None``."""
    m = _DECIMAL.match(str(data_type).strip().lower())
    if m is None:
        return None
    if m.group(1) is None:
        return _DEFAULT_DECIMAL
    return int(m.group(1)), int(m.group(2) or 0)


def column_kind(data_type: str) -> str:
    """One of ``float``, ``decimal``, ``string_decimal``, ``int``, ``other`` for a declared type."""
    spec = decimal_spec(data_type)
    if spec is not None:
        if spec[0] <= FLOAT_SAFE_PRECISION:
            return "float"
        return "decimal" if spec[0] <= MAX_DECIMAL_PRECISION else "string_decimal"
    if str(data_type).strip().lower() in _INTEGER_TYPES:
        return "int"
    return "other"


def coerce_cell(data_type: str, value: Any, *, decimals_as_float: bool = False) -> Any:
    """``value`` converted according to ``data_type`` (see the module docstring)."""
    if not isinstance(value, str):
        # an already exact value (read back from a typed artifact) when floats are wanted
        return float(value) if decimals_as_float and isinstance(value, Decimal) else value
    kind = column_kind(data_type)
    try:
        if kind == "float" or (decimals_as_float and kind in ("decimal", "string_decimal")):
            return float(Decimal(value))
        if kind == "decimal":
            return Decimal(value)
        if kind == "int":
            return int(value)
    except (InvalidOperation, ValueError):
        return value
    return value


def coerce_rows(
    columns: Sequence[Any], rows: Sequence[Sequence[Any]], *, decimals_as_float: bool = False
) -> list[list[Any]]:
    """Rows with each cell coerced by its column's declared ``data_type``."""
    types = [str(getattr(c, "data_type", "")) for c in columns]
    return [
        [
            coerce_cell(t, v, decimals_as_float=decimals_as_float)
            for v, t in zip(r, types, strict=True)
        ]
        for r in rows
    ]
