"""Table scale from Parquet footers (ADA-164): row counts, sizes and column min/max.

Only the footer of each file is read (``pyarrow.parquet.ParquetFile(...).metadata``); no row group
is decoded, so the cost is one small read per file whatever the table size. When a table has more
than ``max_files`` files, the first ``max_files`` are read and the totals are extrapolated by file
size (``TableScale.exact`` is then False).
"""

from __future__ import annotations

import base64
import datetime as dt
import decimal
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from dataworker.connectors.base import ColumnScale, TableScale

DEFAULT_MAX_FILES = 2_000


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, bytes | bytearray):
        return base64.b64encode(bytes(value)).decode()
    return str(value)


class _Col:
    __slots__ = ("data_type", "has_stats", "hi", "lo", "nulls")

    def __init__(self, data_type: str) -> None:
        self.data_type = data_type
        self.has_stats = True
        self.lo: Any = None
        self.hi: Any = None
        self.nulls: int | None = 0


def read_table_scale(
    name: str,
    files: list[Path],
    *,
    partition_columns: list[str] | None = None,
    max_files: int = DEFAULT_MAX_FILES,
) -> TableScale:
    """Scale of the table made of Parquet ``files`` from their footers only."""
    sizes = {f: f.stat().st_size for f in files}
    total_size = sum(sizes.values())
    read = files[:max_files]
    read_size = sum(sizes[f] for f in read)
    rows = 0
    groups = 0
    cols: dict[str, _Col] = {}
    for f in read:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        rows += md.num_rows
        groups += md.num_row_groups
        types = {fld.name: str(fld.type) for fld in pf.schema_arrow}
        for idx in range(md.num_columns):
            path = md.schema.column(idx).path
            if "." in path:  # nested leaf: only top-level columns are reported
                continue
            col = cols.setdefault(path, _Col(types.get(path, "unknown")))
            for rg in range(md.num_row_groups):
                st = md.row_group(rg).column(idx).statistics
                if st is None:
                    col.has_stats = False
                    col.nulls = None
                    continue
                if col.nulls is not None and st.has_null_count:
                    col.nulls += st.null_count
                else:
                    col.nulls = None
                if not st.has_min_max:
                    col.has_stats = False
                    continue
                if col.lo is None or st.min < col.lo:
                    col.lo = st.min
                if col.hi is None or st.max > col.hi:
                    col.hi = st.max
    exact = len(read) == len(files)
    if not exact and read_size > 0:
        factor = total_size / read_size
        rows = round(rows * factor)
        groups = round(groups * factor)
    columns = [
        ColumnScale(
            name=n,
            data_type=c.data_type,
            min=_json_safe(c.lo) if c.has_stats else None,
            max=_json_safe(c.hi) if c.has_stats else None,
            null_count=c.nulls if exact else None,
            has_stats=c.has_stats and c.lo is not None,
        )
        for n, c in cols.items()
    ]
    return TableScale(
        table=name,
        row_count=rows,
        file_count=len(files),
        size_bytes=total_size,
        row_group_count=groups,
        columns=columns,
        partition_columns=list(partition_columns or []),
        exact=exact,
    )
