"""Table profiling (ADA-134): bounded, read-only SQL through the connector, never the sandbox.

Every statement is validated with :func:`dataworker.sql.validate_sql` (the same single-SELECT,
known-table, known-column policy the agent's SQL goes through) and only the *normalized* SQL is
sent to the connector, with a row cap and a timeout. Cost is bounded three ways:

* one ``COUNT(*)`` over the table (cheap on columnar/metadata-backed sources);
* column statistics run over ``(SELECT * FROM t LIMIT sample_rows)``, so the scan is bounded by
  ``sample_rows`` whatever the table size. ``LIMIT`` without ``ORDER BY`` is not a random sample:
  it is the first rows the engine returns and can be biased by physical order. A profile says so
  (``sampled``) and every statistic over the sample is an estimate;
* top-k and value queries are ``LIMIT``-ed and the number of queries is capped by
  ``max_columns`` / ``columns_per_query``.

Distinct counts over a sample are a **lower bound** unless the sample is the whole table (or all
sampled values are unique, in which case the count is extrapolated to the non-null rows).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dataworker.connectors.base import Connector, ConnectorError, QueryResult, TableInfo
from dataworker.sql import SchemaCatalog, validate_sql
from dataworker.stats.descriptive import quantile

PROFILE_FORMAT_VERSION = 1

TypeClass = Literal["numeric", "string", "date", "boolean", "other"]
SuspicionKind = Literal[
    "typo_column_name",
    "odd_column_name",
    "duplicate_heavy_key",
    "skewed_key",
    "mostly_null",
    "constant_column",
    "implausible_date_range",
]


class ProfileError(Exception):
    """Profiling could not run (unknown table, rejected SQL, connector failure)."""


class CorruptProfileError(ProfileError):
    """A stored profile failed its integrity check or has an unknown format version."""


class ProfileLimits(BaseModel):
    sample_rows: int = Field(default=10_000, ge=1, le=1_000_000)
    top_k: int = Field(default=5, ge=1, le=20)
    top_k_max_distinct: int = Field(default=50, ge=1)  # top-k for columns this low-cardinality
    max_columns: int = Field(default=200, ge=1)
    columns_per_query: int = Field(default=15, ge=1)
    value_rows: int = Field(default=5_000, ge=1)  # rows fetched for quantiles/string stats
    timeout_s: float = Field(default=30.0, gt=0)


class ValueCount(BaseModel):
    value: Any
    count: int
    share: float  # of non-null values in the sample


class Suspicion(BaseModel):
    kind: SuspicionKind
    column: str | None = None
    detail: str


class ColumnStats(BaseModel):
    name: str
    data_type: str
    type_class: TypeClass
    null_count: int  # in the sample
    null_rate: float
    distinct_estimate: int
    distinct_is_exact: bool  # False: lower bound (sampled) or extrapolated (all-unique sample)
    distinct_ratio: float  # distinct_estimate / non-null count; ~1.0 means key-like
    min: Any | None = None
    max: Any | None = None
    top_values: list[ValueCount] = Field(default_factory=list)
    quantiles: dict[str, float] = Field(default_factory=dict)  # p05, p25, p50, p75, p95
    mean: float | None = None
    min_length: int | None = None
    mean_length: float | None = None
    max_length: int | None = None
    date_range: tuple[str, str] | None = None


class TableProfile(BaseModel):
    format_version: int = PROFILE_FORMAT_VERSION
    table: str
    row_count: int
    sample_rows: int  # rows the column statistics were computed over
    sampled: bool  # True when sample_rows < row_count: statistics are estimates
    schema_fingerprint: str
    created_at: str  # UTC ISO-8601; excluded from content_hash
    columns: list[ColumnStats]
    suspicions: list[Suspicion] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    queries_run: int = 0
    content_hash: str = ""

    def column(self, name: str) -> ColumnStats | None:
        low = name.lower()
        return next((c for c in self.columns if c.name.lower() == low), None)

    def compute_hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"created_at", "content_hash"})
        return hashlib.sha256(_canonical(data).encode()).hexdigest()


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def schema_fingerprint(info: TableInfo) -> str:
    cols = [[c.name, c.data_type.lower()] for c in info.columns]
    return hashlib.sha256(_canonical([info.name.lower(), cols]).encode()).hexdigest()[:32]


# ---------------------------------------------------------------------------------------------
# Type and name helpers
# ---------------------------------------------------------------------------------------------

_NUMERIC = re.compile(
    r"^(tinyint|smallint|int|integer|bigint|long|short|float|double|real|decimal|numeric)"
)
_DATE_STR = re.compile(
    r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KEY_SUFFIX = ("_id", "_key", "_uuid", "_sk")


def classify_type(data_type: str) -> TypeClass:
    t = data_type.strip().lower()
    if t.startswith(("date", "timestamp")):
        return "date"
    if t.startswith("bool"):
        return "boolean"
    if _NUMERIC.match(t):
        return "numeric"
    if t.startswith(("string", "varchar", "char", "text")):
        return "string"
    return "other"


def is_key_like(name: str) -> bool:
    n = name.lower()
    return n == "id" or n.endswith(_KEY_SUFFIX)


def _singular(word: str) -> str:
    w = word.lower()
    if w.endswith("ies") and len(w) > 3:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 1:
        return w[:-1]
    return w


def is_primary_key_candidate(table: str, column: str) -> bool:
    c = column.lower()
    return c in {"id", f"{table.lower()}_id", f"{_singular(table)}_id"}


def _q(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def _qt(name: str) -> str:
    return name if _IDENT.match(name) else _q(name)


# A small vocabulary of words that appear in column names; used to spot near-misses.
_VOCAB = frozenset(
    (  # noqa: SIM905
        "address amount average balance category channel city code comment company count "
        "country created currency customer date delivery department description discount "
        "distance duration email employee estimated freight height identifier image invoice "
        "item latitude length location longitude message method month name number order payment "
        "percent photos price product quantity rating region review score seller shipping "
        "status street supplier timestamp total transaction unit updated value volume warehouse "
        "weight width year "
    ).split()
)


def _osa_distance(a: str, b: str) -> int:
    """Optimal string alignment (Damerau-Levenshtein with adjacent transpositions)."""
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[len(b)]


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def typo_suggestions(columns: Sequence[str]) -> dict[str, list[tuple[str, str]]]:
    """``column -> [(token, likely_intended)]``. A token is a possible typo when it is not a
    known word but is one edit (substitution, insertion, deletion or adjacent swap) away from
    one, with the same first letter and length >= 6 (so ``border``/``order`` is not flagged),
    or when it is one edit from a more frequent token used by another column of the table."""
    token_cols: dict[str, set[str]] = {}
    for c in columns:
        for t in _tokens(c):
            token_cols.setdefault(t, set()).add(c)
    out: dict[str, list[tuple[str, str]]] = {}
    for tok, cols in token_cols.items():
        if len(tok) < 6 or tok in _VOCAB or tok.isdigit():
            continue
        pool = [(w, 10_000) for w in _VOCAB] + [
            (o, len(oc)) for o, oc in token_cols.items() if len(oc) > len(cols)
        ]
        best = next(
            (
                w
                for w, _ in sorted(pool, key=lambda p: -p[1])
                if w != tok
                and w[0] == tok[0]
                and abs(len(w) - len(tok)) <= 1
                and _osa_distance(tok, w) == 1
            ),
            None,
        )
        if best:
            for c in cols:
                out.setdefault(c, []).append((tok, best))
    return out


# ---------------------------------------------------------------------------------------------
# Guarded query runner
# ---------------------------------------------------------------------------------------------


class _Runner:
    def __init__(self, connector: Connector, catalog: SchemaCatalog, limits: ProfileLimits) -> None:
        self.connector = connector
        self.catalog = catalog
        self.limits = limits
        self.queries = 0

    def run(self, sql: str, max_rows: int) -> QueryResult:
        checked = validate_sql(sql, self.catalog)
        if not checked.ok or checked.normalized_sql is None:
            raise ProfileError(f"profiling SQL rejected: {checked.error_text()}")
        self.queries += 1
        try:
            return self.connector.execute_query(
                checked.normalized_sql, max_rows=max_rows, timeout_s=self.limits.timeout_s
            )
        except ConnectorError as exc:
            raise ProfileError(f"profiling query failed: {exc.info.message}") from exc


def _chunks[T](items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _as_int(v: Any) -> int:
    return int(v) if v is not None else 0


# ---------------------------------------------------------------------------------------------
# profile_table
# ---------------------------------------------------------------------------------------------


def profile_table(
    connector: Connector,
    table: str,
    *,
    sample_rows: int | None = None,
    limits: ProfileLimits | None = None,
    catalog: SchemaCatalog | None = None,
    today: dt.date | None = None,
    now: dt.datetime | None = None,
) -> TableProfile:
    """Profile one table with bounded read-only SQL (see the module docstring)."""
    lim = limits or ProfileLimits()
    if sample_rows is not None:
        lim = lim.model_copy(update={"sample_rows": sample_rows})
    cat = catalog or SchemaCatalog.from_connector(connector)
    if not cat.has_table(table):
        raise ProfileError(f"unknown table {table!r}; available: {', '.join(cat.table_names)}")
    name = cat.canonical_name(table)
    try:
        info = connector.describe_table(name)
    except ConnectorError as exc:
        raise ProfileError(f"cannot describe {name!r}: {exc.info.message}") from exc
    run = _Runner(connector, cat, lim)
    tbl, notes = _qt(name), []

    row_count = _as_int(run.run(f"SELECT COUNT(*) AS n FROM {tbl}", 1).rows[0][0])
    sampled = row_count > lim.sample_rows
    src = f"(SELECT * FROM {tbl} LIMIT {lim.sample_rows}) AS s"
    columns = info.columns[: lim.max_columns]
    if len(info.columns) > lim.max_columns:
        notes.append(f"only the first {lim.max_columns} of {len(info.columns)} columns profiled")
    if sampled:
        notes.append(
            f"statistics computed over the first {lim.sample_rows} of {row_count} rows "
            "(LIMIT sample, not random): treat as estimates"
        )
    classes: dict[str, TypeClass] = {c.name: classify_type(c.data_type) for c in columns}

    # 1. null / distinct / min / max, a few columns per query
    agg: dict[str, dict[str, Any]] = {}
    sample_n = min(row_count, lim.sample_rows)
    for chunk in _chunks(columns, lim.columns_per_query):
        parts = ["COUNT(*) AS n"]
        for i, c in enumerate(chunk):
            q = _q(c.name)
            parts += [f"COUNT({q}) AS nn{i}", f"COUNT(DISTINCT {q}) AS d{i}"]
            if classes[c.name] != "boolean":
                parts += [f"MIN({q}) AS mn{i}", f"MAX({q}) AS mx{i}"]
        try:
            res = run.run(f"SELECT {', '.join(parts)} FROM {src}", 1)
        except ProfileError as exc:
            notes.append(f"column statistics skipped for {[c.name for c in chunk]}: {exc}")
            continue
        names = [col.name for col in res.columns]
        row = dict(zip(names, res.rows[0], strict=True)) if res.rows else {}
        sample_n = _as_int(row.get("n", sample_n))
        for i, c in enumerate(chunk):
            agg[c.name] = {
                "nn": _as_int(row.get(f"nn{i}")),
                "d": _as_int(row.get(f"d{i}")),
                "min": row.get(f"mn{i}"),
                "max": row.get(f"mx{i}"),
            }

    # 2. a bounded slice of raw values for quantiles, string lengths and date detection
    fetched: dict[str, list[Any]] = {c.name: [] for c in columns}
    want = [c for c in columns if classes[c.name] in {"numeric", "string"} and c.name in agg]
    if want:
        cap = min(lim.value_rows, lim.sample_rows, connector.capabilities.max_rows)
        for chunk in _chunks(want, lim.columns_per_query * 2):
            cols = ", ".join(_q(c.name) for c in chunk)
            try:
                res = run.run(f"SELECT {cols} FROM {tbl} LIMIT {cap}", cap)
            except ProfileError as exc:
                notes.append(f"value sample skipped for {[c.name for c in chunk]}: {exc}")
                continue
            for i, c in enumerate(chunk):
                fetched[c.name] = [r[i] for r in res.rows if r[i] is not None]

    # 3. top-k for low-cardinality and key-like columns
    tops: dict[str, list[ValueCount]] = {}
    for c in columns:
        a = agg.get(c.name)
        if not a or a["nn"] == 0:
            continue
        low_card = a["d"] <= lim.top_k_max_distinct
        key_like = is_key_like(c.name)
        if not (low_card or key_like):
            continue
        k = lim.top_k if low_card else 3
        q = _q(c.name)
        sql = (
            f"SELECT {q} AS v, COUNT(*) AS cnt FROM {src} WHERE {q} IS NOT NULL "
            f"GROUP BY {q} ORDER BY cnt DESC, v ASC LIMIT {k}"
        )
        try:
            res = run.run(sql, k)
        except ProfileError as exc:
            notes.append(f"top values skipped for {c.name}: {exc}")
            continue
        tops[c.name] = [
            ValueCount(value=r[0], count=_as_int(r[1]), share=_as_int(r[1]) / a["nn"])
            for r in res.rows
        ]

    stats = [
        _column_stats(
            c.name,
            c.data_type,
            classes[c.name],
            agg.get(c.name),
            fetched[c.name],
            tops.get(c.name, []),
            sample_n,
            row_count,
            sampled,
        )
        for c in columns
        if c.name in agg
    ]
    prof = TableProfile(
        table=name,
        row_count=row_count,
        sample_rows=sample_n,
        sampled=sampled,
        schema_fingerprint=schema_fingerprint(info),
        created_at=(now or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        columns=stats,
        notes=notes,
        queries_run=run.queries,
    )
    prof.suspicions = find_suspicions(prof, [c.name for c in info.columns], today=today)
    prof.content_hash = prof.compute_hash()
    return prof


def _round(x: float, nd: int = 6) -> float:
    return round(x, nd) if math.isfinite(x) else x


def _column_stats(
    name: str,
    data_type: str,
    tc: TypeClass,
    a: dict[str, Any] | None,
    values: list[Any],
    top: list[ValueCount],
    sample_n: int,
    row_count: int,
    sampled: bool,
) -> ColumnStats:
    assert a is not None
    nn, d = a["nn"], a["d"]
    nulls = max(sample_n - nn, 0)
    exact = not sampled
    estimate = d
    if sampled and nn > 0 and d == nn:
        # every sampled value unique: key-like, extrapolate to the non-null rows
        estimate = round(nn / sample_n * row_count) if sample_n else d
        exact = False
    cs = ColumnStats(
        name=name,
        data_type=data_type,
        type_class=tc,
        null_count=nulls,
        null_rate=_round(nulls / sample_n) if sample_n else 0.0,
        distinct_estimate=estimate,
        distinct_is_exact=exact,
        distinct_ratio=_round(min(1.0, estimate / nn)) if nn else 0.0,
        min=a["min"],
        max=a["max"],
        top_values=top,
    )
    if tc == "numeric":
        nums = sorted(float(v) for v in values if isinstance(v, int | float) and math.isfinite(v))
        if nums:
            cs.quantiles = {
                f"p{int(p * 100):02d}": _round(quantile(nums, p))
                for p in (0.05, 0.25, 0.5, 0.75, 0.95)
            }
            cs.mean = _round(sum(nums) / len(nums))
    elif tc == "string":
        strs = [str(v) for v in values]
        if strs:
            lens = [len(s) for s in strs]
            cs.min_length, cs.max_length = min(lens), max(lens)
            cs.mean_length = _round(sum(lens) / len(lens), 2)
            if sum(1 for s in strs if _DATE_STR.match(s)) / len(strs) >= 0.9:
                cs.type_class = "date"
    if cs.type_class == "date" and a["min"] is not None and a["max"] is not None:
        cs.date_range = (str(a["min"])[:19], str(a["max"])[:19])
    return cs


def find_suspicions(
    profile: TableProfile, all_columns: Sequence[str], *, today: dt.date | None = None
) -> list[Suspicion]:
    today = today or dt.datetime.now(dt.UTC).date()
    out: list[Suspicion] = []
    typos = typo_suggestions(all_columns)
    for col, pairs in typos.items():
        for tok, likely in pairs:
            out.append(
                Suspicion(
                    kind="typo_column_name",
                    column=col,
                    detail=f"'{tok}' in '{col}' may be a typo of '{likely}'; use the exact name",
                )
            )
    for c in all_columns:
        if c != c.strip() or not re.fullmatch(r"[A-Za-z0-9_]+", c):
            out.append(
                Suspicion(
                    kind="odd_column_name",
                    column=c,
                    detail=f"'{c}' has spaces or special characters; quote it with backticks",
                )
            )
    for c in profile.columns:
        nn = profile.sample_rows - c.null_count
        if c.null_rate >= 0.95 and profile.sample_rows >= 20:
            out.append(
                Suspicion(kind="mostly_null", column=c.name, detail=f"{c.null_rate:.0%} null")
            )
        if c.distinct_estimate == 1 and nn >= 2:
            out.append(
                Suspicion(kind="constant_column", column=c.name, detail="a single distinct value")
            )
        if is_primary_key_candidate(profile.table, c.name) and nn > 0 and c.distinct_ratio < 0.99:
            out.append(
                Suspicion(
                    kind="duplicate_heavy_key",
                    column=c.name,
                    detail=f"looks like a primary key but only {c.distinct_estimate} distinct in "
                    f"{nn} non-null values (about {nn / max(c.distinct_estimate, 1):.1f} rows per "
                    "key); joining on it multiplies rows",
                )
            )
        elif is_key_like(c.name) and c.top_values and c.top_values[0].share >= 0.5 and nn >= 10:
            tv = c.top_values[0]
            out.append(
                Suspicion(
                    kind="skewed_key",
                    column=c.name,
                    detail=f"value {tv.value!r} holds {tv.share:.0%} of rows (placeholder key?)",
                )
            )
        if c.date_range:
            lo, hi = c.date_range
            try:
                y_lo, y_hi = int(lo[:4]), int(hi[:4])
            except ValueError:
                continue
            if y_lo < 1900 or y_hi > today.year + 5:
                out.append(
                    Suspicion(
                        kind="implausible_date_range",
                        column=c.name,
                        detail=f"range {lo}..{hi} contains sentinel or future dates",
                    )
                )
    return out


# ---------------------------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    s = str(v)
    return s if len(s) <= 24 else s[:21] + "..."


def render_profile_for_prompt(
    profile: TableProfile, *, max_columns: int = 40, max_chars: int = 3_500
) -> str:
    """Compact text for an LLM context. Key-like and flagged columns come first; the text is cut
    at ``max_chars`` with an explicit marker."""
    flagged = {s.column for s in profile.suspicions if s.column}
    ranked = sorted(
        profile.columns,
        key=lambda c: (c.name not in flagged, not is_key_like(c.name)),
    )
    exact = "exact" if not profile.sampled else f"stats from first {profile.sample_rows} rows"
    lines = [
        f"TABLE {profile.table}: {profile.row_count} rows ({exact}), {len(profile.columns)} columns"
    ]
    for c in ranked[:max_columns]:
        bits = [f"nulls {c.null_rate:.0%}"]
        d = f"distinct {'' if c.distinct_is_exact else '>='}{c.distinct_estimate}"
        bits.append(d + (" (unique)" if c.distinct_ratio >= 0.99 and c.null_rate < 1 else ""))
        if c.date_range:
            bits.append(f"dates {c.date_range[0]}..{c.date_range[1]}")
        elif c.min is not None and c.max is not None:
            bits.append(f"range {_fmt(c.min)}..{_fmt(c.max)}")
        if c.quantiles:
            q = c.quantiles
            bits.append(f"p25/p50/p75 {_fmt(q['p25'])}/{_fmt(q['p50'])}/{_fmt(q['p75'])}")
        if c.mean_length is not None:
            bits.append(f"len {c.min_length}-{c.max_length}")
        if c.top_values:
            bits.append(
                "top " + ", ".join(f"{_fmt(t.value)} {t.share:.0%}" for t in c.top_values[:5])
            )
        lines.append(f"- {c.name} ({c.data_type}): " + "; ".join(bits))
    if len(ranked) > max_columns:
        lines.append(f"- ... {len(ranked) - max_columns} more columns omitted")
    for s in profile.suspicions[:10]:
        lines.append(f"! {s.kind}{f' [{s.column}]' if s.column else ''}: {s.detail}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 20].rsplit("\n", 1)[0] + "\n[TRUNCATED]"
    return text


# ---------------------------------------------------------------------------------------------
# Persistence and staleness
# ---------------------------------------------------------------------------------------------


def write_envelope(
    path: Path, kind: str, version: int, payload: dict[str, Any], digest: str
) -> None:
    body = {"kind": kind, "format_version": version, "content_hash": digest, "payload": payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(body, f, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_envelope(path: Path, kind: str, version: int) -> tuple[dict[str, Any], str]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        payload, digest = body["payload"], body["content_hash"]
        if body["kind"] != kind or body["format_version"] != version:
            raise CorruptProfileError(
                f"{path.name}: expected {kind} v{version}, found {body['kind']} "
                f"v{body['format_version']}"
            )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CorruptProfileError(f"{path.name}: unreadable catalog file") from exc
    return payload, digest


class Freshness(BaseModel):
    stale: bool
    reasons: list[str] = Field(default_factory=list)


class ProfileStore:
    """``<root>/<table>.profile.json`` (+ ``relationships.json`` via the relationships module).

    Table names are checked against an identifier pattern before they touch the file system.
    A file whose content hash does not match its payload raises :class:`CorruptProfileError`.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, table: str) -> Path:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", table):
            raise ValueError(f"cannot store a profile for table name {table!r}")
        return self.root / f"{table.lower()}.profile.json"

    def save(self, profile: TableProfile) -> Path:
        profile = profile.model_copy(update={"content_hash": profile.compute_hash()})
        path = self._path(profile.table)
        write_envelope(
            path,
            "table_profile",
            PROFILE_FORMAT_VERSION,
            profile.model_dump(mode="json"),
            profile.content_hash,
        )
        return path

    def load(self, table: str) -> TableProfile | None:
        path = self._path(table)
        if not path.exists():
            return None
        payload, digest = read_envelope(path, "table_profile", PROFILE_FORMAT_VERSION)
        profile = TableProfile.model_validate(payload)
        if profile.compute_hash() != digest or profile.content_hash != digest:
            raise CorruptProfileError(f"{path.name}: content hash mismatch (edited or damaged)")
        return profile

    def load_all(self) -> list[TableProfile]:
        out = []
        for p in sorted(self.root.glob("*.profile.json")):
            prof = self.load(p.name.removesuffix(".profile.json"))
            if prof:
                out.append(prof)
        return out


def check_freshness(
    profile: TableProfile,
    info: TableInfo,
    *,
    row_count: int | None = None,
    max_age_s: float | None = None,
    now: dt.datetime | None = None,
    row_tolerance: float = 0.0,
) -> Freshness:
    """Stale if the schema changed, the row count moved by more than ``row_tolerance`` (a
    fraction) or the profile is older than ``max_age_s``."""
    reasons: list[str] = []
    if schema_fingerprint(info) != profile.schema_fingerprint:
        reasons.append("schema changed (columns or types differ)")
    if row_count is not None:
        base = max(profile.row_count, 1)
        if abs(row_count - profile.row_count) / base > row_tolerance:
            reasons.append(f"row count changed ({profile.row_count} -> {row_count})")
    if max_age_s is not None:
        created = dt.datetime.strptime(profile.created_at, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=dt.UTC
        )
        age = ((now or dt.datetime.now(dt.UTC)) - created).total_seconds()
        if age > max_age_s:
            reasons.append(f"profile is {age / 3600:.1f}h old (max {max_age_s / 3600:.1f}h)")
    return Freshness(stale=bool(reasons), reasons=reasons)


def is_profile_stale(
    connector: Connector, profile: TableProfile, *, check_rows: bool = True, **kw: Any
) -> Freshness:
    """Re-describe the table (and optionally ``COUNT(*)`` it, through the SQL validator)."""
    cat = SchemaCatalog.from_connector(connector)
    if not cat.has_table(profile.table):
        return Freshness(stale=True, reasons=["table no longer exists"])
    info = connector.describe_table(cat.canonical_name(profile.table))
    rows = None
    if check_rows:
        rows = _as_int(
            _Runner(connector, cat, ProfileLimits())
            .run(f"SELECT COUNT(*) AS n FROM {_qt(info.name)}", 1)
            .rows[0][0]
        )
    return check_freshness(profile, info, row_count=rows, **kw)


def profile_database(
    connector: Connector, tables: Iterable[str] | None = None, **kw: Any
) -> list[TableProfile]:
    cat = SchemaCatalog.from_connector(connector)
    return [profile_table(connector, t, catalog=cat, **kw) for t in (tables or cat.table_names)]
