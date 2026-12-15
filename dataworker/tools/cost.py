"""Pre-execution cost estimate and scan budget for SQL tools (ADA-166).

``estimate_query_cost`` predicts what a query will read *without running it*:

* file sources: file sizes per hive partition (listing only) minus the partitions that simple
  predicates (``=``, ``<>``, ``<``, ``<=``, ``>``, ``>=``, ``IN``, ``BETWEEN`` joined by AND on a
  partition column) rule out;
* anything else: ``table_info.size_bytes`` if the connector knows it, else the ``EXPLAIN`` plan's
  statistics if present, else "unknown" (JDBC sources usually land here, with low confidence).

The numbers are an upper-bound style *estimate* (Parquet column pruning, filter pushdown and
LIMIT early-stop read less; Spark has no true dry run). ``ScanBudgetHook`` plugs into
``PolicyGateway(hooks=..., observers=...)`` and refuses a query before it runs when the estimate
exceeds the per-query or the remaining per-run budget, with a repair hint the agent can act on.
See ``docs/llm-queue-and-cost.md``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from dataworker.connectors.base import (
    Connector,
    ConnectorError,
    PartitionStat,
    PartitionStatsProvider,
)
from dataworker.execution.cost import _BYTES, _ROWS, _UNITS
from dataworker.tools.context import RunContext
from dataworker.tools.gateway import HookDenial
from dataworker.tools.results import ToolError, ToolOutcome, ToolResult
from dataworker.tools.spec import ToolSpec

log = logging.getLogger(__name__)

GIB = 1 << 30


class Confidence(StrEnum):
    MEDIUM = "medium"  # sizes from the file listing, partition pruning applied
    LOW = "low"  # coarse (table size without pruning, plan statistics, partial)
    UNKNOWN = "unknown"  # nothing usable


class TableScan(BaseModel):
    table: str
    scan_bytes: int | None = None
    partitions: int | None = None
    total_partitions: int | None = None
    files: int | None = None
    partition_columns: list[str] = Field(default_factory=list)
    pruned_by: list[str] = Field(default_factory=list)  # partition columns that cut the scan
    filtered: bool = False  # some WHERE applies to this table at all


class CostEstimate(BaseModel):
    scan_bytes: int | None = None
    partitions: int | None = None
    files: int | None = None
    est_rows: int | None = None
    confidence: Confidence = Confidence.UNKNOWN
    method: str = "unknown"
    tables: list[TableScan] = Field(default_factory=list)
    unknown_tables: list[str] = Field(default_factory=list)
    approximate: bool = True  # always: Spark has no real dry run
    notes: list[str] = Field(default_factory=list)


# -- predicate analysis ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Pred:
    column: str  # lower-cased
    qualifier: str | None  # lower-cased table/alias
    op: str  # = != < <= > >= in between
    values: tuple[str, ...]


_OPS: dict[type[exp.Expr], str] = {
    exp.EQ: "=",
    exp.NEQ: "!=",
    exp.LT: "<",
    exp.LTE: "<=",
    exp.GT: ">",
    exp.GTE: ">=",
}
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _literal(node: exp.Expr) -> str | None:
    if isinstance(node, exp.Literal):
        return node.name
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        return "-" + node.this.name
    if isinstance(node, exp.Cast) and isinstance(node.this, exp.Literal):  # DATE '2024-01-01'
        return node.this.name
    return None


def _conjuncts(node: exp.Expr | None) -> list[exp.Expr]:
    if node is None:
        return []
    if isinstance(node, exp.Where | exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    return [node]


def _predicate(node: exp.Expr) -> _Pred | None:
    """A simple `column <op> literal(s)` conjunct, else None (OR, NOT, functions: not used)."""
    op = _OPS.get(type(node))
    if op is not None:
        left, right = node.args.get("this"), node.args.get("expression")
        if (
            isinstance(left, exp.Column)
            and right is not None
            and (v := _literal(right)) is not None
        ):
            return _Pred(left.name.lower(), (left.table or "").lower() or None, op, (v,))
        if isinstance(right, exp.Column) and left is not None and (v := _literal(left)) is not None:
            return _Pred(
                right.name.lower(), (right.table or "").lower() or None, _FLIP.get(op, op), (v,)
            )
        return None
    if (
        isinstance(node, exp.In)
        and isinstance(node.this, exp.Column)
        and not node.args.get("query")
    ):
        vals = [_literal(e) for e in node.expressions]
        if vals and all(v is not None for v in vals):
            col = node.this
            return _Pred(col.name.lower(), (col.table or "").lower() or None, "in", tuple(vals))  # type: ignore[arg-type]
    if isinstance(node, exp.Between) and isinstance(node.this, exp.Column):
        lo, hi = _literal(node.args["low"]), _literal(node.args["high"])
        if lo is not None and hi is not None:
            col = node.this
            return _Pred(col.name.lower(), (col.table or "").lower() or None, "between", (lo, hi))
    return None


def _cmp(value: str, op: str, literal: str) -> bool:
    try:
        a: float | str = float(value)
        b: float | str = float(literal)
    except ValueError:
        a, b = value, literal
    return {
        "=": a == b,
        "!=": a != b,
        "<": a < b,  # type: ignore[operator]
        "<=": a <= b,  # type: ignore[operator]
        ">": a > b,  # type: ignore[operator]
        ">=": a >= b,  # type: ignore[operator]
    }[op]


def _keeps(part: PartitionStat, pred: _Pred) -> bool:
    value = next((v for k, v in part.values.items() if k.lower() == pred.column), None)
    if value is None or value.startswith("__HIVE_DEFAULT_PARTITION__"):
        return True  # unknown or NULL partition: never prune on it
    if pred.op == "in":
        return any(_cmp(value, "=", v) for v in pred.values)
    if pred.op == "between":
        return _cmp(value, ">=", pred.values[0]) and _cmp(value, "<=", pred.values[1])
    return _cmp(value, pred.op, pred.values[0])


@dataclass(slots=True)
class _Ref:
    table: str
    alias: str | None
    preds: list[_Pred]
    has_where: bool
    sole: bool  # the only table of its SELECT (unqualified columns belong to it)


def _table_refs(tree: exp.Expr) -> list[_Ref]:
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    refs: list[_Ref] = []
    for select in tree.find_all(exp.Select):
        tables: list[exp.Table] = []
        frm = select.args.get("from_") or select.args.get("from")
        if frm is not None and isinstance(frm.this, exp.Table):
            tables.append(frm.this)
        tables += [j.this for j in select.args.get("joins") or [] if isinstance(j.this, exp.Table)]
        tables = [t for t in tables if t.name and t.name.lower() not in ctes]
        where = select.args.get("where")
        preds = [p for c in _conjuncts(where) if (p := _predicate(c)) is not None]
        for t in tables:
            refs.append(
                _Ref(
                    t.name,
                    (t.alias or "").lower() or None,
                    preds,
                    where is not None,
                    len(tables) == 1,
                )
            )
    return refs


def _preds_for(ref: _Ref, partition_cols: list[str]) -> list[_Pred]:
    cols = {c.lower() for c in partition_cols}
    out = []
    for p in ref.preds:
        if p.column not in cols:
            continue
        if p.qualifier is not None:
            if p.qualifier in (ref.alias, ref.table.lower()):
                out.append(p)
        elif ref.sole:
            out.append(p)
    return out


# -- the estimator --------------------------------------------------------------------------


def _resolve(connector: Connector, name: str) -> str | None:
    try:
        tables = connector.list_tables()
    except ConnectorError:
        return None
    return next((t for t in tables if t.lower() == name.lower()), None)


def _plan_stats(connector: Connector, sql: str) -> tuple[int | None, int | None]:
    """(rows, bytes) the EXPLAIN plan claims, if it carries statistics (best effort)."""
    if not connector.capabilities.supports_dry_run:
        return None, None
    try:
        plan = connector.explain_query(sql).plan
    except Exception:
        return None, None
    rows = max((float(m) for m in _ROWS.findall(plan)), default=None)
    sizes = [float(n) * _UNITS[u.upper().replace("I", "")] for n, u in _BYTES.findall(plan)]
    return (int(rows) if rows is not None else None, int(max(sizes)) if sizes else None)


def estimate_query_cost(
    connector: Connector, sql: str, *, use_explain: bool = True
) -> CostEstimate:
    """Estimate what ``sql`` will scan. Never raises; unknowns come back as ``None`` fields."""
    try:
        tree = sqlglot.parse_one(sql, read="spark")
    except Exception:
        return CostEstimate(method="unparsed", notes=["SQL could not be parsed for estimation"])
    refs = _table_refs(tree)
    if not refs:
        return CostEstimate(
            scan_bytes=0, partitions=0, files=0, confidence=Confidence.MEDIUM, method="no_tables"
        )

    scans: list[TableScan] = []
    unknown: list[str] = []
    notes: list[str] = []
    methods: set[str] = set()
    for ref in refs:
        name = _resolve(connector, ref.table)
        if name is None:
            unknown.append(ref.table)
            continue
        try:
            info = connector.describe_table(name)
        except ConnectorError:
            unknown.append(name)
            continue
        pcols = list(info.partition_columns)
        parts: list[PartitionStat] | None = None
        if pcols and isinstance(connector, PartitionStatsProvider):
            try:
                parts = connector.partition_stats(name)
            except ConnectorError:
                parts = None
        if parts:
            preds = _preds_for(ref, pcols)
            kept = [p for p in parts if all(_keeps(p, q) for q in preds)]
            scans.append(
                TableScan(
                    table=name,
                    scan_bytes=sum(p.size_bytes for p in kept),
                    partitions=len(kept),
                    total_partitions=len(parts),
                    files=sum(p.files for p in kept),
                    partition_columns=pcols,
                    pruned_by=sorted({q.column for q in preds}) if len(kept) < len(parts) else [],
                    filtered=ref.has_where,
                )
            )
            methods.add("partition_pruning" if preds else "partition_listing")
        elif info.size_bytes is not None:
            scans.append(
                TableScan(
                    table=name,
                    scan_bytes=info.size_bytes,
                    files=info.file_count,
                    partition_columns=pcols,
                    filtered=ref.has_where,
                )
            )
            methods.add("table_size")
        else:
            unknown.append(name)

    est_rows: int | None = None
    plan_bytes: int | None = None
    if use_explain:
        est_rows, plan_bytes = _plan_stats(connector, sql)

    total_bytes = sum(s.scan_bytes or 0 for s in scans) if scans else None
    if total_bytes is None and plan_bytes is not None:
        total_bytes = plan_bytes
        methods.add("explain_stats")
    elif unknown:
        notes.append(f"no size information for: {', '.join(sorted(set(unknown)))} (lower bound)")
    if scans and any(s.filtered and not s.pruned_by for s in scans):
        notes.append("filters other than partition pruning are not credited (upper bound)")
    if connector.capabilities.kind == "jdbc" and not scans:
        methods.add("jdbc_heuristic")
        notes.append("JDBC source without statistics: filters assumed not to reduce the scan")

    parted = [s for s in scans if s.partitions is not None]
    partial = bool(unknown) or not scans
    if total_bytes is None:
        confidence = Confidence.UNKNOWN
    elif partial or "table_size" in methods or "explain_stats" in methods:
        confidence = Confidence.LOW
    else:
        confidence = Confidence.MEDIUM
    order = ("partition_pruning", "partition_listing", "table_size", "explain_stats")
    method = next((m for m in order if m in methods), "jdbc_heuristic" if methods else "unknown")
    return CostEstimate(
        scan_bytes=total_bytes,
        partitions=sum(s.partitions or 0 for s in parted) if parted else None,
        files=sum(s.files or 0 for s in scans)
        if scans and all(s.files is not None for s in scans)
        else None,
        est_rows=est_rows,
        confidence=confidence,
        method=method,
        tables=scans,
        unknown_tables=sorted(set(unknown)),
        notes=notes,
    )


# -- budget + gateway hook ------------------------------------------------------------------


class ScanBudget(BaseModel):
    """Limits on estimated scan volume. ``None`` means unlimited."""

    max_bytes_per_query: int | None = 10 * GIB
    max_bytes_per_run: int | None = 50 * GIB
    max_files_per_query: int | None = None
    max_est_rows_per_query: int | None = None
    # Unknown estimates (no statistics) pass by default; True refuses them with a repair hint.
    deny_unknown: bool = False


def _fmt_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024:
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} TiB"


def _repair_hint(est: CostEstimate) -> str:
    big = max(est.tables, key=lambda s: s.scan_bytes or 0, default=None)
    steps: list[str] = []
    if big is not None and big.partition_columns:
        cols = ", ".join(big.partition_columns)
        if big.pruned_by:
            steps.append(f"tighten the filter on partition column(s) {', '.join(big.pruned_by)}")
        else:
            steps.append(f"add a filter on partition column(s) {cols} of '{big.table}'")
    steps.append("select only the columns you need and aggregate before joining")
    steps.append("or sample (a narrow partition, TABLESAMPLE, or LIMIT with preview=true)")
    return "To reduce the scan: " + "; ".join(steps) + "."


class ScanBudgetHook:
    """PolicyGateway hook + observer pair. Register as ``hooks=[h]`` and ``observers=[h.observe]``.

    The estimate of an allowed call is reserved against the run's budget up front and trued up
    afterwards; the TOOL_RESULT/ERROR event gets a ``scan`` entry with estimate and actual.
    """

    def __init__(
        self,
        connector: Connector,
        budget: ScanBudget | None = None,
        *,
        tools: Collection[str] = ("execute_sql",),
        estimator: Callable[..., CostEstimate] = estimate_query_cost,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.connector = connector
        self.budget = budget or ScanBudget()
        self.tools = frozenset(tools)
        self._estimator = estimator
        self._clock = clock
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}
        self._pending: dict[int, dict[str, Any]] = {}

    def used_bytes(self, run_id: str) -> int:
        with self._lock:
            return self._used.get(run_id, 0)

    def __call__(self, spec: ToolSpec, args: Any, ctx: RunContext) -> HookDenial | None:
        sql = getattr(args, "sql", None)
        if spec.name not in self.tools or not isinstance(sql, str):
            return None
        est = self._estimator(self.connector, sql)
        size = est.scan_bytes
        entry: dict[str, Any] = {"run_id": ctx.run_id, "estimate": est, "reserved": 0}
        denial = self._decide(est, ctx.run_id)
        entry["denied"] = denial.code if denial else None
        if denial is None:
            entry["reserved"] = size or 0
            entry["start"] = self._clock()
            with self._lock:
                self._used[ctx.run_id] = self._used.get(ctx.run_id, 0) + (size or 0)
        with self._lock:
            self._pending[id(args)] = entry
        return denial

    def _decide(self, est: CostEstimate, run_id: str) -> HookDenial | None:
        b = self.budget
        size = est.scan_bytes
        label = f"{est.confidence.value} confidence, {est.method}"
        if size is None:
            if not b.deny_unknown:
                return None
            return HookDenial(
                "scan_budget_unknown",
                "The scan size of this query cannot be estimated (no table statistics).",
                repairable=True,
                hint="Query a table with known size, add a selective filter, or use "
                "preview=true with LIMIT to explore first.",
            )
        if b.max_bytes_per_query is not None and size > b.max_bytes_per_query:
            return HookDenial(
                "scan_budget_exceeded",
                f"Estimated scan of {_fmt_bytes(size)} ({label}) exceeds the per-query budget "
                f"of {_fmt_bytes(b.max_bytes_per_query)}.",
                repairable=True,
                hint=_repair_hint(est),
            )
        if b.max_files_per_query is not None and (est.files or 0) > b.max_files_per_query:
            return HookDenial(
                "scan_budget_exceeded",
                f"Estimated {est.files:,} files to read exceeds the per-query limit of "
                f"{b.max_files_per_query:,}.",
                repairable=True,
                hint=_repair_hint(est),
            )
        if b.max_est_rows_per_query is not None and (est.est_rows or 0) > b.max_est_rows_per_query:
            return HookDenial(
                "scan_budget_exceeded",
                f"Estimated {est.est_rows:,} rows scanned exceeds the per-query limit of "
                f"{b.max_est_rows_per_query:,}.",
                repairable=True,
                hint=_repair_hint(est),
            )
        if b.max_bytes_per_run is not None:
            used = self.used_bytes(run_id)
            if used + size > b.max_bytes_per_run:
                left = max(b.max_bytes_per_run - used, 0)
                return HookDenial(
                    "scan_budget_exhausted",
                    f"This run has scanned about {_fmt_bytes(used)} of its "
                    f"{_fmt_bytes(b.max_bytes_per_run)} scan budget; this query needs "
                    f"{_fmt_bytes(size)} ({label}).",
                    repairable=left > 0,
                    hint=(
                        f"Only {_fmt_bytes(left)} is left. " + _repair_hint(est)
                        if left > 0
                        else "The scan budget is used up: reuse earlier result artifacts "
                        "or finish and report what you have."
                    ),
                )
        return None

    def observe(
        self, spec: ToolSpec, args: Any, ctx: RunContext, outcome: ToolOutcome
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._pending.pop(id(args), None)
        if entry is None:
            return None
        est: CostEstimate = entry["estimate"]
        reserved: int = entry["reserved"]
        scan: dict[str, Any] = {
            "estimate": est.model_dump(mode="json", exclude={"tables"}, exclude_none=True),
            "denied": entry["denied"],
        }
        if isinstance(outcome, ToolError):
            scan["executed"] = False
            true_up = 0  # not run (or failed): give the reservation back
        else:
            assert isinstance(outcome, ToolResult)
            data = outcome.data
            actual: dict[str, Any] = {}
            summary = data.get("summary")
            if isinstance(summary, dict) and "row_count" in summary:
                actual["rows_returned"] = summary["row_count"]
                actual["truncated"] = summary.get("truncated")
            if "start" in entry:
                actual["elapsed_s"] = round(self._clock() - entry["start"], 3)
            measured = data.get("bytes_scanned")
            if isinstance(measured, int):  # executors that report Spark metrics
                actual["bytes_scanned"] = measured
                if est.scan_bytes:
                    actual["estimate_ratio"] = round(measured / est.scan_bytes, 3)
            scan["executed"] = True
            scan["actual"] = actual
            true_up = actual.get("bytes_scanned", reserved)
        with self._lock:
            self._used[ctx.run_id] = max(self._used.get(ctx.run_id, 0) - reserved + true_up, 0)
        return {"scan": scan}


__all__ = [
    "Confidence",
    "CostEstimate",
    "ScanBudget",
    "ScanBudgetHook",
    "TableScan",
    "estimate_query_cost",
]
