"""Artifact toolbox: look at, reshape and chart run-scoped stored results.

Every tool takes artifact ids (never paths). ``ArtifactAccess`` resolves an id through the
``ArtifactStore`` and refuses anything not produced in the calling run (same message as an
unknown id, so another run's data is not even confirmed to exist). The polars operations
(``join_artifacts``, ``filter_artifact``, ``aggregate_artifact``) run in-process, write a NEW
artifact with provenance that names its parents and operation, and return a small summary.
``chart_spec`` renders nothing: it validates a declarative spec the web UI draws from the artifact.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, Field, model_validator

from dataworker.execution.artifacts import ArtifactRef, ArtifactStore, Provenance
from dataworker.orchestrator.phases import Phase
from dataworker.tools.common import (
    ArtifactId,
    ColumnName,
    Condition,
    StrictArgs,
    bad_condition,
    clip,
    fit_text,
    free_text,
    polars_predicate,
    redact_values_event,
)
from dataworker.tools.masking import DEFAULT_MASKER, Masker
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec

TOOLBOX = "artifacts"
MAX_INPUT_ROWS = 200_000
MAX_OUTPUT_ROWS = 200_000
MAX_PREVIEW_ROWS = 20
MAX_CHART_POINTS = 500
MAX_SERIES = 12
HEAD_ROWS = 5
EXECUTOR_VERSION = "derived-1"
_DATA = frozenset({Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY})
_BUILD = frozenset({Phase.EXECUTE, Phase.VERIFY})


class ArtifactAccess:
    """Run-scoped read access and derived-artifact writes over an ``ArtifactStore``."""

    def __init__(self, store: ArtifactStore, *, max_rows: int = MAX_INPUT_ROWS) -> None:
        self.store = store
        self.max_rows = max_rows

    @staticmethod
    def not_found(artifact_id: str) -> ToolHandlerError:
        return ToolHandlerError(
            "not_found",
            f"Artifact '{artifact_id}' does not exist in this run.",
            repairable=True,
            hint="Use an artifact_id returned by a tool call in this run (execute_sql, "
            "count_rows_where, filter_artifact, ...).",
        )

    def provenance(self, run_id: str, artifact_id: str) -> Provenance:
        try:
            prov = self.store.read_provenance(artifact_id)
        except (FileNotFoundError, ValueError, OSError):
            raise self.not_found(artifact_id) from None
        if not prov.query_id.startswith(f"{run_id}-") or prov.parquet_sha256 is None:
            raise self.not_found(artifact_id)
        return prov

    def load(self, run_id: str, artifact_id: str) -> tuple[pl.DataFrame, Provenance]:
        prov = self.provenance(run_id, artifact_id)
        if prov.row_count > self.max_rows:
            raise ToolHandlerError(
                "input_too_large",
                f"Artifact '{artifact_id}' has {prov.row_count} rows; the limit is "
                f"{self.max_rows}.",
                repairable=True,
                hint="Aggregate or filter it with SQL first, then pass the smaller artifact.",
            )
        try:
            return self.store.read_table(artifact_id), prov
        except (FileNotFoundError, ValueError, OSError):
            raise self.not_found(artifact_id) from None

    def derive(
        self,
        ctx: ToolCallContext,
        df: pl.DataFrame,
        *,
        op: str,
        parents: list[str],
        spec: dict[str, Any],
        truncated: bool,
        started: float,
        limit: int | None = None,
    ) -> ArtifactRef:
        text = f"derived:{op} parents={parents} spec={json.dumps(spec, default=str)}"[:1_000]
        prov = Provenance(
            normalized_sql=text,
            original_sql_sha256=hashlib.sha256(text.encode()).hexdigest(),
            connector_kind="derived",
            dialect="polars",
            tables=[],
            columns=df.columns,
            started_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            row_count=df.height,
            row_cap=MAX_OUTPUT_ROWS,
            truncated=truncated,
            limit_enforced=limit,
            executor_version=EXECUTOR_VERSION,
            query_id=f"{ctx.run_id}-{ctx.call_id}",
        )
        try:
            return self.store.put(df, prov)
        except Exception as exc:
            raise ToolHandlerError(
                "artifact_write_failed",
                "The result could not be saved; retry.",
                retryable=True,
            ) from exc


def _head(df: pl.DataFrame, masker: Masker, n: int = HEAD_ROWS) -> list[list[Any]]:
    rows = [[clip(v) for v in r] for r in df.head(n).iter_rows()]
    return masker.mask_rows(df.columns, rows)


def _kind(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return "number"
    if dtype in (pl.Date, pl.Datetime):
        return "time"
    if dtype == pl.Boolean:
        return "boolean"
    return "text"


# -- models ------------------------------------------------------------------------------------


class ColumnSummary(BaseModel):
    name: str
    dtype: str
    null_count: int
    distinct: int
    min: Any | None = None
    max: Any | None = None


class DescribeArtifactArgs(StrictArgs):
    artifact_id: ArtifactId = Field(description="Artifact id returned by an earlier tool call.")


class DescribeArtifactResult(BaseModel):
    artifact_id: str
    row_count: int
    truncated: bool
    produced_by: str
    parents: list[str] = Field(default_factory=list)
    columns: list[ColumnSummary]
    sql: str | None = None
    warnings: list[str] = Field(default_factory=list)


class PreviewArtifactArgs(StrictArgs):
    artifact_id: ArtifactId = Field(description="Artifact id returned by an earlier tool call.")
    offset: int = Field(default=0, ge=0, le=MAX_INPUT_ROWS, description="Rows to skip.")
    limit: int = Field(default=10, ge=1, le=MAX_PREVIEW_ROWS, description="Rows to return (1-20).")
    columns: list[ColumnName] | None = Field(
        default=None, max_length=20, description="Only these columns (default: first 20)."
    )


class PreviewArtifactResult(BaseModel):
    artifact_id: str
    columns: list[str]
    rows: list[list[Any]]
    offset: int
    row_count: int
    masked_columns: list[str] = Field(default_factory=list)


class JoinKey(StrictArgs):
    left: ColumnName = Field(description="Key column in the left artifact.")
    right: ColumnName = Field(description="Key column in the right artifact.")


class JoinArtifactsArgs(StrictArgs):
    left_artifact_id: ArtifactId = Field(description="Left artifact id (kept side of a left join).")
    right_artifact_id: ArtifactId = Field(description="Right artifact id.")
    on: list[JoinKey] = Field(min_length=1, max_length=3, description="Key column pairs to match.")
    how: Literal["inner", "left"] = Field(default="inner", description="inner or left join.")


class DerivedResult(BaseModel):
    artifact_id: str
    row_count: int
    columns: list[str]
    head: list[list[Any]]
    input_rows: int
    warnings: list[str] = Field(default_factory=list)


class OrderBy(StrictArgs):
    column: ColumnName = Field(description="Column to sort by.")
    descending: bool = Field(default=False, description="Sort high to low when true.")


class FilterArtifactArgs(StrictArgs):
    artifact_id: ArtifactId = Field(description="Artifact id to filter.")
    where: list[Condition] = Field(
        default_factory=list, max_length=8, description="Conditions, all must hold (AND)."
    )
    order_by: list[OrderBy] = Field(
        default_factory=list, max_length=3, description="Sort order applied after filtering."
    )
    limit: int | None = Field(
        default=None, ge=1, le=10_000, description="Keep only the first N rows after sorting."
    )
    columns: list[ColumnName] | None = Field(
        default=None, max_length=50, description="Keep only these columns."
    )

    @model_validator(mode="after")
    def _something(self) -> FilterArtifactArgs:
        if not (self.where or self.order_by or self.limit or self.columns):
            raise ValueError("give at least one of where, order_by, limit or columns")
        return self


AggFn = Literal["count", "count_distinct", "sum", "mean", "min", "max", "median"]


class Aggregation(StrictArgs):
    fn: AggFn = Field(description="count (rows), count_distinct, sum, mean, min, max, median.")
    column: ColumnName = Field(description="Column to aggregate; '*' only for fn=count.")
    alias: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$",
        description="Output column name (default fn_column).",
    )


class AggregateArtifactArgs(StrictArgs):
    artifact_id: ArtifactId = Field(description="Artifact id to aggregate.")
    group_by: list[ColumnName] = Field(
        default_factory=list,
        max_length=5,
        description="Grouping columns; empty gives one overall row.",
    )
    aggregations: list[Aggregation] = Field(
        min_length=1, max_length=8, description="Aggregations to compute."
    )


class ChartEncoding(BaseModel):
    x: str
    x_type: Literal["number", "time", "text", "boolean"]
    y: str
    y_type: Literal["number"] = "number"
    series: str | None = None


class ChartSpecModel(BaseModel):
    """Declarative chart the web UI draws from ``artifact_id``; contains no data."""

    version: Literal[1] = 1
    type: Literal["bar", "line", "scatter", "area"]
    artifact_id: str
    title: str
    encoding: ChartEncoding
    sort: Literal["none", "x", "y_asc", "y_desc"] = "none"
    row_count: int


class ChartSpecArgs(StrictArgs):
    artifact_id: ArtifactId = Field(description="Artifact holding the (already aggregated) data.")
    type: Literal["bar", "line", "scatter", "area"] = Field(description="Chart type.")
    x: ColumnName = Field(description="Column for the x axis.")
    y: ColumnName = Field(description="Numeric column for the y axis.")
    series: ColumnName | None = Field(
        default=None, description="Optional column that splits the data into coloured series."
    )
    title: str = free_text(120, "Chart title", min_length=3)
    sort: Literal["none", "x", "y_asc", "y_desc"] = Field(
        default="none", description="Row order the UI should apply."
    )


class ChartSpecResult(BaseModel):
    spec: ChartSpecModel
    warnings: list[str] = Field(default_factory=list)


# -- registration ------------------------------------------------------------------------------


def register_artifact_tools(
    registry: ToolRegistry,
    store: ArtifactStore,
    *,
    masker: Masker = DEFAULT_MASKER,
    access: ArtifactAccess | None = None,
) -> ArtifactAccess:
    acc = access or ArtifactAccess(store)

    def col(df: pl.DataFrame, name: str) -> str:
        by_lower = {c.lower(): c for c in df.columns}
        real = by_lower.get(name.lower())
        if real is None:
            raise ToolHandlerError(
                "unknown_column",
                f"Unknown column '{name}'.",
                repairable=True,
                hint=f"Available columns: {', '.join(df.columns[:40])}.",
            )
        return real

    def finish(
        ctx: ToolCallContext,
        df: pl.DataFrame,
        *,
        op: str,
        parents: list[str],
        spec: dict[str, Any],
        truncated: bool,
        started: float,
        input_rows: int,
        warnings: list[str],
        limit: int | None = None,
    ) -> DerivedResult:
        if df.height > MAX_OUTPUT_ROWS:
            raise ToolHandlerError(
                "result_too_large",
                f"The result would have {df.height} rows; the limit is {MAX_OUTPUT_ROWS}.",
                repairable=True,
                hint="Filter or aggregate the inputs first.",
            )
        if truncated:
            warnings = [
                "an input artifact holds a capped subset of its query result; this result "
                "describes that subset",
                *warnings,
            ]
        ref = acc.derive(
            ctx, df, op=op, parents=parents, spec=spec, truncated=truncated, started=started,
            limit=limit,
        )  # fmt: skip
        return DerivedResult(
            artifact_id=ref.artifact_id,
            row_count=df.height,
            columns=df.columns,
            head=_head(df, masker),
            input_rows=input_rows,
            warnings=warnings,
        )

    def describe_artifact(args: DescribeArtifactArgs, ctx: ToolCallContext):
        df, prov = acc.load(ctx.run_id, args.artifact_id)
        cols: list[ColumnSummary] = []
        for name in df.columns[:60]:
            s = df[name]
            lo = hi = None
            if s.dtype.is_numeric() or s.dtype in (pl.Date, pl.Datetime):
                lo, hi = clip(s.min()), clip(s.max())
            cols.append(
                ColumnSummary(
                    name=name,
                    dtype=str(s.dtype),
                    null_count=s.null_count(),
                    distinct=s.n_unique(),
                    min=None if masker.column_is_sensitive(name) else lo,
                    max=None if masker.column_is_sensitive(name) else hi,
                )
            )
        derived = prov.connector_kind == "derived"
        warnings = []
        if prov.truncated:
            warnings.append("capped subset of the query result: the real total is larger")
        if len(df.columns) > 60:
            warnings.append(f"only the first 60 of {len(df.columns)} columns are summarised")
        return DescribeArtifactResult(
            artifact_id=args.artifact_id,
            row_count=df.height,
            truncated=prov.truncated,
            produced_by=prov.normalized_sql.split(" ", 1)[0] if derived else "sql",
            parents=_parents(prov) if derived else [],
            columns=cols,
            sql=None if derived else clip(prov.normalized_sql, 500),
            warnings=warnings,
        )

    def preview_artifact(args: PreviewArtifactArgs, ctx: ToolCallContext):
        df, _ = acc.load(ctx.run_id, args.artifact_id)
        names = [col(df, c) for c in args.columns] if args.columns else df.columns[:20]
        window = df.select(names).slice(args.offset, args.limit)
        rows = [[clip(v, 200) for v in r] for r in window.iter_rows()]
        return PreviewArtifactResult(
            artifact_id=args.artifact_id,
            columns=names,
            rows=masker.mask_rows(names, rows),
            offset=args.offset,
            row_count=df.height,
            masked_columns=masker.masked_columns(names),
        )

    def join_artifacts(args: JoinArtifactsArgs, ctx: ToolCallContext):
        started = time.monotonic()
        left, lp = acc.load(ctx.run_id, args.left_artifact_id)
        right, rp = acc.load(ctx.run_id, args.right_artifact_id)
        lk = [col(left, k.left) for k in args.on]
        rk = [col(right, k.right) for k in args.on]
        for a, b in zip(lk, rk, strict=True):
            if left.schema[a] != right.schema[b]:
                raise ToolHandlerError(
                    "type_mismatch",
                    f"Key '{a}' is {left.schema[a]} but '{b}' is {right.schema[b]}.",
                    repairable=True,
                    hint="Cast one side to the other's type with SQL or execute_python first.",
                )
        warnings: list[str] = []
        lc = left.group_by(lk).len().rename({"len": "_l"})
        rc = right.group_by(rk).len().rename({"len": "_r"})
        pair = lc.join(rc, left_on=lk, right_on=rk, how="inner")
        est = int((pair["_l"] * pair["_r"]).sum() or 0)
        if args.how == "left":
            est += int(lc.join(rc, left_on=lk, right_on=rk, how="anti")["_l"].sum() or 0)
        if est > MAX_OUTPUT_ROWS:
            raise ToolHandlerError(
                "result_too_large",
                f"The join would produce about {est} rows; the limit is {MAX_OUTPUT_ROWS}.",
                repairable=True,
                hint="The keys repeat on both sides. Aggregate one side to one row per key "
                "(aggregate_artifact) or filter first.",
            )
        if right.select(rk).is_duplicated().any():
            warnings.append(
                "the right side repeats key values: left rows are multiplied (fan-out); "
                "aggregate it to one row per key before summing left-side measures"
            )
        out = left.join(
            right, left_on=lk, right_on=rk, how=args.how, suffix="_right", coalesce=False
        )
        out = out.sort(lk, maintain_order=True, nulls_last=True)
        if out.height > left.height * 1.0 and not warnings:
            warnings.append(f"the join grew the row count from {left.height} to {out.height}")
        return finish(
            ctx,
            out,
            op="join_artifacts",
            parents=[args.left_artifact_id, args.right_artifact_id],
            spec={"on": [k.model_dump() for k in args.on], "how": args.how},
            truncated=lp.truncated or rp.truncated,
            started=started,
            input_rows=left.height,
            warnings=warnings,
        )

    def filter_artifact(args: FilterArtifactArgs, ctx: ToolCallContext):
        started = time.monotonic()
        df, prov = acc.load(ctx.run_id, args.artifact_id)
        out = df.filter(polars_predicate(df, args.where)) if args.where else df
        if args.order_by:
            out = out.sort(
                [col(out, o.column) for o in args.order_by],
                descending=[o.descending for o in args.order_by],
                nulls_last=True,
                maintain_order=True,
            )
        if args.limit:
            out = out.head(args.limit)
        if args.columns:
            out = out.select([col(out, c) for c in args.columns])
        warnings = ["no rows matched"] if out.height == 0 else []
        spec = args.model_dump(mode="json", exclude={"artifact_id"})
        return finish(
            ctx,
            out,
            op="filter_artifact",
            parents=[args.artifact_id],
            spec=spec,
            truncated=prov.truncated,
            started=started,
            input_rows=df.height,
            warnings=warnings,
            limit=args.limit,
        )

    def aggregate_artifact(args: AggregateArtifactArgs, ctx: ToolCallContext):
        started = time.monotonic()
        df, prov = acc.load(ctx.run_id, args.artifact_id)
        keys = [col(df, g) for g in args.group_by]
        exprs: list[pl.Expr] = []
        names: set[str] = set(keys)
        for a in args.aggregations:
            if a.column == "*":
                if a.fn != "count":
                    raise bad_condition("column '*' is only valid with fn=count.")
                src, e = None, pl.len()
            else:
                src = col(df, a.column)
                s = pl.col(src)
                numeric = df.schema[src].is_numeric()
                if a.fn in {"sum", "mean", "median"} and not numeric:
                    raise ToolHandlerError(
                        "invalid_arguments",
                        f"{a.fn} needs a numeric column; '{src}' is {df.schema[src]}.",
                        repairable=True,
                        hint="Use count, count_distinct, min or max for text columns.",
                    )
                e = {
                    "count": s.count(),
                    "count_distinct": s.n_unique(),
                    "sum": pl.when(s.count() > 0).then(s.sum()),
                    "mean": s.mean(),
                    "min": s.min(),
                    "max": s.max(),
                    "median": s.median(),
                }[a.fn]
            alias = a.alias or (f"{a.fn}_{src}" if src else "row_count")
            if alias in names:
                raise ToolHandlerError(
                    "invalid_arguments",
                    f"Output column '{alias}' appears twice.",
                    repairable=True,
                    hint="Give each aggregation a distinct alias.",
                )
            names.add(alias)
            exprs.append(e.alias(alias))
        out = df.group_by(keys).agg(exprs).sort(keys) if keys else df.select(exprs)
        warnings = []
        if any(df[k].null_count() for k in keys):
            warnings.append("some group keys are null; they form their own group")
        return finish(
            ctx,
            out,
            op="aggregate_artifact",
            parents=[args.artifact_id],
            spec=args.model_dump(mode="json", exclude={"artifact_id"}),
            truncated=prov.truncated,
            started=started,
            input_rows=df.height,
            warnings=warnings,
        )

    def chart_spec(args: ChartSpecArgs, ctx: ToolCallContext):
        df, prov = acc.load(ctx.run_id, args.artifact_id)
        x, y = col(df, args.x), col(df, args.y)
        series = col(df, args.series) if args.series else None
        if df.height == 0:
            raise ToolHandlerError("empty_data", "The artifact has no rows to chart.")
        if df.height > MAX_CHART_POINTS:
            raise ToolHandlerError(
                "too_many_points",
                f"{df.height} rows is more than the {MAX_CHART_POINTS} a chart can show.",
                repairable=True,
                hint="Aggregate (aggregate_artifact) or keep the top N (filter_artifact with "
                "order_by and limit) first.",
            )
        for name in {x, y, *([series] if series else [])}:
            if masker.column_is_sensitive(name):
                raise ToolHandlerError(
                    "sensitive_column",
                    f"Column '{name}' is masked and cannot be charted.",
                    repairable=True,
                    hint="Chart an aggregate that does not expose it.",
                )
        if not df.schema[y].is_numeric():
            raise ToolHandlerError(
                "invalid_arguments",
                f"y column '{y}' must be numeric, it is {df.schema[y]}.",
                repairable=True,
                hint="Pick a numeric y column or aggregate first (for example a count).",
            )
        xk = _kind(df.schema[x])
        if args.type == "scatter" and xk != "number":
            raise ToolHandlerError(
                "invalid_arguments",
                f"scatter needs a numeric x column; '{x}' is {df.schema[x]}.",
                repairable=True,
                hint="Use a bar chart for categories or a line chart for time.",
            )
        if args.type in {"line", "area"} and xk in {"text", "boolean"} and args.sort == "none":
            raise ToolHandlerError(
                "invalid_arguments",
                f"A {args.type} chart over text x values has no natural order.",
                repairable=True,
                hint="Use a bar chart, or set sort='x' if the labels sort meaningfully.",
            )
        warnings: list[str] = []
        if series:
            n = df[series].n_unique()
            if n > MAX_SERIES:
                raise ToolHandlerError(
                    "too_many_series",
                    f"Series column '{series}' has {n} distinct values; the limit is {MAX_SERIES}.",
                    repairable=True,
                    hint="Keep the top groups with filter_artifact first.",
                )
        nulls = df[x].null_count() + df[y].null_count()
        if nulls:
            warnings.append(f"{nulls} null x/y values will be skipped by the chart")
        if prov.truncated:
            warnings.append("the data is a capped subset of the query result")
        if args.type == "bar" and df[y].min() is not None and df[y].min() < 0:  # type: ignore[operator]
            warnings.append("negative values in a bar chart: check the axis baseline")
        spec = ChartSpecModel(
            type=args.type,
            artifact_id=args.artifact_id,
            title=fit_text(args.title, 120, "title", warnings),
            encoding=ChartEncoding(x=x, x_type=xk, y=y, series=series),  # type: ignore[arg-type]
            sort=args.sort,
            row_count=df.height,
        )
        return ChartSpecResult(spec=spec, warnings=warnings)

    def reg(
        name: str,
        description: str,
        args_model: type[BaseModel],
        result_model: type[BaseModel],
        handler: Any,
        *,
        agents: frozenset[str],
        phases: frozenset[Phase],
        cost: CostClass,
        side_effect: SideEffect = SideEffect.READ_ONLY,
        rows_of: Any = None,
    ) -> None:
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                args_model=args_model,
                result_model=result_model,
                handler=handler,
                side_effect=side_effect,
                phases=phases,
                agents=agents,
                cost=cost,
                toolbox=TOOLBOX,
                rows_of=rows_of,
                redact_event=redact_values_event,
            )
        )

    inv_ver = frozenset({Agent.INVESTIGATOR, Agent.VERIFIER})
    head_rows = lambda r: len(r.head)  # noqa: E731

    reg(
        "describe_artifact",
        "Shape of a stored result: row count, columns with type, nulls, distinct count and range, "
        "and whether it is a capped subset. Use when: you got an artifact id and need its columns "
        "before analysing it. Not for: seeing rows (preview_artifact). Example: "
        '{"artifact_id": "art-1a2b3c"}.',
        DescribeArtifactArgs,
        DescribeArtifactResult,
        describe_artifact,
        agents=frozenset({Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER}),
        phases=_DATA | {Phase.REPORT},
        cost=CostClass.CHEAP,
    )
    reg(
        "preview_artifact",
        "A page of up to 20 rows of a stored result, personal data masked. Use when: you must see "
        "actual values of an artifact. Not for: column statistics (describe_artifact) or large "
        'reads (filter first). Example: {"artifact_id": "art-1a2b3c", "limit": 10}.',
        PreviewArtifactArgs,
        PreviewArtifactResult,
        preview_artifact,
        agents=inv_ver,
        phases=_DATA,
        cost=CostClass.CHEAP,
        rows_of=lambda r: len(r.rows),
    )
    reg(
        "join_artifacts",
        "Join two stored results on key columns into a new artifact; warns about row fan-out. "
        "Use when: combining results of two queries. Not for: tables (use SQL joins; find_joins "
        'tells which keys). Example: {"left_artifact_id": "art-a", "right_artifact_id": "art-b", '
        '"on": [{"left": "order_id", "right": "order_id"}]}.',
        JoinArtifactsArgs,
        DerivedResult,
        join_artifacts,
        agents=inv_ver,
        phases=_BUILD,
        cost=CostClass.MODERATE,
        side_effect=SideEffect.STATE_WRITE,
        rows_of=head_rows,
    )
    reg(
        "filter_artifact",
        "Keep matching rows of a stored result, optionally sorted, limited and column-pruned, as "
        "a new artifact. Use when: narrowing or taking the top N rows of a result. Not for: "
        "fresh data (SQL) or grouping (aggregate_artifact). Example: "
        '{"artifact_id": "art-a", "where": [{"column": "status", "op": "eq", "value": "late"}]}.',
        FilterArtifactArgs,
        DerivedResult,
        filter_artifact,
        agents=inv_ver,
        phases=_BUILD,
        cost=CostClass.CHEAP,
        side_effect=SideEffect.STATE_WRITE,
        rows_of=head_rows,
    )
    reg(
        "aggregate_artifact",
        "Group a stored result and compute count, sum, mean, min, max, median or distinct count, "
        "as a new artifact. Use when: summarising an artifact by one or more columns. Not for: "
        "aggregating a table (SQL) or tests (stats tools). Example: "
        '{"artifact_id": "art-a", "group_by": ["state"], "aggregations": '
        '[{"fn": "sum", "column": "price"}]}.',
        AggregateArtifactArgs,
        DerivedResult,
        aggregate_artifact,
        agents=inv_ver,
        phases=_BUILD,
        cost=CostClass.CHEAP,
        side_effect=SideEffect.STATE_WRITE,
        rows_of=head_rows,
    )
    reg(
        "chart_spec",
        "Validate and return a declarative bar, line, scatter or area chart spec for a stored "
        "result; nothing is drawn here, the web UI renders it. Use when: a figure belongs in the "
        "report. Not for: numbers or tables. Example: "
        '{"artifact_id": "art-a", "type": "bar", "x": "state", "y": "revenue", "title": '
        '"Revenue by state"}.',
        ChartSpecArgs,
        ChartSpecResult,
        chart_spec,
        agents=frozenset({Agent.INVESTIGATOR, Agent.REPORTER}),
        phases=frozenset({Phase.EXECUTE, Phase.REPORT}),
        cost=CostClass.CHEAP,
    )
    return acc


def _parents(prov: Provenance) -> list[str]:
    text = prov.normalized_sql
    start, end = text.find("parents=["), text.find("]", text.find("parents=["))
    if start < 0 or end < 0:
        return []
    return [p.strip(" '\"") for p in text[start + 9 : end].split(",") if p.strip(" '\"")]
