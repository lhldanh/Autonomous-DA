"""Statistics tools (ADA-111): registry wrappers over the pure functions in ``dataworker.stats``.

The agent names an ``artifact_id`` (a result produced by ``execute_sql``/``sample_table``) and
column names. Trusted code resolves the id through the ``ArtifactStore`` (ids are validated
there; no file path ever comes from the model), reads the Parquet with polars and runs the
functions in-process: no sandbox, no network, no writes. Results are small and always carry
``interpretation_warnings``.
"""

from __future__ import annotations

from typing import Annotated, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from dataworker import stats
from dataworker.execution.artifacts import ArtifactStore
from dataworker.stats.multiple import multiple_comparison_warning
from dataworker.stats.results import StatResult
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import (
    Agent,
    CostClass,
    Phase,
    SideEffect,
    ToolCallContext,
    ToolSpec,
)

TOOLBOX = "stats"
_PHASES = frozenset({Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY})
_AGENTS = frozenset({Agent.INVESTIGATOR, Agent.VERIFIER})
MAX_ROWS = 200_000
MAX_CATEGORIES = 50
DEFAULT_CALLS_PER_TOOL = 20

ArtifactId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
ColumnName = Annotated[str, StringConstraints(min_length=1, max_length=128)]

TOOL_NAMES = (
    "describe_data",
    "correlation",
    "linear_regression",
    "compare_groups",
    "chi_square",
    "adjust_p_values",
)


def stats_call_limits(per_tool: int = DEFAULT_CALLS_PER_TOOL) -> dict[str, int]:
    """Per-run call limits for the stats tools; merge into ``ToolBudget.max_calls_per_tool``."""
    return dict.fromkeys(TOOL_NAMES, per_tool)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


_ART = "Artifact id returned by a SQL tool (the stored result to analyse)."


class DescribeArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    column: ColumnName = Field(description="Numeric column to describe.")
    outliers: Literal["none", "iqr", "zscore"] = Field(
        default="none", description="Also flag outliers with this method."
    )
    bootstrap: Literal["none", "mean", "median"] = Field(
        default="none", description="Also give a seeded bootstrap 95% CI of this statistic."
    )


class CorrelationArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    x: ColumnName = Field(description="First numeric column.")
    y: ColumnName = Field(description="Second numeric column.")
    method: Literal["pearson", "spearman"] = Field(
        default="pearson", description="spearman is rank-based (robust to outliers, monotone)."
    )


class RegressionArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    x: ColumnName = Field(description="Numeric predictor column.")
    y: ColumnName = Field(description="Numeric response column.")


class CompareArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    value_column: ColumnName = Field(description="Numeric column to compare between two groups.")
    group_column: ColumnName = Field(description="Column that defines the groups.")
    group_a: str | None = Field(
        default=None, description="Label of group A; optional if the column has exactly 2 values."
    )
    group_b: str | None = Field(
        default=None, description="Label of group B; optional if the column has exactly 2 values."
    )


class ChiSquareArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    column_a: ColumnName = Field(description="First categorical column (table rows).")
    column_b: ColumnName = Field(description="Second categorical column (table columns).")


class AdjustArgs(_Args):
    p_values: list[float] = Field(
        min_length=1, max_length=1_000, description="Raw p-values of the family of tests."
    )
    method: Literal["bonferroni", "benjamini_hochberg"] = Field(
        default="benjamini_hochberg", description="Correction method."
    )
    alpha: float = Field(default=0.05, gt=0, lt=1, description="Significance level.")


class _ToolResult(BaseModel):
    artifact_id: str | None = None
    interpretation_warnings: list[str] = Field(default_factory=list)


class DescribeResult(_ToolResult):
    column: str
    description: stats.DescriptiveResult
    outliers: stats.OutlierResult | None = None
    bootstrap: stats.BootstrapResult | None = None


class CorrelationToolResult(_ToolResult):
    x: str
    y: str
    result: stats.CorrelationResult


class RegressionToolResult(_ToolResult):
    x: str
    y: str
    result: stats.RegressionResult


class CompareResult(_ToolResult):
    value_column: str
    group_a: str
    group_b: str
    result: stats.GroupComparison


class ChiSquareToolResult(_ToolResult):
    column_a: str
    column_b: str
    n_rows: int
    n_cols: int
    result: stats.ChiSquareResult


class AdjustResult(_ToolResult):
    result: stats.PAdjustResult


def _quiet[T: StatResult](res: T) -> tuple[T, list[str]]:
    """Split a result from its warnings so the tool result lists each warning once."""
    return res.model_copy(update={"interpretation_warnings": []}), res.interpretation_warnings


def _stats_error(exc: stats.StatsError) -> ToolHandlerError:
    return ToolHandlerError("invalid_data", str(exc), repairable=True)


def _norm(label: object) -> str:
    return "<null>" if label is None else str(label)


def register_stats_tools(registry: ToolRegistry, store: ArtifactStore) -> None:
    def load(artifact_id: str, run_id: str) -> tuple[pl.DataFrame, list[str]]:
        warnings: list[str] = []
        try:
            # An artifact of another run is "not found", same message as a missing one.
            if not store.read_provenance(artifact_id).query_id.startswith(f"{run_id}-"):
                raise FileNotFoundError(artifact_id)
            df = store.read_table(artifact_id)
        except (FileNotFoundError, ValueError, OSError) as exc:
            raise ToolHandlerError(
                "not_found",
                f"No artifact '{artifact_id}'.",
                repairable=True,
                hint="Use the artifact_id returned by execute_sql or sample_table.",
            ) from exc
        try:
            if store.read_provenance(artifact_id).truncated:
                warnings.append(
                    "the artifact holds a capped subset of the query result; statistics describe "
                    "that subset, not the full data"
                )
        except (FileNotFoundError, ValueError, OSError):
            pass
        if df.height > MAX_ROWS:
            warnings.append(f"only the first {MAX_ROWS} of {df.height} rows were analysed")
            df = df.head(MAX_ROWS)
        return df, warnings

    def column(df: pl.DataFrame, name: str, *, numeric: bool) -> pl.Series:
        if name not in df.columns:
            raise ToolHandlerError(
                "unknown_column",
                f"Column '{name}' is not in the artifact.",
                repairable=True,
                hint=f"Columns: {', '.join(df.columns)}.",
            )
        s = df[name]
        if numeric and not (s.dtype.is_numeric() and s.dtype != pl.Boolean):
            raise ToolHandlerError(
                "invalid_column_type",
                f"Column '{name}' is {s.dtype}, not numeric.",
                repairable=True,
                hint="Cast it in SQL (CAST(col AS DOUBLE)) and re-run the query.",
            )
        return s

    def describe_data(args: DescribeArgs, ctx: ToolCallContext) -> DescribeResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        values = column(df, args.column, numeric=True).to_list()
        try:
            desc, w = _quiet(stats.describe(values))
            warns += w
            out = bs = None
            if args.outliers != "none":
                out, w = _quiet(stats.detect_outliers(values, args.outliers))
                warns += w
            if args.bootstrap != "none":
                bs, w = _quiet(stats.bootstrap_ci(values, args.bootstrap))
                warns += w
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return DescribeResult(
            artifact_id=args.artifact_id,
            column=args.column,
            description=desc,
            outliers=out,
            bootstrap=bs,
            interpretation_warnings=list(dict.fromkeys(warns)),
        )

    def correlation(args: CorrelationArgs, ctx: ToolCallContext) -> CorrelationToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        xs = column(df, args.x, numeric=True).to_list()
        ys = column(df, args.y, numeric=True).to_list()
        try:
            res, w = _quiet(stats.correlation(xs, ys, args.method))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return CorrelationToolResult(
            artifact_id=args.artifact_id,
            x=args.x,
            y=args.y,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def linear_regression(args: RegressionArgs, ctx: ToolCallContext) -> RegressionToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        xs = column(df, args.x, numeric=True).to_list()
        ys = column(df, args.y, numeric=True).to_list()
        try:
            res, w = _quiet(stats.linear_regression(xs, ys))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return RegressionToolResult(
            artifact_id=args.artifact_id,
            x=args.x,
            y=args.y,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def compare_groups(args: CompareArgs, ctx: ToolCallContext) -> CompareResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        values = column(df, args.value_column, numeric=True)
        groups = column(df, args.group_column, numeric=False)
        labels = [_norm(g) for g in groups.to_list()]
        present = sorted(
            {lab for lab, v in zip(labels, values.to_list(), strict=True) if v is not None}
        )
        a, b = args.group_a, args.group_b
        if a is None or b is None:
            if len(present) != 2:
                raise ToolHandlerError(
                    "invalid_arguments",
                    f"Column '{args.group_column}' has {len(present)} groups; name two.",
                    repairable=True,
                    hint=f"Groups: {', '.join(present[:20])}"
                    + (" ..." if len(present) > 20 else ""),
                )
            a, b = present
        if a == b:
            raise ToolHandlerError("invalid_arguments", "group_a and group_b must differ.")
        for g in (a, b):
            if g not in present:
                raise ToolHandlerError(
                    "invalid_arguments",
                    f"Group '{g}' not found in '{args.group_column}'.",
                    repairable=True,
                    hint=f"Groups: {', '.join(present[:20])}",
                )
        vals = values.to_list()
        xa = [v for lab, v in zip(labels, vals, strict=True) if lab == a]
        xb = [v for lab, v in zip(labels, vals, strict=True) if lab == b]
        try:
            res, w = _quiet(stats.compare_groups(xa, xb))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        res = res.model_copy(
            update={
                "welch": res.welch.model_copy(update={"interpretation_warnings": []}),
                "mann_whitney": res.mann_whitney.model_copy(update={"interpretation_warnings": []}),
            }
        )
        if len(present) > 2:
            pairs = len(present) * (len(present) - 1) // 2
            w.append(f"'{args.group_column}' has {len(present)} groups; only two were compared.")
            extra = multiple_comparison_warning(pairs)
            if extra:
                w.append(extra)
        return CompareResult(
            artifact_id=args.artifact_id,
            value_column=args.value_column,
            group_a=a,
            group_b=b,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def chi_square(args: ChiSquareArgs, ctx: ToolCallContext) -> ChiSquareToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        ca = column(df, args.column_a, numeric=False)
        cb = column(df, args.column_b, numeric=False)
        counts: dict[tuple[str, str], int] = {}
        for va, vb in zip(ca.to_list(), cb.to_list(), strict=True):
            if va is None or vb is None:
                continue
            key = (_norm(va), _norm(vb))
            counts[key] = counts.get(key, 0) + 1
        rows = sorted({k[0] for k in counts})
        cols = sorted({k[1] for k in counts})
        if len(rows) > MAX_CATEGORIES or len(cols) > MAX_CATEGORIES:
            raise ToolHandlerError(
                "invalid_data",
                f"Too many categories ({len(rows)} x {len(cols)}; max {MAX_CATEGORIES} each).",
                repairable=True,
                hint="Group rare categories in SQL (CASE WHEN ... ELSE 'other') and re-run.",
            )
        dropped = df.height - sum(counts.values())
        if dropped:
            warns.append(f"{dropped} row(s) with a null in either column were excluded")
        table = [[counts.get((r, c), 0) for c in cols] for r in rows]
        try:
            res, w = _quiet(stats.chi_square_independence(table))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        res = res.model_copy(
            update={"expected": [[round(e, 3) for e in row] for row in res.expected][:10]}
        )
        return ChiSquareToolResult(
            artifact_id=args.artifact_id,
            column_a=args.column_a,
            column_b=args.column_b,
            n_rows=len(rows),
            n_cols=len(cols),
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def adjust_p_values(args: AdjustArgs, ctx: ToolCallContext) -> AdjustResult:
        try:
            res, w = _quiet(stats.adjust_p_values(args.p_values, args.method, args.alpha))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return AdjustResult(result=res, interpretation_warnings=w)

    def spec(name: str, description: str, args_model, result_model, handler) -> None:
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                args_model=args_model,
                result_model=result_model,
                handler=handler,
                side_effect=SideEffect.READ_ONLY,
                phases=_PHASES,
                agents=_AGENTS,
                cost=CostClass.CHEAP,
                toolbox=TOOLBOX,
            )
        )

    spec(
        "describe_data",
        "Descriptive statistics of one numeric column of a stored result (n, mean, sd, quartiles, "
        "skew), optionally with outlier flags and a seeded bootstrap CI. Read the warnings.",
        DescribeArgs,
        DescribeResult,
        describe_data,
    )
    spec(
        "correlation",
        "Pearson or Spearman correlation of two numeric columns with n, 95% CI and p-value.",
        CorrelationArgs,
        CorrelationToolResult,
        correlation,
    )
    spec(
        "linear_regression",
        "Simple linear regression y ~ x: slope, intercept, R^2, slope CI and p-value.",
        RegressionArgs,
        RegressionToolResult,
        linear_regression,
    )
    spec(
        "compare_groups",
        "Compare a numeric column between two groups: Welch t-test, Mann-Whitney U, Cohen's d "
        "and rank-biserial effect sizes.",
        CompareArgs,
        CompareResult,
        compare_groups,
    )
    spec(
        "chi_square",
        "Chi-square test of independence between two categorical columns (Cramer's V effect "
        "size, expected-count warnings).",
        ChiSquareArgs,
        ChiSquareToolResult,
        chi_square,
    )
    spec(
        "adjust_p_values",
        "Bonferroni or Benjamini-Hochberg adjustment of a family of p-values when you ran "
        "several tests.",
        AdjustArgs,
        AdjustResult,
        adjust_p_values,
    )


__all__ = ["TOOLBOX", "TOOL_NAMES", "register_stats_tools", "stats_call_limits"]
