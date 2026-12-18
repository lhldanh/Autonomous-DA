"""Statistics tools (ADA-111): registry wrappers over the pure functions in ``dataworker.stats``.

The agent names an ``artifact_id`` (a result produced by ``execute_sql``/``sample_table``) and
column names. Trusted code resolves the id through the ``ArtifactStore`` (ids are validated
there; no file path ever comes from the model), reads the Parquet with polars and runs the
functions in-process: no sandbox, no network, no writes. Results are small and always carry
``interpretation_warnings``.
"""

from __future__ import annotations

import math
import random
import re
import statistics
from typing import Annotated, Literal

import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from dataworker import stats
from dataworker.execution.artifacts import ArtifactStore
from dataworker.stats.compact import (
    MAX_GROUPS_LIMIT,
    HeterogeneityView,
    clamp_max_groups,
    compact_json,
    heterogeneity_view,
)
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
MAX_LOGISTIC_ROWS = 100_000  # pure-Python Newton fit: ~4 s at 12 predictors
MAX_ADJUST_SHOWN = 100
MAX_PREDICTORS = stats.models.MAX_PREDICTORS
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
    "logistic_regression",
    "proportion_test",
    "mann_whitney",
    "compare_means_summary",
    "heterogeneity_test",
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
    method: Literal["bonferroni", "holm", "benjamini_hochberg"] = Field(
        default="benjamini_hochberg",
        description="Correction method (holm: familywise, never weaker than bonferroni).",
    )
    alpha: float = Field(default=0.05, gt=0, lt=1, description="Significance level.")


class LogisticArgs(_Args):
    artifact_id: ArtifactId = Field(description=_ART)
    outcome: Annotated[str, StringConstraints(min_length=1, max_length=160)] = Field(
        description=(
            "Binary outcome: a 0/1 or boolean column, or a threshold spec on a numeric column "
            "such as 'review_score <= 2' (operators <, <=, >, >=, ==, !=). Rows where it is null "
            "are dropped."
        )
    )
    predictors: list[ColumnName] = Field(
        min_length=1,
        max_length=MAX_PREDICTORS,
        description=f"Numeric predictor columns (1 to {MAX_PREDICTORS}).",
    )
    standardize: bool = Field(
        default=False,
        description="Report coefficients per 1 SD of each predictor instead of per unit.",
    )


class ProportionArgs(_Args):
    artifact_id: ArtifactId | None = Field(
        default=None,
        description=(
            "Artifact with the rows (outcome + group_column) or one row per group "
            "(group_column + successes_column + n_column)."
        ),
    )
    outcome: Annotated[str, StringConstraints(min_length=1, max_length=160)] | None = Field(
        default=None,
        description="0/1 or boolean column, or a threshold spec like 'review_score <= 2'.",
    )
    group_column: ColumnName | None = Field(default=None, description="Column defining groups.")
    successes_column: ColumnName | None = Field(
        default=None, description="Per-group mode: numeric column with the successes of the group."
    )
    n_column: ColumnName | None = Field(
        default=None, description="Per-group mode: numeric column with the size of the group."
    )
    group_a: str | None = Field(default=None, description="Label of group A (optional if 2).")
    group_b: str | None = Field(default=None, description="Label of group B (optional if 2).")
    successes_a: int | None = Field(default=None, ge=0, description="Counts mode: successes in A.")
    n_a: int | None = Field(default=None, ge=1, description="Counts mode: size of A.")
    successes_b: int | None = Field(default=None, ge=0, description="Counts mode: successes in B.")
    n_b: int | None = Field(default=None, ge=1, description="Counts mode: size of B.")
    max_groups: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GROUPS_LIMIT,
        description=(
            "Rows of the per-group / pairwise tables to show (default 15, max "
            f"{MAX_GROUPS_LIMIT}); the summary statistics always cover every group."
        ),
    )

    @model_validator(mode="after")
    def _one_mode(self) -> ProportionArgs:
        counts = [self.successes_a, self.n_a, self.successes_b, self.n_b]
        rows = [self.artifact_id, self.outcome, self.group_column]
        per_group = [self.artifact_id, self.successes_column, self.n_column, self.group_column]
        if all(c is not None for c in counts) and all(
            a is None for a in (*rows, self.successes_column, self.n_column)
        ):
            return self
        if (
            all(a is not None for a in rows)
            and all(c is None for c in counts)
            and self.successes_column is None
            and self.n_column is None
        ):
            return self
        if (
            all(a is not None for a in per_group)
            and all(c is None for c in counts)
            and self.outcome is None
        ):
            return self
        raise ValueError(
            "give either the four counts (successes_a, n_a, successes_b, n_b), or "
            "artifact_id + outcome + group_column (one row per observation), or artifact_id + "
            "group_column + successes_column + n_column (one row per group); do not mix them"
        )


class MeansSummaryArgs(_Args):
    artifact_id: ArtifactId = Field(
        description="Artifact with ONE ROW PER GROUP (from a SQL GROUP BY), not raw rows."
    )
    group_column: ColumnName | None = Field(
        default=None, description="Column with the group label (auto-detected if omitted)."
    )
    n_column: ColumnName | None = Field(
        default=None, description="Column with the group size, e.g. COUNT(*) (auto: n/count)."
    )
    mean_column: ColumnName | None = Field(
        default=None, description="Column with the group mean, e.g. AVG(x) (auto: mean/avg)."
    )
    sd_column: ColumnName | None = Field(
        default=None,
        description="Column with the sample SD, e.g. STDDEV_SAMP(x) (auto: sd/std/stddev).",
    )
    variance_column: ColumnName | None = Field(
        default=None,
        description="Column with the sample variance, e.g. VAR_SAMP(x), instead of sd_column.",
    )
    max_groups: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GROUPS_LIMIT,
        description=(
            "Rows of the per-group / pairwise tables to show (default 15, max "
            f"{MAX_GROUPS_LIMIT}); the summary statistics always cover every group."
        ),
    )

    @model_validator(mode="after")
    def _sd_or_variance(self) -> MeansSummaryArgs:
        if self.sd_column is not None and self.variance_column is not None:
            raise ValueError("give sd_column or variance_column, not both")
        return self


class HeterogeneityArgs(_Args):
    artifact_id: ArtifactId = Field(
        description=(
            "Artifact with ONE ROW PER GROUP holding both arms' summaries (a SQL GROUP BY on "
            "group x arm, pivoted to one row per group), never raw rows."
        )
    )
    group_column: ColumnName = Field(description="Column with the group label, e.g. category.")
    kind: Literal["means", "proportions"] = Field(
        description="means: n, mean, sd per arm; proportions: n and successes per arm."
    )
    n_a_column: ColumnName = Field(description="Column with the size of arm A in the group.")
    n_b_column: ColumnName = Field(description="Column with the size of arm B in the group.")
    mean_a_column: ColumnName | None = Field(default=None, description="means: AVG of arm A.")
    sd_a_column: ColumnName | None = Field(default=None, description="means: STDDEV_SAMP of A.")
    mean_b_column: ColumnName | None = Field(default=None, description="means: AVG of arm B.")
    sd_b_column: ColumnName | None = Field(default=None, description="means: STDDEV_SAMP of B.")
    successes_a_column: ColumnName | None = Field(
        default=None, description="proportions: successes in arm A."
    )
    successes_b_column: ColumnName | None = Field(
        default=None, description="proportions: successes in arm B."
    )
    arm_a: Annotated[str, StringConstraints(max_length=80)] = Field(
        default="A", description="Name of arm A, e.g. 'late'; the effect is A minus B."
    )
    arm_b: Annotated[str, StringConstraints(max_length=80)] = Field(
        default="B", description="Name of arm B, e.g. 'on time'."
    )
    max_groups: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GROUPS_LIMIT,
        description=(
            "Rows of the per-group / pairwise tables to show (default 15, max "
            f"{MAX_GROUPS_LIMIT}); the summary statistics always cover every group."
        ),
    )

    @model_validator(mode="after")
    def _columns_for_kind(self) -> HeterogeneityArgs:
        means = [self.mean_a_column, self.sd_a_column, self.mean_b_column, self.sd_b_column]
        props = [self.successes_a_column, self.successes_b_column]
        if self.kind == "means":
            if any(c is None for c in means) or any(c is not None for c in props):
                raise ValueError(
                    "kind 'means' needs mean_a_column, sd_a_column, mean_b_column, sd_b_column "
                    "and no successes columns"
                )
        elif any(c is None for c in props) or any(c is not None for c in means):
            raise ValueError(
                "kind 'proportions' needs successes_a_column and successes_b_column and no "
                "mean/sd columns"
            )
        return self


class MannWhitneyArgs(CompareArgs):
    pass


class _ToolResult(BaseModel):
    artifact_id: str | None = None
    interpretation_warnings: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _for_model(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        """JSON for the agent: 4 significant digits, long tables after the statistics, the
        (usually longer) warnings last, so a cut at the gateway cap never hides a statistic."""
        data = handler(self)
        if info.mode != "json" or not isinstance(data, dict):
            return data
        data = compact_json(data)
        if "interpretation_warnings" in data:
            data["interpretation_warnings"] = data.pop("interpretation_warnings")
        return data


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
    n_rejected: int
    rejected_indices: list[int]
    result: stats.PAdjustResult


class LogisticToolResult(_ToolResult):
    outcome: str
    predictors: list[str]
    n_rows_input: int
    n_dropped_missing: int
    result: stats.LogisticResult


class ProportionToolResult(_ToolResult):
    outcome: str | None = None
    group_column: str | None = None
    group_a: str | None = None
    group_b: str | None = None
    result: stats.ProportionTestResult | None = None  # two groups
    groups_total: int | None = None
    groups_shown: int | None = None
    pairwise_total: int | None = None
    pairwise_shown: int | None = None
    homogeneity: stats.ProportionHomogeneityResult | None = None  # 3+ groups (per-group rows)


class MeansSummaryToolResult(_ToolResult):
    group_column: str
    n_column: str
    mean_column: str
    spread_column: str
    groups_total: int
    groups_shown: int
    pairwise_total: int
    pairwise_shown: int
    result: stats.MeansSummaryResult


class HeterogeneityToolResult(_ToolResult):
    group_column: str
    arm_a: str
    arm_b: str
    result: HeterogeneityView


class MannWhitneyToolResult(_ToolResult):
    value_column: str
    group_a: str
    group_b: str
    median_a: float
    median_b: float
    common_language_effect: float  # P(a > b) + 0.5 P(a = b)
    result: stats.MannWhitneyResult


_THRESHOLD = re.compile(r"^(.+?)\s*(<=|>=|==|!=|<|>|=)\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")


def _quiet[T: StatResult](res: T) -> tuple[T, list[str]]:
    """Split a result from its warnings so the tool result lists each warning once."""
    return res.model_copy(update={"interpretation_warnings": []}), res.interpretation_warnings


def _stats_error(exc: stats.StatsError) -> ToolHandlerError:
    return ToolHandlerError("invalid_data", str(exc), repairable=True)


def _norm(label: object) -> str:
    return "<null>" if label is None else str(label)


_N_NAMES = (("n", "count", "cnt", "n_obs", "num_rows", "rows"), ("count", "_n", "n_"))
_MEAN_NAMES = (("mean", "avg", "average"), ("mean", "avg", "average"))
_SD_NAMES = (
    ("sd", "std", "stdev", "std_dev", "stddev", "stddev_samp"),
    ("stddev", "std_dev", "stdev", "_sd", "sd_", "std"),
)
_VAR_NAMES = (("var", "variance", "var_samp", "var_sample"), ("variance", "var_"))


def _match(numeric: list[str], names: tuple[tuple[str, ...], tuple[str, ...]]) -> str | None:
    """The one numeric column whose name equals one of ``names[0]`` or, failing that, contains one
    of ``names[1]`` (case-insensitive); ``None`` when there is none or it is ambiguous."""
    exact, hints = names
    for hit in (
        [c for c in numeric if c.lower() in exact],
        [c for c in numeric if any(h in c.lower() for h in hints)],
    ):
        if hit:
            return hit[0] if len(hit) == 1 else None
    return None


def _detect(
    numeric: list[str], role: str, names: tuple[tuple[str, ...], tuple[str, ...]], cols: list[str]
) -> str:
    found = _match(numeric, names)
    if found is None:
        raise ToolHandlerError(
            "invalid_arguments",
            f"Cannot tell which column holds the {role}.",
            repairable=True,
            hint=f"Name it explicitly. Columns: {', '.join(cols)}.",
        )
    return found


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
                    "that subset, not the full data. Aggregate in SQL instead (per group COUNT, "
                    "AVG, STDDEV_SAMP, or successes and n) and test that with "
                    "compare_means_summary or proportion_test"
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

    def two_groups(
        values: pl.Series, groups: pl.Series, args: CompareArgs
    ) -> tuple[str, str, list[str], list[float | None], list[float | None]]:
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
        return a, b, present, xa, xb

    def compare_groups(args: CompareArgs, ctx: ToolCallContext) -> CompareResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        values = column(df, args.value_column, numeric=True)
        groups = column(df, args.group_column, numeric=False)
        a, b, present, xa, xb = two_groups(values, groups, args)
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
            update={"expected": [[round(e, 3) for e in row[:10]] for row in res.expected[:10]]}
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

    def binary_outcome(df: pl.DataFrame, spec_text: str) -> tuple[list[int | None], str]:
        """The 0/1 outcome (None where it is missing) and a normalized label for it."""
        spec_text = spec_text.strip()
        if spec_text in df.columns:
            s = df[spec_text]
            if s.dtype == pl.Boolean:
                return [None if v is None else int(v) for v in s.to_list()], spec_text
            if s.dtype.is_numeric():
                vals = s.to_list()
                if any(
                    v is not None
                    and not (isinstance(v, float) and math.isnan(v))
                    and v not in (0, 1)
                    for v in vals
                ):
                    raise ToolHandlerError(
                        "invalid_column_type",
                        f"Column '{spec_text}' is numeric with values other than 0/1.",
                        repairable=True,
                        hint=f"Pass a threshold spec such as '{spec_text} <= 2' instead.",
                    )
                return [
                    None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v)
                    for v in vals
                ], spec_text
            raise ToolHandlerError(
                "invalid_column_type",
                f"Column '{spec_text}' is {s.dtype}; the outcome must be 0/1, boolean or a "
                "numeric threshold spec.",
                repairable=True,
                hint="Make a 0/1 column with CASE in SQL, or use a spec like 'col <= 2'.",
            )
        m = _THRESHOLD.match(spec_text)
        if m is None or m.group(1).strip() not in df.columns:
            raise ToolHandlerError(
                "unknown_column",
                f"Outcome '{spec_text}' is neither a column nor a threshold spec on one.",
                repairable=True,
                hint=f"Columns: {', '.join(df.columns)}. Spec form: 'column <= 2'.",
            )
        col = m.group(1).strip()
        vals = column(df, col, numeric=True).to_list()
        limit = float(m.group(3))
        ops = {
            "<": lambda v: v < limit,
            "<=": lambda v: v <= limit,
            ">": lambda v: v > limit,
            ">=": lambda v: v >= limit,
            "==": lambda v: v == limit,
            "=": lambda v: v == limit,
            "!=": lambda v: v != limit,
        }
        test = ops[m.group(2)]
        out = [
            None if v is None or (isinstance(v, float) and math.isnan(v)) else int(test(v))
            for v in vals
        ]
        return out, f"{col} {m.group(2)} {m.group(3)}"

    def logistic_regression(args: LogisticArgs, ctx: ToolCallContext) -> LogisticToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        outcome, label = binary_outcome(df, args.outcome)
        if len(set(args.predictors)) != len(args.predictors):
            raise ToolHandlerError("invalid_arguments", "Predictors must be distinct.")
        cols = []
        for name in args.predictors:
            if name == args.outcome.strip():
                raise ToolHandlerError(
                    "invalid_arguments", f"'{name}' is the outcome; it cannot also be a predictor."
                )
            cols.append(column(df, name, numeric=True).to_list())
        m = _THRESHOLD.match(args.outcome.strip())
        if m is not None and m.group(1).strip() in args.predictors:
            raise ToolHandlerError(
                "invalid_arguments",
                f"'{m.group(1).strip()}' defines the outcome; it cannot also be a predictor.",
                repairable=True,
            )
        keep: list[int] = []
        for i, yi in enumerate(outcome):
            if yi is None:
                continue
            if all(c[i] is not None and math.isfinite(c[i]) for c in cols):
                keep.append(i)
        dropped = df.height - len(keep)
        if dropped:
            warns.append(
                f"{dropped} of {df.height} row(s) with a missing outcome or predictor were dropped"
            )
        if len(keep) > MAX_LOGISTIC_ROWS:
            warns.append(
                f"fitted on a seeded random sample of {MAX_LOGISTIC_ROWS} of {len(keep)} rows"
            )
            keep = sorted(random.Random(0).sample(keep, MAX_LOGISTIC_ROWS))
        y = [int(outcome[i] or 0) for i in keep]
        x = [[float(c[i]) for c in cols] for i in keep]
        try:
            res, w = _quiet(
                stats.logistic_regression(y, x, args.predictors, standardize=args.standardize)
            )
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return LogisticToolResult(
            artifact_id=args.artifact_id,
            outcome=label,
            predictors=args.predictors,
            n_rows_input=df.height,
            n_dropped_missing=dropped,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def integer_column(df: pl.DataFrame, name: str) -> list[int | None]:
        out: list[int | None] = []
        for v in column(df, name, numeric=True).to_list():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                out.append(None)
            elif float(v) != int(v):
                raise ToolHandlerError(
                    "invalid_data", f"Column '{name}' must hold whole counts, found {v}."
                )
            else:
                out.append(int(v))
        return out

    def proportion_per_group(args: ProportionArgs, ctx: ToolCallContext) -> ProportionToolResult:
        assert args.artifact_id is not None and args.group_column is not None
        assert args.successes_column is not None and args.n_column is not None
        df, warns = load(args.artifact_id, ctx.run_id)
        labels = [_norm(g) for g in column(df, args.group_column, numeric=False).to_list()]
        xs = integer_column(df, args.successes_column)
        ns = integer_column(df, args.n_column)
        rows = [(lab, x, n) for lab, x, n in zip(labels, xs, ns, strict=True)]
        usable = [(lab, x, n) for lab, x, n in rows if x is not None and n is not None]
        if len(usable) < len(rows):
            warns.append(
                f"{len(rows) - len(usable)} group row(s) with a missing count were skipped"
            )
        if args.group_a is not None or args.group_b is not None:
            wanted = {args.group_a, args.group_b}
            usable = [r for r in usable if r[0] in wanted]
        if len(usable) < 2:
            raise ToolHandlerError(
                "invalid_data",
                f"Need at least 2 groups with counts; found {len(usable)}.",
                repairable=True,
                hint="Return one row per group: label, successes (SUM/COUNT of the event), n.",
            )
        groups = [(lab, int(x), int(n)) for lab, x, n in usable]  # type: ignore[arg-type]
        try:
            if len(groups) == 2:
                (la, xa, na), (lb, xb, nb) = groups
                res, w = _quiet(stats.two_proportion_z_test(xa, na, xb, nb))
                return ProportionToolResult(
                    artifact_id=args.artifact_id,
                    group_column=args.group_column,
                    group_a=la,
                    group_b=lb,
                    result=res,
                    interpretation_warnings=list(dict.fromkeys(warns + w)),
                )
            homog, w = _quiet(stats.proportions_homogeneity(groups))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        cap = clamp_max_groups(args.max_groups)
        n_groups, n_pairs = len(homog.groups), len(homog.pairwise)
        homog = homog.model_copy(
            update={
                "groups": sorted(homog.groups, key=lambda g: -g.n)[:cap],
                "pairwise": sorted(homog.pairwise, key=lambda p: p.p_adjusted)[:cap],
            }
        )
        return ProportionToolResult(
            artifact_id=args.artifact_id,
            group_column=args.group_column,
            groups_total=n_groups,
            groups_shown=len(homog.groups),
            pairwise_total=n_pairs,
            pairwise_shown=len(homog.pairwise),
            homogeneity=homog,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def proportion_test(args: ProportionArgs, ctx: ToolCallContext) -> ProportionToolResult:
        if args.artifact_id is None:
            assert args.successes_a is not None and args.n_a is not None
            assert args.successes_b is not None and args.n_b is not None
            try:
                res, w = _quiet(
                    stats.two_proportion_z_test(
                        args.successes_a, args.n_a, args.successes_b, args.n_b
                    )
                )
            except stats.StatsError as exc:
                raise _stats_error(exc) from exc
            return ProportionToolResult(result=res, interpretation_warnings=w)
        assert args.group_column is not None
        if args.outcome is None:
            return proportion_per_group(args, ctx)
        df, warns = load(args.artifact_id, ctx.run_id)
        outcome, label = binary_outcome(df, args.outcome)
        groups = column(df, args.group_column, numeric=False)
        labels = [_norm(g) for g in groups.to_list()]
        present = sorted({lab for lab, o in zip(labels, outcome, strict=True) if o is not None})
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
        na = [o for lab, o in zip(labels, outcome, strict=True) if lab == a and o is not None]
        nb = [o for lab, o in zip(labels, outcome, strict=True) if lab == b and o is not None]
        missing = sum(1 for o in outcome if o is None)
        if missing:
            warns.append(f"{missing} row(s) with a missing outcome were excluded")
        if len(present) > 2:
            warns.append(
                f"'{args.group_column}' has {len(present)} groups; only two were compared."
            )
            extra = multiple_comparison_warning(len(present) * (len(present) - 1) // 2)
            if extra:
                warns.append(extra)
        try:
            res, w = _quiet(stats.two_proportion_z_test(sum(na), len(na), sum(nb), len(nb)))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        return ProportionToolResult(
            artifact_id=args.artifact_id,
            outcome=label,
            group_column=args.group_column,
            group_a=a,
            group_b=b,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def mann_whitney(args: MannWhitneyArgs, ctx: ToolCallContext) -> MannWhitneyToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        values = column(df, args.value_column, numeric=True)
        groups = column(df, args.group_column, numeric=False)
        a, b, present, xa, xb = two_groups(values, groups, args)
        try:
            res, w = _quiet(stats.mann_whitney_u(xa, xb))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        ca, _ = stats.descriptive.clean_values(xa)
        cb, _ = stats.descriptive.clean_values(xb)
        if len(present) > 2:
            w.append(f"'{args.group_column}' has {len(present)} groups; only two were compared.")
            extra = multiple_comparison_warning(len(present) * (len(present) - 1) // 2)
            if extra:
                w.append(extra)
        return MannWhitneyToolResult(
            artifact_id=args.artifact_id,
            value_column=args.value_column,
            group_a=a,
            group_b=b,
            median_a=statistics.median(ca),
            median_b=statistics.median(cb),
            common_language_effect=(res.rank_biserial + 1.0) / 2.0,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def compare_means_summary(
        args: MeansSummaryArgs, ctx: ToolCallContext
    ) -> MeansSummaryToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        numeric = [c for c in df.columns if df[c].dtype.is_numeric() and df[c].dtype != pl.Boolean]
        n_col = args.n_column or _detect(numeric, "group size", _N_NAMES, df.columns)
        mean_col = args.mean_column or _detect(numeric, "group mean", _MEAN_NAMES, df.columns)
        if args.sd_column or args.variance_column:
            spread_col, is_variance = (
                args.sd_column or args.variance_column or "",
                bool(args.variance_column),
            )
        else:
            sd = _match(numeric, _SD_NAMES)
            spread_col = sd or _detect(numeric, "variance", _VAR_NAMES, df.columns)
            is_variance = not sd
        if args.group_column is not None:
            group_col = args.group_column
        else:
            rest = [c for c in df.columns if c not in {n_col, mean_col, spread_col}]
            text = [c for c in rest if c not in numeric]
            cands = text or rest
            if len(cands) != 1:
                raise ToolHandlerError(
                    "invalid_arguments",
                    "Cannot tell which column holds the group label.",
                    repairable=True,
                    hint=f"Name group_column. Columns: {', '.join(df.columns)}.",
                )
            group_col = cands[0]
        var_given = spread_col if is_variance else None
        labels = [_norm(g) for g in column(df, group_col, numeric=False).to_list()]
        ns = integer_column(df, n_col)
        means = column(df, mean_col, numeric=True).cast(pl.Float64).to_list()
        spread = column(df, spread_col, numeric=True).cast(pl.Float64).to_list()
        groups: list[stats.GroupSummary] = []
        skipped: list[str] = []
        for lab, n, m, sp in zip(labels, ns, means, spread, strict=True):
            if n is None or m is None or sp is None or n < 2:
                skipped.append(lab)
                continue
            if var_given is not None:
                if sp < 0:
                    raise ToolHandlerError(
                        "invalid_data", f"Group '{lab}' has a negative variance.", repairable=True
                    )
                sp = math.sqrt(sp)
            groups.append(stats.GroupSummary(lab, n, float(m), float(sp)))
        if skipped:
            shown = ", ".join(f"'{x}'" for x in skipped[:5])
            warns.append(
                f"{len(skipped)} group(s) were excluded for n < 2 or a missing mean/sd: {shown}"
            )
        try:
            res, w = _quiet(stats.compare_means_summary(groups))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        cap = clamp_max_groups(args.max_groups)
        n_groups, n_pairs = len(res.groups), len(res.pairwise)
        res = res.model_copy(
            update={
                "groups": sorted(res.groups, key=lambda g: -g.n)[:cap],
                "pairwise": sorted(
                    res.pairwise, key=lambda p: p.p_adjusted if p.p_adjusted is not None else 1.0
                )[:cap],
            }
        )
        return MeansSummaryToolResult(
            groups_total=n_groups,
            groups_shown=len(res.groups),
            pairwise_total=n_pairs,
            pairwise_shown=len(res.pairwise),
            artifact_id=args.artifact_id,
            group_column=group_col,
            n_column=n_col,
            mean_column=mean_col,
            spread_column=spread_col,
            result=res,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def heterogeneity_test(
        args: HeterogeneityArgs, ctx: ToolCallContext
    ) -> HeterogeneityToolResult:
        df, warns = load(args.artifact_id, ctx.run_id)
        labels = [_norm(g) for g in column(df, args.group_column, numeric=False).to_list()]
        ns_a = integer_column(df, args.n_a_column)
        ns_b = integer_column(df, args.n_b_column)
        floats: list[list[float | None]] = []
        counts: list[list[int | None]] = []
        if args.kind == "means":
            for c in (args.mean_a_column, args.sd_a_column, args.mean_b_column, args.sd_b_column):
                assert c is not None
                floats.append(column(df, c, numeric=True).cast(pl.Float64).to_list())
        else:
            for c in (args.successes_a_column, args.successes_b_column):
                assert c is not None
                counts.append(integer_column(df, c))
        rows: list[stats.MeanArms | stats.ProportionArms] = []
        missing: list[str] = []
        for i, lab in enumerate(labels):
            na, nb = ns_a[i], ns_b[i]
            if na is None or nb is None:
                missing.append(lab)
            elif args.kind == "means":
                ma, sa, mb, sb = (f[i] for f in floats)
                if ma is None or sa is None or mb is None or sb is None:
                    missing.append(lab)
                else:
                    rows.append(stats.MeanArms(lab, na, ma, sa, nb, mb, sb))
            else:
                xa, xb = (c[i] for c in counts)
                if xa is None or xb is None:
                    missing.append(lab)
                else:
                    rows.append(stats.ProportionArms(lab, na, xa, nb, xb))
        if missing:
            shown = ", ".join(f"'{x}'" for x in missing[:5])
            warns.append(f"{len(missing)} group(s) had a missing value and were skipped: {shown}")
        try:
            res, w = _quiet(stats.heterogeneity_test(rows))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        view = heterogeneity_view(res, args.max_groups)
        return HeterogeneityToolResult(
            artifact_id=args.artifact_id,
            group_column=args.group_column,
            arm_a=args.arm_a,
            arm_b=args.arm_b,
            result=view,
            interpretation_warnings=list(dict.fromkeys(warns + w)),
        )

    def adjust_p_values(args: AdjustArgs, ctx: ToolCallContext) -> AdjustResult:
        try:
            res, w = _quiet(stats.adjust_p_values(args.p_values, args.method, args.alpha))
        except stats.StatsError as exc:
            raise _stats_error(exc) from exc
        n_rejected = sum(res.rejected)
        if res.m > MAX_ADJUST_SHOWN:
            w = [
                *w,
                f"only the first {MAX_ADJUST_SHOWN} of {res.m} adjusted p-values are listed; "
                "rejected_indices lists every rejected position (0-based)",
            ]
        rejected_idx = [i for i, r in enumerate(res.rejected) if r][:MAX_ADJUST_SHOWN]
        res = res.model_copy(
            update={
                "adjusted": res.adjusted[:MAX_ADJUST_SHOWN],
                "rejected": res.rejected[:MAX_ADJUST_SHOWN],
            }
        )
        return AdjustResult(
            n_rejected=n_rejected,
            rejected_indices=rejected_idx,
            result=res,
            interpretation_warnings=w,
        )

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
        "Simple linear regression y ~ x (one predictor, no controls): slope, intercept, R^2, "
        "slope CI and p-value. Reads the rows of an artifact, which is capped, so it describes "
        "a sample for a large table: to test a difference over many rows aggregate in SQL and "
        "use compare_means_summary or proportion_test.",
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
        "Bonferroni, Holm or Benjamini-Hochberg adjustment of a family of p-values when you "
        "ran several tests.",
        AdjustArgs,
        AdjustResult,
        adjust_p_values,
    )
    spec(
        "logistic_regression",
        "Logistic regression: fit a model predicting whether a yes/no outcome happens from "
        "numeric predictors; odds ratios, p-values, AUC, which factors matter most or drive it. "
        "Use when: predict whether, classification, odds ratio. Not for: a numeric response or "
        "one predictor. Reads the rows of an artifact, which is capped (a sample for a large "
        "table); to compare rates over many rows aggregate in SQL and use proportion_test. "
        "Example: outcome 'churned', predictors tenure, spend.",
        LogisticArgs,
        LogisticToolResult,
        logistic_regression,
    )
    spec(
        "proportion_test",
        "Test for a difference in proportions between groups: with two, the difference with 95% "
        "CI and p-value; with 3+, a chi-square test plus Holm-adjusted pairwise tests. Takes "
        "counts, a 0/1 outcome, or one successes and n row per group. Use when: comparing a "
        "rate or share. Not for: numeric values. Example: conversion, group A vs B.",
        ProportionArgs,
        ProportionToolResult,
        proportion_test,
    )
    spec(
        "compare_means_summary",
        "Exact test of averages from one summary row per group (count, avg, stddev) computed in "
        "SQL, so no sampling: Welch t-test, or Welch ANOVA with Holm-adjusted pairwise tests. "
        "Use when: is the average value really different across many rows; aggregate first. "
        "Not for: raw rows. Example: average order value by payment method.",
        MeansSummaryArgs,
        MeansSummaryToolResult,
        compare_means_summary,
    )
    spec(
        "heterogeneity_test",
        "Test whether an A-vs-B effect differs across groups: per-group effect with CI, "
        "Cochran's Q, I^2, tau^2, pooled fixed and random effect, Holm-adjusted flags. "
        "Aggregate per group x arm in SQL first, one row per group; never pass raw rows. "
        "Use when: does the effect differ by category or subgroup. Not for: one comparison "
        "(compare_means_summary, proportion_test). Example: late-delivery effect on review "
        "score by category.",
        HeterogeneityArgs,
        HeterogeneityToolResult,
        heterogeneity_test,
    )
    spec(
        "mann_whitney",
        "Mann-Whitney rank-sum test, non-parametric: p-value, rank-biserial and common-language "
        "effect, medians. Use when: skewed or ordinal values, two groups. Not for: comparing "
        "means. Example: rating by plan.",
        MannWhitneyArgs,
        MannWhitneyToolResult,
        mann_whitney,
    )


__all__ = ["TOOLBOX", "TOOL_NAMES", "register_stats_tools", "stats_call_limits"]
