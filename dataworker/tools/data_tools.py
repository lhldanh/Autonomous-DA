"""Data toolbox: cheap, structured questions over tables that do not need hand-written SQL.

* ``explain_query`` validates SQL and estimates its scan cost without running it.
* ``count_rows_where`` and ``distinct_values`` take STRUCTURED arguments (table, column,
  conditions). Trusted code renders the SQL with sqlglot and runs it through ``SafeExecutor``, so
  validation, the cost gate, row caps and run-scoped artifacts apply exactly as for ``execute_sql``.
  Values shown to the model go through the masking hook.
"""

from __future__ import annotations

import difflib
from typing import Any

from pydantic import BaseModel, Field
from sqlglot import exp

from dataworker.connectors.base import ConnectorError
from dataworker.execution import ExecutionError, SafeExecutor
from dataworker.orchestrator.phases import Phase
from dataworker.sql import validate_sql
from dataworker.tools.common import (
    ColumnName,
    Condition,
    StrictArgs,
    TableName,
    clip,
    column_exp,
    free_text,
    redact_values_event,
    sql_where,
)
from dataworker.tools.cost import CostEstimate, estimate_query_cost
from dataworker.tools.masking import DEFAULT_MASKER, Masker
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec
from dataworker.tools.sql_tools import MAX_SQL_CHARS, _to_handler_error

TOOLBOX = "data"
MAX_DISTINCT = 50
PLAN_CHARS = 1_200


class ExplainQueryArgs(StrictArgs):
    sql: str = Field(
        min_length=1,
        max_length=MAX_SQL_CHARS,
        description="One read-only SELECT (or WITH ... SELECT) to check; it is not executed.",
    )
    purpose: str | None = free_text(
        300, "Optional: why you check this query (not needed; ignored)", default=None
    )


class ExplainQueryResult(BaseModel):
    normalized_sql: str
    tables: list[str]
    estimate: CostEstimate
    plan_excerpt: str | None = None
    advice: list[str] = Field(default_factory=list)


class CountRowsArgs(StrictArgs):
    table: TableName = Field(description="Table name as returned by list_tables.")
    where: list[Condition] = Field(
        default_factory=list, max_length=8, description="Conditions, all must hold (AND)."
    )


class CountRowsResult(BaseModel):
    table: str
    count: int
    where_sql: str | None = None
    artifact_id: str


class DistinctValuesArgs(StrictArgs):
    table: TableName = Field(description="Table name as returned by list_tables.")
    column: ColumnName = Field(description="Column whose values to list.")
    limit: int = Field(
        default=20, ge=1, le=MAX_DISTINCT, description="Most values to return (1-50)."
    )
    where: list[Condition] = Field(
        default_factory=list, max_length=8, description="Optional conditions (AND)."
    )


class ValueCount(BaseModel):
    value: Any
    count: int


class DistinctValuesResult(BaseModel):
    table: str
    column: str
    values: list[ValueCount]
    may_have_more: bool
    masked: bool = False
    artifact_id: str


def register_data_tools(
    registry: ToolRegistry, executor: SafeExecutor, *, masker: Masker = DEFAULT_MASKER
) -> None:
    catalog = executor.catalog
    connector = executor.connector

    def table_columns(table: str) -> tuple[str, list[str]]:
        if not catalog.has_table(table):
            close = difflib.get_close_matches(
                table.lower(), [t.lower() for t in catalog.table_names]
            )
            names = [catalog.canonical_name(c) for c in close]
            raise ToolHandlerError(
                "not_found",
                f"Unknown table '{table}'.",
                repairable=True,
                hint=(f"Did you mean: {', '.join(names)}? " if names else "")
                + f"Available tables: {', '.join(catalog.table_names) or 'none'}.",
            )
        return catalog.canonical_name(table), catalog.columns(table) or []

    def run(sql: str, *, rows: int, ctx: ToolCallContext):
        limits = executor.limits.model_copy(update={"row_cap": rows, "head_rows": rows})
        scoped = SafeExecutor(
            connector,
            catalog,
            executor.store,
            limits,
            cost_gate=executor.cost_gate,
            result_cache=executor.result_cache,
        )
        try:
            return scoped.execute(
                sql, timeout_s=ctx.timeout_s, query_id=f"{ctx.run_id}-{ctx.call_id}"
            )
        except ExecutionError as exc:
            raise _to_handler_error(exc) from exc

    def explain_query(args: ExplainQueryArgs, ctx: ToolCallContext) -> ExplainQueryResult:
        validation = validate_sql(args.sql, catalog)
        if not validation.ok or validation.normalized_sql is None:
            hints = [i.hint for i in validation.errors if i.hint]
            raise ToolHandlerError(
                "validation_failed",
                "Query rejected before execution. Fix: " + validation.error_text()[:600],
                repairable=True,
                hint=" ".join(dict.fromkeys(hints)) or None,
            )
        est = estimate_query_cost(connector, validation.normalized_sql)
        plan = None
        if connector.capabilities.supports_dry_run:
            try:
                plan = connector.explain_query(validation.normalized_sql).plan[:PLAN_CHARS] or None
            except ConnectorError:
                plan = None
        advice: list[str] = []
        if est.scan_bytes is None:
            advice.append("scan size is unknown: start with preview=True or a tighter filter")
        for t in est.tables:
            if t.partition_columns and not t.pruned_by:
                advice.append(
                    f"{t.table} is partitioned by {', '.join(t.partition_columns)}: filter on "
                    "them to cut the scan"
                )
        return ExplainQueryResult(
            normalized_sql=validation.normalized_sql,
            tables=validation.tables,
            estimate=est,
            plan_excerpt=plan,
            advice=advice,
        )

    def count_rows_where(args: CountRowsArgs, ctx: ToolCallContext) -> CountRowsResult:
        name, cols = table_columns(args.table)
        cond = sql_where(args.where, cols)
        q = exp.select(exp.alias_(exp.Count(this=exp.Star()), "n")).from_(exp.to_table(name))
        if cond is not None:
            q = q.where(cond)
        res = run(q.sql(dialect="spark"), rows=1, ctx=ctx)
        if not res.head or not res.head[0]:
            raise ToolHandlerError("internal", "The count query returned no row.")
        return CountRowsResult(
            table=name,
            count=int(res.head[0][0]),
            where_sql=clip(cond.sql(dialect="spark"), 300) if cond is not None else None,
            artifact_id=res.artifact_id,
        )

    def distinct_values(args: DistinctValuesArgs, ctx: ToolCallContext) -> DistinctValuesResult:
        name, cols = table_columns(args.table)
        by_lower = {c.lower(): c for c in cols}
        real = by_lower.get(args.column.lower())
        if real is None:
            raise ToolHandlerError(
                "unknown_column",
                f"Unknown column '{args.column}' in {name}.",
                repairable=True,
                hint=f"Columns: {', '.join(cols[:40])}.",
            )
        cond = sql_where(args.where, cols)
        col = column_exp(real)
        q = exp.select(col, exp.alias_(exp.Count(this=exp.Star()), "n")).from_(exp.to_table(name))
        if cond is not None:
            q = q.where(cond)
        q = q.group_by(column_exp(real)).order_by(
            exp.Ordered(this=exp.column("n"), desc=True), column_exp(real)
        ).limit(args.limit)  # fmt: skip
        res = run(q.sql(dialect="spark"), rows=args.limit, ctx=ctx)
        sensitive = masker.column_is_sensitive(real)
        values = [
            ValueCount(value=masker.mask_value(real, clip(row[0], 80)), count=int(row[1]))
            for row in res.head
        ]
        return DistinctValuesResult(
            table=name,
            column=real,
            values=values,
            may_have_more=len(values) >= args.limit,
            masked=sensitive,
            artifact_id=res.artifact_id,
        )

    def reg(name, description, args_model, result_model, handler, agents, phases, cost, **kw):
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                args_model=args_model,
                result_model=result_model,
                handler=handler,
                side_effect=SideEffect.READ_ONLY,
                phases=frozenset(phases),
                agents=frozenset(agents),
                cost=cost,
                toolbox=TOOLBOX,
                **kw,
            )
        )

    reg(
        "explain_query",
        "Check a SQL query and estimate what it would scan (bytes, partitions, rows, "
        "confidence) without running it. Use when: before a query on a large or partitioned "
        "table. Not for: results (execute_sql). Example: "
        '{"sql": "SELECT COUNT(*) FROM trips WHERE pickup_date = \'2024-01-05\'"}.',
        ExplainQueryArgs,
        ExplainQueryResult,
        explain_query,
        {Agent.INVESTIGATOR, Agent.PLANNER},
        [Phase.EXPLORE, Phase.PLAN, Phase.EXECUTE],
        CostClass.CHEAP,
        timeout_s=30.0,
    )
    reg(
        "count_rows_where",
        "Exact row count of one table with optional equality, range, IN or null conditions. "
        "Use when: you only need a count or a quick check of a filter's size. Not for: counts "
        "over joins or groups (execute_sql). Example: "
        '{"table": "orders", "where": [{"column": "order_status", "op": "eq", "value": '
        '"canceled"}]}.',
        CountRowsArgs,
        CountRowsResult,
        count_rows_where,
        {Agent.INVESTIGATOR, Agent.VERIFIER},
        [Phase.EXPLORE, Phase.VERIFY],
        CostClass.MODERATE,
        timeout_s=executor.limits.timeout_s,
        rows_of=lambda r: 1,
        redact_event=redact_values_event,
    )
    reg(
        "distinct_values",
        "The most frequent values of one column with counts (at most 50), personal data masked. "
        "Use when: learning a column's categories or spelling before filtering on it. Not for: "
        "free-text exploration (sample_table) or numeric stats (profile_table). Example: "
        '{"table": "orders", "column": "order_status", "limit": 10}.',
        DistinctValuesArgs,
        DistinctValuesResult,
        distinct_values,
        {Agent.INVESTIGATOR, Agent.VERIFIER},
        [Phase.EXPLORE, Phase.VERIFY],
        CostClass.MODERATE,
        timeout_s=executor.limits.timeout_s,
        rows_of=lambda r: len(r.values),
        redact_event=redact_values_event,
    )
