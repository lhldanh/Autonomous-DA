"""SQL tools: thin, read-only wrappers over ``SafeExecutor``, ``SchemaCatalog`` and the connector.

The wrappers add no capability: validation, limits and artifact writing stay in the executor
(see ``docs/sql-safety.md``). They only adapt arguments and map errors so the agent gets the
validator's repair hint intact.
"""

from __future__ import annotations

import difflib
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from dataworker.connectors.base import ColumnInfo, ConnectorError
from dataworker.execution import (
    ExecutionError,
    ExecutionLimits,
    ExecutionResult,
    SafeExecutor,
)
from dataworker.execution.errors import from_connector_error
from dataworker.tools.common import free_text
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

TOOLBOX = "sql"
_DATA_PHASES = frozenset({Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY})
_SCHEMA_PHASES = _DATA_PHASES | {Phase.PLAN}
# The verifier re-derives a finding with its own read-only queries (verification/agent.py).
_INVESTIGATORS = frozenset({Agent.INVESTIGATOR, Agent.VERIFIER})
_SCHEMA_AGENTS = frozenset({Agent.INVESTIGATOR, Agent.PLANNER, Agent.VERIFIER})

TableName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")]
MAX_SQL_CHARS = 8_000


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListTablesArgs(_Args):
    pass


class ListTablesResult(BaseModel):
    tables: list[str]


class DescribeSchemaArgs(_Args):
    table: TableName = Field(description="Table name exactly as returned by list_tables.")


class DescribeSchemaResult(BaseModel):
    table: str
    columns: list[ColumnInfo]
    partition_columns: list[str]
    file_count: int | None = None
    size_bytes: int | None = None


class SampleTableArgs(_Args):
    table: TableName = Field(description="Table name exactly as returned by list_tables.")
    limit: int = Field(default=5, ge=1, le=20, description="Number of rows to sample (1-20).")


class ExecuteSqlArgs(_Args):
    sql: str = Field(
        min_length=1,
        max_length=MAX_SQL_CHARS,
        description="One read-only Spark SQL SELECT (or WITH ... SELECT) over the listed tables.",
    )
    purpose: str = free_text(
        300, "One sentence: what question this query answers (kept in the audit log)", min_length=5
    )
    preview: bool = Field(
        default=False,
        description="If true, a LIMIT 100 is enforced; use it for cheap exploration.",
    )
    max_rows: int = Field(
        default=1_000,
        ge=1,
        le=10_000,
        description="Most rows kept in the result artifact; the artifact is flagged truncated "
        "if the query had more.",
    )


def _to_handler_error(exc: ExecutionError) -> ToolHandlerError:
    info = exc.info
    hints = [i.hint for i in info.issues if i.hint]
    return ToolHandlerError(
        info.code.value,
        info.message,
        retryable=info.retryable,
        repairable=info.repairable,
        hint=" ".join(dict.fromkeys(hints)) or None,
    )


def _rows(result: ExecutionResult) -> int:
    return result.summary.row_count


def register_sql_tools(registry: ToolRegistry, executor: SafeExecutor) -> None:
    catalog = executor.catalog
    connector = executor.connector

    def unknown_table(table: str) -> ToolHandlerError:
        close = difflib.get_close_matches(table.lower(), [t.lower() for t in catalog.table_names])
        names = [catalog.canonical_name(c) for c in close]
        return ToolHandlerError(
            "not_found",
            f"Unknown table '{table}'.",
            repairable=True,
            hint=(f"Did you mean: {', '.join(names)}? " if names else "")
            + f"Available tables: {', '.join(catalog.table_names) or 'none'}.",
        )

    def run(sql: str, *, preview: bool, limits: ExecutionLimits, ctx: ToolCallContext):
        scoped = SafeExecutor(
            connector,
            catalog,
            executor.store,
            limits,
            cost_gate=executor.cost_gate,
            result_cache=executor.result_cache,
            event_sink=executor.event_sink,
        )
        try:
            return scoped.execute(
                sql,
                preview=preview,
                timeout_s=ctx.timeout_s,
                query_id=f"{ctx.run_id}-{ctx.call_id}",
            )
        except ExecutionError as exc:
            raise _to_handler_error(exc) from exc

    def list_tables(args: ListTablesArgs, ctx: ToolCallContext) -> ListTablesResult:
        return ListTablesResult(tables=catalog.table_names)

    def describe_schema(args: DescribeSchemaArgs, ctx: ToolCallContext) -> DescribeSchemaResult:
        if not catalog.has_table(args.table):
            raise unknown_table(args.table)
        name = catalog.canonical_name(args.table)
        try:
            info = connector.describe_table(name)
        except ConnectorError as exc:
            raise _to_handler_error(from_connector_error(exc)) from exc
        return DescribeSchemaResult(
            table=info.name,
            columns=info.columns,
            partition_columns=info.partition_columns,
            file_count=info.file_count,
            size_bytes=info.size_bytes,
        )

    def sample_table(args: SampleTableArgs, ctx: ToolCallContext) -> ExecutionResult:
        if not catalog.has_table(args.table):
            raise unknown_table(args.table)
        name = catalog.canonical_name(args.table)
        limits = executor.limits.model_copy(update={"row_cap": args.limit})
        return run(f"SELECT * FROM {name} LIMIT {args.limit}", preview=True, limits=limits, ctx=ctx)

    def execute_sql(args: ExecuteSqlArgs, ctx: ToolCallContext) -> ExecutionResult:
        base = executor.limits
        cap = min(args.max_rows, base.row_cap)
        limits = base.model_copy(update={"row_cap": cap, "head_rows": min(base.head_rows, cap)})
        return run(args.sql, preview=args.preview, limits=limits, ctx=ctx)

    registry.register(
        ToolSpec(
            name="list_tables",
            description="List the tables you can query. Start here; names are case-insensitive.",
            args_model=ListTablesArgs,
            result_model=ListTablesResult,
            handler=list_tables,
            side_effect=SideEffect.READ_ONLY,
            phases=_SCHEMA_PHASES,
            agents=_SCHEMA_AGENTS,
            cost=CostClass.FREE,
            toolbox=TOOLBOX,
        )
    )
    registry.register(
        ToolSpec(
            name="describe_schema",
            description="Columns and types of one table (plus partitioning and size if known). "
            "No data is read.",
            args_model=DescribeSchemaArgs,
            result_model=DescribeSchemaResult,
            handler=describe_schema,
            side_effect=SideEffect.READ_ONLY,
            phases=_SCHEMA_PHASES,
            agents=_SCHEMA_AGENTS,
            cost=CostClass.FREE,
            toolbox=TOOLBOX,
        )
    )
    registry.register(
        ToolSpec(
            name="sample_table",
            description="A few example rows from one table, saved as an artifact. Use it to see "
            "what values look like before writing a query.",
            args_model=SampleTableArgs,
            result_model=ExecutionResult,
            handler=sample_table,
            side_effect=SideEffect.READ_ONLY,
            phases=_DATA_PHASES,
            agents=_INVESTIGATORS,
            cost=CostClass.CHEAP,
            toolbox=TOOLBOX,
            rows_of=_rows,
        )
    )
    registry.register(
        ToolSpec(
            name="execute_sql",
            description="Run one read-only SQL query. You get a summary, the first rows and an "
            "artifact id (the full capped result is stored, not returned). Rejections explain how "
            "to fix the SQL.",
            args_model=ExecuteSqlArgs,
            result_model=ExecutionResult,
            handler=execute_sql,
            side_effect=SideEffect.READ_ONLY,
            phases=_DATA_PHASES,
            agents=_INVESTIGATORS,
            cost=CostClass.MODERATE,
            timeout_s=executor.limits.timeout_s,
            toolbox=TOOLBOX,
            rows_of=_rows,
        )
    )
