"""Rollup toolbox (ADA-171/172): ``materialize_rollup`` stores a small aggregate of a big table.

A rollup is an aggregating SELECT (GROUP BY or aggregate functions, or DISTINCT) over the source
tables whose result is written, once, as a result artifact. The agent then works on that artifact
(filter, join, chart, stats) instead of re-scanning the big table for every follow-up question.

Safety is the executor's, unchanged: the SQL is validated SELECT-only, runs through the cost gate
and row cap, and the only thing written is a polars-written file in the artifact store; the
connector has no write path, so the source data is never touched.

Cache (ADA-172): the executor's run-scoped result cache is keyed by scope, normalized query text
and the connector's fingerprint, which includes a fingerprint of the source data. Re-materializing
the same rollup returns the same artifact (``cached=True``); a changed source file changes the key,
so the rollup is computed again instead of serving stale rows.
"""

from __future__ import annotations

import contextlib

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dataworker.connectors.base import ConnectorError
from dataworker.execution import ExecutionError, SafeExecutor
from dataworker.execution.cache import connector_fingerprint
from dataworker.orchestrator.phases import Phase
from dataworker.tools.common import StrictArgs
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import Agent, CostClass, SideEffect, ToolCallContext, ToolSpec
from dataworker.tools.sql_tools import MAX_SQL_CHARS, _to_handler_error

TOOLBOX = "rollup"
ROLLUP_HEAD_ROWS = 10
NAME_MAX = 80  # what the model is told; a longer name is shortened, not refused
NAME_ACCEPT_MAX = 400  # beyond this the call is still a schema error


def shorten_name(name: str) -> str:
    """Whitespace collapsed, cut to ``NAME_MAX`` characters (deterministic, no trailing junk)."""
    clean = " ".join(name.split())
    if len(clean) <= NAME_MAX:
        return clean
    return clean[:NAME_MAX].rstrip(" -_,;:.") or clean[:NAME_MAX]


class MaterializeRollupArgs(StrictArgs):
    sql: str = Field(
        min_length=1,
        max_length=MAX_SQL_CHARS,
        description="One read-only aggregating SELECT: GROUP BY and/or aggregate functions "
        "(or SELECT DISTINCT) over the listed tables.",
    )
    name: str = Field(
        min_length=3,
        max_length=NAME_ACCEPT_MAX,
        description=f"Short label of what the rollup holds (at most {NAME_MAX} characters), "
        "e.g. 'daily orders by status'.",
        json_schema_extra={"maxLength": NAME_MAX},  # the model sees 80; longer is shortened
    )


class MaterializeRollupResult(BaseModel):
    name: str
    artifact_id: str
    columns: list[str]
    row_count: int
    complete: bool  # False when the aggregate had more rows than the artifact keeps
    head: list[list[object]]
    source_tables: list[str]
    data_fingerprint: str
    cached: bool  # the same rollup over the same data was already materialized in this run
    normalized_sql: str
    advice: list[str] = Field(default_factory=list)


def is_aggregating(sql: str) -> bool:
    """True when the outermost SELECT groups, aggregates or de-duplicates its rows."""
    try:
        tree = sqlglot.parse_one(sql, read="spark")
    except SqlglotError:
        return False
    # A set operation or CTE wrapper: judge the final SELECT that produces the rows.
    select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if select is None:
        return False
    if select.args.get("group") is not None or select.args.get("distinct") is not None:
        return True
    return any(
        isinstance(node, exp.AggFunc) and node.find_ancestor(exp.Subquery, exp.Window) is None
        for item in select.expressions
        for node in item.walk()
    )


def _no_aggregate_advice(sql: str) -> str:
    """Which of GROUP BY / an aggregate the query lacks (it has neither)."""
    cols: list[str] = []
    with contextlib.suppress(SqlglotError):
        tree = sqlglot.parse_one(sql, read="spark")
        sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
        if sel is not None:
            cols = [e.alias_or_name for e in sel.expressions if e.alias_or_name][:4]
    keys = ", ".join(cols) if cols else "the columns you select"
    return (
        "A rollup must aggregate, and this query has no GROUP BY and no aggregate function: "
        f"add an aggregate (COUNT(*), SUM(x), AVG(x)) and GROUP BY {keys}, or SELECT DISTINCT. "
        "To read raw rows use execute_sql instead."
    )


def register_rollup_tools(registry: ToolRegistry, executor: SafeExecutor) -> None:
    connector = executor.connector
    catalog = executor.catalog

    def materialize_rollup(
        args: MaterializeRollupArgs, ctx: ToolCallContext
    ) -> MaterializeRollupResult:
        if not is_aggregating(args.sql):
            raise ToolHandlerError(
                "not_a_rollup",
                _no_aggregate_advice(args.sql),
                repairable=True,
                hint="For raw rows use execute_sql; for one table's size use count_rows_where.",
            )
        limits = executor.limits.model_copy(update={"head_rows": ROLLUP_HEAD_ROWS})
        scoped = SafeExecutor(
            connector,
            catalog,
            executor.store,
            limits,
            cost_gate=executor.cost_gate,
            result_cache=executor.result_cache,
            event_sink=executor.event_sink,
        )
        was_cached = scoped.is_cached(args.sql)
        try:
            res = scoped.execute(
                args.sql, timeout_s=ctx.timeout_s, query_id=f"{ctx.run_id}-{ctx.call_id}"
            )
        except ExecutionError as exc:
            raise _to_handler_error(exc) from exc
        except ConnectorError as exc:  # fingerprinting touches the files
            raise ToolHandlerError("source_unavailable", exc.info.message) from exc
        prov = res.provenance
        advice = []
        name = shorten_name(args.name)
        if name != " ".join(args.name.split()):
            advice.append(
                f"name was {len(args.name)} characters; shortened to {len(name)} "
                f"(the limit is {NAME_MAX}), keep it short next time"
            )
        if prov.truncated:
            advice.append(
                f"the rollup has more than {prov.row_cap} rows and was cut: group by a coarser "
                "key or add a filter, then materialize again"
            )
        return MaterializeRollupResult(
            name=name,
            artifact_id=res.artifact_id,
            columns=res.columns,
            row_count=prov.row_count,
            complete=not prov.truncated,
            head=res.head,
            source_tables=prov.tables,
            data_fingerprint=connector_fingerprint(connector),
            cached=was_cached,
            normalized_sql=prov.normalized_sql,
            advice=advice,
        )

    registry.register(
        ToolSpec(
            name="materialize_rollup",
            description="Aggregate a large table once and store the result as an artifact. "
            "Use when: several follow-up questions need the same GROUP BY over a big table; the "
            "artifact is then filtered or joined without re-scanning. Not for: raw rows "
            "(execute_sql) or a single number (count_rows_where). Example: "
            '{"sql": "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status", '
            '"name": "orders by status"}.',
            args_model=MaterializeRollupArgs,
            result_model=MaterializeRollupResult,
            handler=materialize_rollup,
            side_effect=SideEffect.STATE_WRITE,  # writes one result artifact, never the source
            phases=frozenset({Phase.EXPLORE, Phase.EXECUTE}),
            agents=frozenset({Agent.INVESTIGATOR}),
            cost=CostClass.EXPENSIVE,
            timeout_s=executor.limits.timeout_s,
            toolbox=TOOLBOX,
            rows_of=lambda r: r.row_count,
        )
    )
