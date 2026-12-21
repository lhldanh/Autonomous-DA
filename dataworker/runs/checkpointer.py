"""LangGraph checkpointers, used ONLY for resume (our own event tables are the trace).

Postgres tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`)
are created by `PostgresSaver.setup()` in schema `app` by default: the connection pins
`search_path` to that schema, so they sit beside `analysis_run` and stay private to `app_rw`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

import psycopg
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql
from psycopg.rows import dict_row

from dataworker.config import get_settings
from dataworker.orchestrator.serde import checkpoint_serde

DEFAULT_CHECKPOINT_SCHEMA = "app"


def libpq_url(url: str | None = None) -> str:
    """SQLAlchemy URL (`postgresql+psycopg://`) to a plain libpq conninfo URL."""
    return (url or get_settings().database_url).replace("postgresql+psycopg://", "postgresql://", 1)


def _create_schema_sql(schema: str) -> sql.Composed:
    return sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))


def _kwargs(schema: str) -> dict[str, object]:
    # autocommit + prepare_threshold=0 + dict_row are required by the saver.
    return {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "options": f"-c search_path={schema}",
    }


@contextmanager
def postgres_checkpointer(
    url: str | None = None, schema: str = DEFAULT_CHECKPOINT_SCHEMA
) -> Iterator[PostgresSaver]:
    """Sync saver on its own connection; runs `.setup()` (idempotent) before yielding."""
    conninfo = libpq_url(url)
    with psycopg.connect(conninfo, autocommit=True) as admin:
        admin.execute(_create_schema_sql(schema))
    with psycopg.connect(conninfo, **_kwargs(schema)) as conn:  # type: ignore[arg-type]
        saver = PostgresSaver(conn, serde=checkpoint_serde())  # type: ignore[arg-type]
        saver.setup()
        yield saver


@asynccontextmanager
async def async_postgres_checkpointer(
    url: str | None = None, schema: str = DEFAULT_CHECKPOINT_SCHEMA
) -> AsyncIterator[AsyncPostgresSaver]:
    conninfo = libpq_url(url)
    async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as admin:
        await admin.execute(_create_schema_sql(schema))
    async with await psycopg.AsyncConnection.connect(
        conninfo,
        **_kwargs(schema),  # type: ignore[arg-type]
    ) as conn:
        saver = AsyncPostgresSaver(conn, serde=checkpoint_serde())  # type: ignore[arg-type]
        await saver.setup()
        yield saver


def memory_checkpointer() -> InMemorySaver:
    """In-process fallback for unit tests (lost on exit, so no cross-process resume)."""
    return InMemorySaver(serde=checkpoint_serde())
