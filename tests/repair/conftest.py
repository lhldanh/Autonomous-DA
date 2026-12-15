from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from dataworker.connectors import (
    ColumnInfo,
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
)
from dataworker.execution import (
    ExecutionError,
    ExecutionResult,
    LocalArtifactStore,
    SafeExecutor,
)
from dataworker.sql import SchemaCatalog
from tests.llm.conftest import ScriptedChatModel

CATALOG = SchemaCatalog(
    {
        "orders": ["order_id", "customer_id", "status", "amount", "created_at"],
        "customers": ["customer_id", "city"],
    }
)

Handler = Callable[[str], QueryResult | Exception]


def rows_result(
    rows: list[list[Any]], columns: list[tuple[str, str]] | None = None, truncated: bool = False
) -> QueryResult:
    cols = columns or [("order_id", "int"), ("status", "string")]
    return QueryResult(
        columns=[ColumnInfo(name=n, data_type=t) for n, t in cols],
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        elapsed_ms=1,
        query_id="q",
    )


class HandlerConnector:
    capabilities = ConnectorCapabilities(kind="other", supports_dry_run=False, max_rows=1000)

    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.sqls: list[str] = []

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        self.sqls.append(sql)
        out = self.handler(sql)
        if isinstance(out, Exception):
            raise out
        return out

    def explain_query(self, sql: str) -> ExplainResult:
        return ExplainResult(plan="")

    def cancel_query(self, query_id: str) -> bool:
        return True


class RecordingModel(ScriptedChatModel):
    """ScriptedChatModel that also keeps the prompts it was given."""

    prompts: list[list[BaseMessage]] = []  # noqa: RUF012

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


class NoUsageModel(RecordingModel):
    """Replies without usage metadata (exercises the token estimate)."""

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.prompts.append(list(messages))
        item = self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=item))])


def sql_reply(sql: str) -> str:
    return f"Here you go:\n```sql\n{sql}\n```"


@pytest.fixture
def make_model():
    def _make(script: list[Any], cls: type[RecordingModel] = RecordingModel) -> RecordingModel:
        def wrap(s: Any) -> Any:
            ok = isinstance(s, str) and s.lstrip().upper().startswith(("SELECT", "WITH"))
            return sql_reply(s) if ok else s

        return cls(script=[wrap(s) for s in script], calls=[], prompts=[])

    return _make


@pytest.fixture
def make_executor(tmp_path: Path):
    def _make(handler: Handler) -> tuple[SafeExecutor, HandlerConnector]:
        conn = HandlerConnector(handler)
        return SafeExecutor(cast(Any, conn), CATALOG, LocalArtifactStore(tmp_path / "art")), conn

    return _make


@pytest.fixture
def execute(make_executor):
    """Run SQL through a real executor against canned rows -> ExecutionResult."""

    def _run(
        sql: str,
        rows: list[list[Any]],
        columns: list[tuple[str, str]] | None = None,
        truncated: bool = False,
    ) -> ExecutionResult:
        ex, _ = make_executor(lambda _s: rows_result(rows, columns, truncated))
        return ex.execute(sql)

    return _run


@pytest.fixture
def error_for(make_executor):
    """The real ExecutionError the executor raises for ``sql`` (validator-produced)."""

    def _err(sql: str) -> ExecutionError:
        ex, _ = make_executor(lambda _s: rows_result([]))
        try:
            ex.execute(sql)
        except ExecutionError as exc:
            return exc
        raise AssertionError(f"expected {sql!r} to be rejected")

    return _err


def connector_error(kind: ErrorKind, message: str) -> ConnectorError:
    return ConnectorError(kind, message)
