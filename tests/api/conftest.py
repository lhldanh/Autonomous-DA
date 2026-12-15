from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dataworker.api import ApiDeps, ApiSettings, InMemoryRunManager, RunOptions, create_app
from dataworker.clarify import AmbiguityDetector, ClarificationFlow
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, build_pipeline
from dataworker.runs import memory_checkpointer
from tests.pipeline.fakes import RoutedChatModel, SqliteConnector, new_model, plan_reply, sql_reply

OBJECTIVE = "Which order statuses are most common and what do they bring in?"
AMBIGUOUS = "What was the total revenue in 2017?"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
TWO_STEPS = plan_reply(
    ("s1", "Count orders per status", []),
    ("s2", "Total order amount per status", ["s1"]),
)
ONE_STEP = plan_reply(("s1", "Count orders per status", []))


def happy_model() -> RoutedChatModel:
    return new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])


def make_settings(**kw: object) -> ApiSettings:
    return ApiSettings(_env_file=None, **kw)  # pyright: ignore[reportCallIssue]


@dataclass
class Env:
    """Offline API stack: sqlite connector, scripted model, in-memory events and run rows."""

    tmp: Path
    model: RoutedChatModel = field(default_factory=happy_model)
    clarify: bool = False
    deferred: bool = False  # collect background jobs instead of running them inline
    jobs: list[Callable[[], None]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sink = InMemoryEventSink()
        self.runs = InMemoryRunManager(self.sink)
        self.artifacts = LocalArtifactStore(self.tmp / "artifacts")
        self.connector = SqliteConnector()
        self.checkpointer = memory_checkpointer()
        self.options_seen: list[RunOptions] = []

    def factory(self, run_id: str, options: RunOptions) -> Pipeline:
        self.options_seen.append(options)
        extra = {}
        if self.clarify:
            flow = ClarificationFlow(self.sink, AmbiguityDetector(), interactive=True)
            extra = {"understand": flow.understand(), "clarify": flow.clarify}
        return build_pipeline(
            run_id=run_id,
            connector=self.connector,
            chat_model_factory=lambda _caller: self.model,
            artifact_store=self.artifacts,
            sink=self.sink,
            checkpointer=self.checkpointer,
            budgets=BudgetConfig(**options.model_dump(exclude_none=True)),
            cancel_check=self.runs.is_cancel_requested,
            **extra,
        )

    def runner(self, job: Callable[[], None]) -> None:
        if self.deferred:
            self.jobs.append(job)
        else:
            job()

    def client(self, **settings: object) -> TestClient:
        cfg = make_settings(sse_poll_s=0.01, sse_heartbeat_s=0.05, **settings)
        deps = ApiDeps(
            pipeline_factory=self.factory,
            runs=self.runs,
            sink=self.sink,
            artifacts=self.artifacts,
            runner=self.runner,
        )
        return TestClient(create_app(deps, cfg))


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)
