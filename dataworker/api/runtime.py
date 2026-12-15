"""The production wiring: Postgres run store and events, Spark JDBC over Olist, an OpenAI-
compatible model. Everything heavy is created on the first run, never at import time, so the
server starts (and answers /healthz and read-only requests) without Spark or a model key.
Not exercised by the offline test suite.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack
from typing import Any

from fastapi import FastAPI

from dataworker.agents import PostgresAgentRunRepository
from dataworker.api.models import RunOptions
from dataworker.api.server import create_app
from dataworker.api.service import ApiDeps
from dataworker.api.settings import ApiSettings
from dataworker.config import Settings, get_settings
from dataworker.connectors import Connector
from dataworker.db.engine import make_engine, make_session_factory
from dataworker.events import PostgresEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.llm import InMemoryUsageRecorder, get_chat_model
from dataworker.memory import MemoryManager, PostgresMemoryStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, RunEvidenceChecker, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import PostgresPlanRepository
from dataworker.runs import RunManager, postgres_checkpointer
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import CatalogDescriptions, FewShotStore, SchemaIndex, SchemaLinker
from dataworker.text2sql.semantic import default_layer


class _Shared:
    """One Spark connector and one checkpointer connection for the life of the process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stack = ExitStack()
        self.connector: Connector | None = None
        self.saver: Any = None
        self.linker: SchemaLinker | None = None

    def ensure(self) -> None:
        with self._lock:
            if self.connector is not None:
                return
            from dataworker.eval.cli import build_olist_connector  # needs the `spark` extra

            connector, _desc = build_olist_connector()
            self._stack.callback(connector.close)
            self.saver = self._stack.enter_context(postgres_checkpointer())
            self.linker = SchemaLinker(
                SchemaIndex(CatalogDescriptions.olist(), SchemaCatalog.from_connector(connector))
            )
            self.connector = connector

    def close(self) -> None:
        self._stack.close()


def build_default_deps(api: ApiSettings, core: Settings | None = None) -> ApiDeps:
    core = core or get_settings()
    sf = make_session_factory(make_engine(core.database_url))  # lazy: no connection yet
    sink = PostgresEventSink(sf)
    runs = RunManager(sf, sink)
    artifacts = LocalArtifactStore(api.artifacts_dir)
    shared = _Shared()
    recorder = InMemoryUsageRecorder()
    agents = PostgresAgentRunRepository(sf)
    pipeline_config = PipelineConfig.from_settings(core)  # PIPELINE_* env, LLM_* queue limits

    def factory(run_id: str, options: RunOptions) -> Pipeline:
        shared.ensure()
        assert shared.connector is not None
        ledger = InMemoryFindingsLedger()
        memory = (  # workspace memory in Postgres; evidence is checked against this run's ledger
            MemoryManager(
                PostgresMemoryStore(sf), evidence=RunEvidenceChecker(ledger, sink), sink=sink
            )
            if pipeline_config.memory or pipeline_config.reflect
            else None
        )

        def model_factory(caller: str):
            return get_chat_model(core, recorder=recorder, run_id=run_id, caller=caller)

        model_factory("probe")  # fail early on missing LLM settings
        return build_pipeline(
            run_id=run_id,
            connector=shared.connector,
            chat_model_factory=model_factory,
            artifact_store=artifacts,
            plan_repo=PostgresPlanRepository(sf),
            sink=sink,
            checkpointer=shared.saver,
            budgets=BudgetConfig(**options.model_dump(exclude_none=True)),
            linker=shared.linker,
            semantic=default_layer(),
            fewshot=FewShotStore.load(),
            clarification=True,
            interactive=True,
            cancel_check=runs.is_cancel_requested,
            config=pipeline_config,
            ledger=ledger,
            memory=memory,
            memory_workspace_id="olist",
            agent_repo=agents,
        )

    return ApiDeps(
        pipeline_factory=factory,
        runs=runs,
        sink=sink,
        artifacts=artifacts,
        agents=agents,
        on_shutdown=shared.close,
    )


class ReplayOnlyError(RuntimeError):
    """Something tried to use a live dependency on a replay-only server."""


class _Inert:
    """Stands in for a live dependency. Every use fails loudly, except looking a run up, which
    finds nothing (so `GET /runs/<unknown id>` is a plain 404)."""

    def __init__(self, what: str) -> None:
        self._what = what

    def get_run(self, run_id: str) -> object:
        raise LookupError(run_id)

    def __getattr__(self, name: str) -> object:
        raise ReplayOnlyError(f"{self._what}.{name} is not available in replay-only mode")


def build_replay_only_deps() -> ApiDeps:
    """Dependencies for `DEMO_REPLAY_ONLY`: no Postgres, Spark, model or artifact files."""

    def no_pipeline(run_id: str, options: RunOptions) -> Pipeline:
        raise ReplayOnlyError("pipeline_factory is not available in replay-only mode")

    return ApiDeps(
        pipeline_factory=no_pipeline,
        runs=_Inert("runs"),  # type: ignore[arg-type]
        sink=_Inert("sink"),  # type: ignore[arg-type]
        artifacts=_Inert("artifacts"),  # type: ignore[arg-type]
    )


def build_memory_manager(core: Settings | None = None) -> MemoryManager:
    """The review API's manager over Postgres (lazy: no connection until the first request)."""
    core = core or get_settings()
    sf = make_session_factory(make_engine(core.database_url))
    return MemoryManager(PostgresMemoryStore(sf), sink=PostgresEventSink(sf))


def create_default_app() -> FastAPI:
    api = ApiSettings()
    if api.demo_replay_only:
        return create_app(build_replay_only_deps(), api)
    return create_app(build_default_deps(api), api, build_memory_manager())
