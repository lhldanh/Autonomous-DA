"""The production wiring: Postgres run store and events, Spark JDBC over Olist, an OpenAI-
compatible model. Everything heavy is created on the first run, never at import time, so the
server starts (and answers /healthz and read-only requests) without Spark or a model key.
Not exercised by the offline test suite.
"""

from __future__ import annotations

import logging
import threading
from contextlib import ExitStack
from typing import Any, NamedTuple

from fastapi import FastAPI

from dataworker.agents import PostgresAgentRunRepository
from dataworker.api.models import RunOptions
from dataworker.api.server import create_app
from dataworker.api.service import ApiDeps
from dataworker.api.settings import ApiSettings
from dataworker.config import Settings, get_settings
from dataworker.connectors import Connector
from dataworker.datasources import DataSourceRegistry
from dataworker.datasources.live import SecretBox
from dataworker.datasources.relations import infer
from dataworker.db.engine import make_engine, make_session_factory
from dataworker.events import PostgresEventSink
from dataworker.execution import ArtifactStore, LocalArtifactStore, S3ArtifactStore
from dataworker.investigator.pg_ledger import PostgresFindingsLedger
from dataworker.llm import InMemoryUsageRecorder, PriceTable, get_chat_model
from dataworker.memory import MemoryManager, PostgresMemoryStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, RunEvidenceChecker, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import PostgresPlanRepository
from dataworker.runs import RunManager, postgres_checkpointer
from dataworker.sandbox import DockerSandbox, Sandbox
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import CatalogDescriptions, FewShotStore, SchemaIndex, SchemaLinker
from dataworker.text2sql.semantic import SemanticLayer, default_layer

log = logging.getLogger(__name__)


class _SourceStack(NamedTuple):
    connector: Connector
    linker: SchemaLinker


class _Shared:
    """One Spark connector and one checkpointer connection for the life of the process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stack = ExitStack()
        self.connector: Connector | None = None
        self.saver: Any = None
        self.linker: SchemaLinker | None = None
        self._sources: dict[str, _SourceStack] = {}

    def ensure_saver(self) -> None:
        with self._lock:
            if self.saver is None:
                self.saver = self._stack.enter_context(postgres_checkpointer())

    def ensure(self) -> None:
        self.ensure_saver()
        with self._lock:
            if self.connector is not None:
                return
            from dataworker.eval.cli import build_olist_connector  # needs the `spark` extra

            connector, _desc = build_olist_connector()
            self._stack.callback(connector.close)
            self.linker = SchemaLinker(
                SchemaIndex(CatalogDescriptions.olist(), SchemaCatalog.from_connector(connector))
            )
            self.connector = connector

    def for_datasource(
        self, registry: DataSourceRegistry, source_id: str, secret_box: SecretBox | None = None
    ) -> _SourceStack:
        """A read-only Spark connector and schema linker over one uploaded data source."""
        with self._lock:
            if (stack := self._sources.get(source_id)) is None:
                live = registry.live_connection(source_id, secret_box)
                if live is not None:
                    from dataworker.connectors.jdbc import SparkJdbcConnector  # `spark` extra

                    connector = SparkJdbcConnector(live.jdbc_source())
                else:
                    from dataworker.connectors.files import SparkFilesConnector  # `spark` extra

                    connector = SparkFilesConnector(registry.file_sources(source_id))
                self._stack.callback(connector.close)
                if registry.relationships(source_id) is None:  # first use: propose the joins
                    try:
                        registry.save_relationships(
                            source_id, infer(connector, registry.base_descriptions(source_id))
                        )
                    except Exception:  # a failed inference must not block the run
                        log.warning(
                            "relationship inference failed for %s", source_id, exc_info=True
                        )
                linker = SchemaLinker(
                    SchemaIndex(
                        registry.descriptions(source_id), SchemaCatalog.from_connector(connector)
                    ),
                    synonyms={},  # the default synonyms are about the built-in dataset
                )
                stack = self._sources[source_id] = _SourceStack(connector, linker)
            return stack

    def close(self) -> None:
        self._stack.close()


def build_artifact_store(api: ApiSettings) -> ArtifactStore:
    """Local files by default; an S3-compatible bucket when ``ARTIFACT_BACKEND=s3``."""
    if api.artifact_backend == "local":
        return LocalArtifactStore(api.artifacts_dir)
    return S3ArtifactStore.from_settings(
        bucket=api.s3_bucket,
        endpoint_url=api.s3_endpoint_url,
        access_key=api.s3_access_key,
        secret_key=api.s3_secret_key.get_secret_value(),
        region=api.s3_region,
        prefix=api.s3_prefix,
        create_bucket=api.s3_create_bucket,
    )


def build_sandbox(api: ApiSettings, store: ArtifactStore) -> Sandbox | None:
    """No code execution by default; ``SANDBOX_BACKEND=docker`` runs each call in a container."""
    if api.sandbox_backend == "docker":
        return DockerSandbox(store, image=api.sandbox_image)
    return None


def build_default_deps(api: ApiSettings, core: Settings | None = None) -> ApiDeps:
    core = core or get_settings()
    sf = make_session_factory(make_engine(core.database_url))  # lazy: no connection yet
    sink = PostgresEventSink(sf)
    runs = RunManager(sf, sink)
    artifacts = build_artifact_store(api)
    sandbox = build_sandbox(api, artifacts)
    shared = _Shared()
    recorder = InMemoryUsageRecorder()
    agents = PostgresAgentRunRepository(sf)
    pipeline_config = PipelineConfig.from_settings(core)  # PIPELINE_* env, LLM_* queue limits
    prices = PriceTable.from_settings(core)

    registry = DataSourceRegistry(api.datasources_dir) if api.datasources_enabled else None
    secret_box = SecretBox(api.datasources_secret_key) if api.datasources_secret_key else None

    def factory(run_id: str, options: RunOptions) -> Pipeline:
        if options.datasource_id is not None:
            if registry is None:
                raise RuntimeError("data sources are not enabled on this server")
            shared.ensure_saver()
            source = shared.for_datasource(registry, options.datasource_id, secret_box)
            connector, linker, workspace = source.connector, source.linker, options.datasource_id
            # no governed metrics or curated examples exist for an uploaded dataset
            semantic, fewshot = SemanticLayer([]), FewShotStore([])
        else:
            shared.ensure()
            assert shared.connector is not None
            connector, linker, workspace = shared.connector, shared.linker, "olist"
            semantic, fewshot = default_layer(), FewShotStore.load()
        ledger = PostgresFindingsLedger(sf)  # durable: a resumed run keeps its findings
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
            connector=connector,
            chat_model_factory=model_factory,
            artifact_store=artifacts,
            plan_repo=PostgresPlanRepository(sf),
            sink=sink,
            checkpointer=shared.saver,
            budgets=BudgetConfig(
                **options.model_dump(exclude_none=True, exclude={"datasource_id"})
            ),
            linker=linker,
            semantic=semantic,
            fewshot=fewshot,
            clarification=True,
            interactive=True,
            cancel_check=runs.is_cancel_requested,
            config=pipeline_config,
            ledger=ledger,
            memory=memory,
            memory_workspace_id=workspace,
            agent_repo=agents,
            sandbox=sandbox,
            prices=prices,
        )

    return ApiDeps(
        pipeline_factory=factory,
        runs=runs,
        sink=sink,
        artifacts=artifacts,
        agents=agents,
        datasources=registry,
        prices=prices,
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
