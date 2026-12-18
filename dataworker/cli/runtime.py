"""The real runtime: Postgres run store, Spark (Olist JDBC or NYC taxi Parquet), a chat model.

Heavy parts (Spark, the model client, the checkpointer connection) are created inside `run()`,
so `trace` and `export-fixture` only need the database. Nothing here runs in the test suite.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy.engine import make_url

from dataworker.agents import PostgresAgentRunRepository
from dataworker.api.settings import ApiSettings
from dataworker.cli.app import Ask, drive, relay
from dataworker.cli.datasets import DEFAULT_DATASET, connect, dataset_spec
from dataworker.config import Settings, get_settings
from dataworker.db.engine import make_engine, make_session_factory
from dataworker.events import EventRecord, PostgresEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.llm import InMemoryUsageRecorder, PriceTable, get_chat_model
from dataworker.memory import MemoryManager, PostgresMemoryStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, PipelineResult, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.pipeline.reflect import RunEvidenceChecker
from dataworker.planning import PostgresPlanRepository
from dataworker.runs import RunManager, config_snapshot, postgres_checkpointer
from dataworker.sandbox import make_sandbox
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import SchemaIndex, SchemaLinker


class PostgresRuntime:
    def __init__(
        self,
        *,
        artifacts_dir: Path,
        settings: Settings | None = None,
        budgets: BudgetConfig | None = None,
        interactive: bool = True,
        pipeline_config: PipelineConfig | None = None,
        dataset: str = DEFAULT_DATASET,
        data_root: Path | None = None,
    ) -> None:
        # interactive: ambiguous questions pause for an answer; otherwise the default is assumed
        self.settings = settings or get_settings()
        self.artifacts_dir = artifacts_dir
        self.budgets = budgets or BudgetConfig()
        self.interactive = interactive
        self.pipeline_config = pipeline_config or PipelineConfig.from_settings(self.settings)
        self.dataset = dataset_spec(dataset, data_root)
        self.data_root = data_root
        self._sf = make_session_factory(make_engine(self.settings.database_url))

    def describe(self) -> str:
        db = make_url(self.settings.database_url).render_as_string(hide_password=True)
        return (
            f"model {self.settings.llm_model or '(LLM_MODEL not set)'}; run store {db}; "
            f"{self.dataset.describe}"
        )

    def events(self, run_id: str) -> list[EventRecord]:
        return PostgresEventSink(self._sf).list_events(run_id)

    @contextmanager
    def _session(self, run_id: str) -> Iterator[tuple[Pipeline, RunManager]]:
        recorder = InMemoryUsageRecorder()

        def model_factory(caller: str):
            return get_chat_model(self.settings, recorder=recorder, run_id=run_id, caller=caller)

        model_factory("probe")  # fail on missing LLM settings before starting Spark
        sink = PostgresEventSink(self._sf)
        manager = RunManager(self._sf, sink)
        connector = connect(self.dataset, self.data_root)  # needs the `spark` extra
        cfg = self.pipeline_config
        ledger = InMemoryFindingsLedger()
        memory = (  # workspace memory lives in Postgres; the evidence check reads this run's ledger
            MemoryManager(
                PostgresMemoryStore(self._sf),
                evidence=RunEvidenceChecker(ledger, sink),
                sink=sink,
            )
            if cfg.memory or cfg.reflect
            else None
        )
        artifacts = LocalArtifactStore(self.artifacts_dir)
        api = ApiSettings()  # SANDBOX_BACKEND / SANDBOX_IMAGE (env or .env); default: no sandbox
        sandbox = make_sandbox(api.sandbox_backend, api.sandbox_image, artifacts)
        try:
            with postgres_checkpointer() as saver:
                yield (
                    build_pipeline(
                        run_id=run_id,
                        connector=connector,
                        chat_model_factory=model_factory,
                        artifact_store=artifacts,
                        sandbox=sandbox,
                        plan_repo=PostgresPlanRepository(self._sf),
                        sink=sink,
                        checkpointer=saver,
                        budgets=self.budgets,
                        linker=SchemaLinker(
                            SchemaIndex(
                                self.dataset.descriptions(),
                                SchemaCatalog.from_connector(connector),
                            )
                        ),
                        semantic=self.dataset.semantic(),
                        fewshot=self.dataset.fewshot(),
                        clarification=True,
                        interactive=self.interactive,
                        cancel_check=manager.is_cancel_requested,
                        config=cfg,
                        ledger=ledger,
                        memory=memory,
                        memory_workspace_id=self.dataset.workspace_id,
                        agent_repo=PostgresAgentRunRepository(self._sf),
                        prices=PriceTable.from_settings(self.settings),
                    ),
                    manager,
                )
        finally:
            connector.close()

    def run(self, objective: str, *, run_id: str, ask: Ask) -> PipelineResult:
        with self._session(run_id) as (pipeline, manager):
            return drive(
                pipeline,
                objective,
                ask,
                manager=manager,
                run_config={
                    **config_snapshot(self.settings, self.budgets.model_dump()),
                    "pipeline": self.pipeline_config.describe(),
                },
            )

    def answer(self, run_id: str, text: str, *, ask: Ask) -> PipelineResult:
        """Resume a run paused by a clarification (state comes from the Postgres checkpointer)."""
        with self._session(run_id) as (pipeline, manager):
            result = pipeline.answer(text, manager=manager)
            return relay(pipeline, result, ask, manager=manager)
