"""The real runtime: Postgres run store, Spark JDBC over Olist, an OpenAI-compatible model.

Heavy parts (Spark, the model client, the checkpointer connection) are created inside `run()`,
so `trace` and `export-fixture` only need the database. Nothing here runs in the test suite.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy.engine import make_url

from dataworker.cli.app import Ask, drive, relay
from dataworker.config import Settings, get_settings
from dataworker.db.engine import make_engine, make_session_factory
from dataworker.events import EventRecord, PostgresEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.llm import InMemoryUsageRecorder, get_chat_model
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, PipelineResult, build_pipeline
from dataworker.planning import PostgresPlanRepository
from dataworker.runs import RunManager, config_snapshot, postgres_checkpointer
from dataworker.sql import SchemaCatalog
from dataworker.text2sql import CatalogDescriptions, FewShotStore, SchemaIndex, SchemaLinker
from dataworker.text2sql.semantic import default_layer


class PostgresRuntime:
    def __init__(
        self,
        *,
        artifacts_dir: Path,
        settings: Settings | None = None,
        budgets: BudgetConfig | None = None,
        interactive: bool = True,
    ) -> None:
        # interactive: ambiguous questions pause for an answer; otherwise the default is assumed
        self.settings = settings or get_settings()
        self.artifacts_dir = artifacts_dir
        self.budgets = budgets or BudgetConfig()
        self.interactive = interactive
        self._sf = make_session_factory(make_engine(self.settings.database_url))

    def describe(self) -> str:
        db = make_url(self.settings.database_url).render_as_string(hide_password=True)
        return (
            f"model {self.settings.llm_model or '(LLM_MODEL not set)'}; run store {db}; "
            "data: Olist schema via Spark JDBC (read-only role). This sends prompts containing "
            "schema text to the model and spends tokens."
        )

    def events(self, run_id: str) -> list[EventRecord]:
        return PostgresEventSink(self._sf).list_events(run_id)

    @contextmanager
    def _session(self, run_id: str) -> Iterator[tuple[Pipeline, RunManager]]:
        from dataworker.eval.cli import build_olist_connector  # needs the `spark` extra

        recorder = InMemoryUsageRecorder()

        def model_factory(caller: str):
            return get_chat_model(self.settings, recorder=recorder, run_id=run_id, caller=caller)

        model_factory("probe")  # fail on missing LLM settings before starting Spark
        sink = PostgresEventSink(self._sf)
        manager = RunManager(self._sf, sink)
        connector, _desc = build_olist_connector()
        try:
            with postgres_checkpointer() as saver:
                yield (
                    build_pipeline(
                        run_id=run_id,
                        connector=connector,
                        chat_model_factory=model_factory,
                        artifact_store=LocalArtifactStore(self.artifacts_dir),
                        plan_repo=PostgresPlanRepository(self._sf),
                        sink=sink,
                        checkpointer=saver,
                        budgets=self.budgets,
                        linker=SchemaLinker(
                            SchemaIndex(
                                CatalogDescriptions.olist(),
                                SchemaCatalog.from_connector(connector),
                            )
                        ),
                        semantic=default_layer(),
                        fewshot=FewShotStore.load(),
                        clarification=True,
                        interactive=self.interactive,
                        cancel_check=manager.is_cancel_requested,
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
                run_config=config_snapshot(self.settings, self.budgets.model_dump()),
            )

    def answer(self, run_id: str, text: str, *, ask: Ask) -> PipelineResult:
        """Resume a run paused by a clarification (state comes from the Postgres checkpointer)."""
        with self._session(run_id) as (pipeline, manager):
            result = pipeline.answer(text, manager=manager)
            return relay(pipeline, result, ask, manager=manager)
