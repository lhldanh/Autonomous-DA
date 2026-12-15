from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from dataworker.cli import drive
from dataworker.cli.app import Ask, relay
from dataworker.events import EventRecord, EventSink, InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import Pipeline, PipelineResult, build_pipeline
from tests.pipeline.fakes import RoutedChatModel, SqliteConnector


class OfflineRuntime:
    """The CLI `Runtime` over fakes: sqlite connector, scripted model, in-memory events."""

    def __init__(self, model: RoutedChatModel, tmp: Path, **pipeline_kwargs: Any) -> None:
        self.model = model
        self.sink: EventSink = pipeline_kwargs.pop("sink", None) or InMemoryEventSink()
        self.connector = SqliteConnector()
        self.tmp = tmp
        self.kwargs = pipeline_kwargs
        self.described = 0
        self.pipelines: dict[str, Pipeline] = {}

    def describe(self) -> str:
        self.described += 1
        return "offline fakes (no network)"

    def run(self, objective: str, *, run_id: str, ask: Ask) -> PipelineResult:
        pipeline = build_pipeline(
            run_id=run_id,
            connector=self.connector,
            chat_model_factory=lambda _caller: self.model,
            artifact_store=LocalArtifactStore(self.tmp / "artifacts"),
            sink=self.sink,
            **self.kwargs,
        )
        self.pipelines[run_id] = pipeline
        return drive(pipeline, objective, ask)

    def answer(self, run_id: str, text: str, *, ask: Ask) -> PipelineResult:
        pipeline = self.pipelines[run_id]
        return relay(pipeline, pipeline.answer(text), ask)

    def events(self, run_id: str) -> list[EventRecord]:
        return self.sink.list_events(run_id)


class FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def tmp_runtime(tmp_path: Path):
    def _make(model: RoutedChatModel, **kw: Any) -> OfflineRuntime:
        return OfflineRuntime(model, tmp_path, **kw)

    return _make
