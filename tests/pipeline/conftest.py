from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import Pipeline, build_pipeline
from tests.pipeline.fakes import RoutedChatModel, SqliteConnector

RUN_ID = "run_e2e"


@pytest.fixture
def connector() -> SqliteConnector:
    return SqliteConnector()


@pytest.fixture
def make_pipeline(connector: SqliteConnector, tmp_path: Path):
    def _make(model: RoutedChatModel, run_id: str = RUN_ID, **kw) -> Pipeline:
        return build_pipeline(
            run_id=run_id,
            connector=connector,
            chat_model_factory=lambda _caller: model,
            artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
            **kw,
        )

    return _make
