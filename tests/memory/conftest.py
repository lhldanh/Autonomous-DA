from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from dataworker.events import InMemoryEventSink
from dataworker.memory import (
    GateConfig,
    InMemoryMemoryStore,
    MemoryManager,
    MemoryStore,
    PostgresMemoryStore,
    StaticEvidenceChecker,
)

# Reuse the throwaway-database fixtures (migrated to head through Alembic) from the runs tests.
from tests.runs.conftest import alembic_cfg, pg_url, session_factory  # noqa: F401

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)  # strictly increasing: stable newest-first order
        return self.now


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def store(request: pytest.FixtureRequest) -> MemoryStore:
    """The same contract runs against both stores. Tests use a fresh workspace id each."""
    if request.param == "memory":
        return InMemoryMemoryStore()
    return PostgresMemoryStore(request.getfixturevalue("session_factory"))


@pytest.fixture
def ws() -> str:
    return f"ws_{uuid.uuid4().hex[:10]}"


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def evidence() -> StaticEvidenceChecker:
    return StaticEvidenceChecker()


MakeManager = Callable[..., MemoryManager]


@pytest.fixture
def make_manager(store: MemoryStore, clock: Clock, evidence: StaticEvidenceChecker) -> MakeManager:
    def make(config: GateConfig | None = None, sink: InMemoryEventSink | None = None):
        return MemoryManager(store, evidence=evidence, sink=sink, config=config, clock=clock)

    return make
