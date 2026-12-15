from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator

import pytest
from sqlalchemy import text

from dataworker.agents import (
    AgentRunRepository,
    InMemoryAgentRunRepository,
    PostgresAgentRunRepository,
)
from dataworker.db import AnalysisRun

# Throwaway database migrated to head through Alembic (shared with the runs / planning tests).
from tests.runs.conftest import alembic_cfg, pg_url, session_factory  # noqa: F401

NewRun = Callable[[], str]


def wipe_runs(sf) -> None:
    with sf.begin() as s:
        s.execute(text("DELETE FROM app.analysis_run"))  # cascades to agents and events


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def backend(request: pytest.FixtureRequest) -> Iterator[tuple[AgentRunRepository, NewRun]]:
    """One contract, two repositories. Postgres needs a real run row (FK)."""
    if request.param == "memory":
        yield InMemoryAgentRunRepository(), lambda: f"run_{uuid.uuid4().hex[:12]}"
        return
    sf = request.getfixturevalue("session_factory")

    def new_run() -> str:
        rid = f"run_{uuid.uuid4().hex[:12]}"
        with sf.begin() as s:
            s.add(AnalysisRun(id=rid, objective="agent test"))
        return rid

    yield PostgresAgentRunRepository(sf), new_run
    wipe_runs(sf)  # agent run ids are global and the test database is shared


# The investigator test harness (scripted fake chat model, in-memory gateway and ledger).
from tests.investigator.conftest import Env  # noqa: E402


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)
