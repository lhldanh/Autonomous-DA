from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest

from dataworker.db import AnalysisRun
from dataworker.planning import InMemoryPlanRepository, PlanRepository, PostgresPlanRepository

# Reuse the throwaway-database fixtures (migrated to head through Alembic) from the runs tests.
from tests.runs.conftest import alembic_cfg, pg_url, session_factory  # noqa: F401

NewRun = Callable[[], str]


@pytest.fixture(
    params=["memory", pytest.param("postgres", marks=pytest.mark.integration)],
)
def backend(request: pytest.FixtureRequest) -> tuple[PlanRepository, NewRun]:
    """The same contract runs against both repositories; Postgres needs a real run row (FK)."""
    if request.param == "memory":
        return InMemoryPlanRepository(), lambda: f"run_{uuid.uuid4().hex[:12]}"
    sf = request.getfixturevalue("session_factory")

    def new_run() -> str:
        rid = f"run_{uuid.uuid4().hex[:12]}"
        with sf.begin() as s:
            s.add(AnalysisRun(id=rid, objective="plan test"))
        return rid

    return PostgresPlanRepository(sf), new_run
