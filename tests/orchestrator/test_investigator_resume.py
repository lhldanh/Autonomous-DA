"""A killed Execute with `PIPELINE_INVESTIGATOR_RESUME`: the resumed pass reuses the agent run of
the step and its investigator continues from its last node. Fake model that counts its calls, the
in-memory checkpointer, a real `FanOut`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dataworker.agents import InMemoryAgentRunRepository, InvestigatorBrief, run_with_brief
from dataworker.db.models import AgentStatus
from dataworker.events import InMemoryEventSink, run_id_from_config
from dataworker.execution import ExecutionLimits, LocalArtifactStore, SafeExecutor
from dataworker.investigator import (
    InMemoryFindingsLedger,
    InvestigatorConfig,
    InvestigatorResult,
    build_investigator,
    register_finding_tools,
)
from dataworker.orchestrator import BudgetConfig
from dataworker.orchestrator.fanout import AgentContext, FanOut, FanOutConfig
from dataworker.planning import InMemoryPlanRepository, StepStatus
from dataworker.runs import memory_checkpointer
from dataworker.sql import SchemaCatalog
from dataworker.tools import PolicyGateway, RunContextStore, ToolRegistry
from dataworker.tools.sql_tools import register_sql_tools
from tests.connectors.fake import FakeConnector
from tests.investigator.conftest import SQL_ARGS, ScriptedToolModel, ai, call, cite_last_artifact
from tests.orchestrator.test_fanout import RUN, tree_of

CALL_TOKENS = 15


class Killed(BaseException):
    """The process dies: not an `Exception`, so no node, wrapper or pool catches it."""


def _die(_messages: Any) -> Any:
    raise Killed


def _script(*, kill_at: int | None = None) -> list[Any]:
    steps: list[Any] = [
        ai(call("list_tables", {}, "c0")),
        ai(call("execute_sql", SQL_ARGS, "c1")),
        cite_last_artifact(),
        ai(text="Done."),
    ]
    if kill_at is not None:
        steps.insert(kill_at - 1, _die)
    return steps


class World:
    """Everything that outlives the process: plan, agent runs, findings, checkpoints, artifacts."""

    def __init__(self, tmp_path: Path) -> None:
        connector = FakeConnector()
        self.store = LocalArtifactStore(tmp_path / "artifacts")
        self.executor = SafeExecutor(
            connector, SchemaCatalog.from_connector(connector), self.store, ExecutionLimits()
        )
        self.plans = InMemoryPlanRepository()
        self.plans.save_revision(RUN, tree_of("s1"))
        self.agents = InMemoryAgentRunRepository()
        self.ledger = InMemoryFindingsLedger()
        self.sink = InMemoryEventSink()
        self.saver = memory_checkpointer()
        self.models: list[ScriptedToolModel] = []

    def process(self, script: list[Any], *, resume: bool = True) -> FanOut:
        """A fresh process: new FanOut, new model, same durable state."""
        model = ScriptedToolModel(script=script, seen=[], bound_history=[])
        self.models.append(model)
        runs = RunContextStore()

        def runner(brief: InvestigatorBrief, ctx: AgentContext) -> InvestigatorResult:
            registry = ToolRegistry()
            register_sql_tools(registry, self.executor)
            register_finding_tools(registry, ctx.ledger, self.store)
            investigator = build_investigator(
                model,
                PolicyGateway(registry, self.sink),
                lambda config: runs.get(run_id_from_config(config)),
                sink=self.sink,
                config=InvestigatorConfig(max_steps=brief.budget.max_steps or 12),
                checkpointer=self.saver if resume else None,
                scratch_ledger=ctx.ledger if resume else None,
            )
            return run_with_brief(
                investigator,
                brief,
                run_id=ctx.run_id,
                ledger=ctx.run_ledger,
                invocation=ctx.invocation,
                agent_run_id=ctx.agent_run_id,
            )

        return FanOut(
            run_id=RUN,
            plans=self.plans,
            agents=self.agents,
            ledger=self.ledger,
            runner=runner,
            budgets=BudgetConfig(),
            config=FanOutConfig(poll_interval_s=0.01),
            sink=self.sink,
        )


def _state() -> Any:
    from dataworker.orchestrator import GraphState

    return GraphState(objective="why?", plan_step_ids=["s1"])


def test_killed_execute_resumes_the_investigator_without_repeating_or_double_counting(
    tmp_path: Path,
) -> None:
    clean = World(tmp_path / "clean")
    baseline = clean.process(_script()).execute(_state())

    w = World(tmp_path / "killed")
    with pytest.raises(Killed):
        w.process(_script(kill_at=3)).execute(_state())  # dies in the third model call
    assert w.models[0].seen.__len__() == 3
    assert w.plans.get_current(RUN).step("s1").status is StepStatus.RUNNING  # type: ignore[union-attr]
    [row] = [r for r in w.agents.list(RUN) if r.role.value == "investigator"]
    assert row.status is AgentStatus.RUNNING

    result = w.process(_script()[2:]).execute(_state())  # the next process runs Execute again

    assert w.models[1].seen.__len__() == 2  # only the calls that were left
    assert [m.type for m in w.models[1].seen[0]][-4:] == ["ai", "tool", "ai", "tool"]  # its history
    assert result.done_step_ids == ["s1"] and len(result.findings) == 1
    assert w.plans.get_current(RUN).step("s1").status is StepStatus.DONE  # type: ignore[union-attr]
    # the same agent run was continued, not a second one started
    rows = [r for r in w.agents.list(RUN) if r.role.value == "investigator"]
    assert [r.id for r in rows] == [row.id] and rows[0].status is AgentStatus.SUCCEEDED
    # usage is the total of one run: the 4 model replies are counted once
    assert result.tokens_used == baseline.tokens_used == 4 * CALL_TOKENS
    assert rows[0].usage.tokens == 4 * CALL_TOKENS and rows[0].usage.steps == 4
    killed_calls = 1  # the call the process died in produced no reply
    assert sum(len(m.seen) for m in w.models) - killed_calls == len(clean.models[0].seen) == 4


def test_without_the_flag_a_killed_step_is_run_again_from_its_first_message(
    tmp_path: Path,
) -> None:
    w = World(tmp_path)
    with pytest.raises(Killed):
        w.process(_script(kill_at=3), resume=False).execute(_state())
    result = w.process(_script(), resume=False).execute(_state())
    assert len(w.models[1].seen) == 4  # all four calls again: the default is unchanged
    assert [m.type for m in w.models[1].seen[0]] == ["system", "human"]
    assert result.done_step_ids == ["s1"]
    assert result.tokens_used == 4 * CALL_TOKENS  # the dead pass was never charged
