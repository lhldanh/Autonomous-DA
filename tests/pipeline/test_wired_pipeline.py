"""The fully configured pipeline, offline (ADA-191, ADA-202): fan-out + toolset + budgets +
shared cache + LLM queue + memory + reflect + verification, with fakes and in-memory stores.

The fake model (`dataworker.eval.offline.SimModel`) is stateless and thread-safe, so investigators
running in parallel get the same replies whatever the interleaving."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from dataworker.db.models import AgentRole, AgentStatus, EventType
from dataworker.eval.offline import OFFLINE_CASES, SimConnector, SimModel
from dataworker.events import InMemoryEventSink, RunCancelled
from dataworker.execution import LocalArtifactStore
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.llm import InMemoryUsageRecorder, LlmCallQueue, ManagedChatModel, QueueConfig
from dataworker.memory import InMemoryMemoryStore, MemoryManager
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, RunEvidenceChecker, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import StepStatus
from dataworker.sandbox import FakeSandbox
from dataworker.tools import Agent, Phase
from dataworker.tools.toolset import menu
from dataworker.verification import LlmCritic
from tests.memory.fakes import approved, scripted
from tests.memory.fakes import reply as reflect_reply

CASE = OFFLINE_CASES[0]  # 4 independent steps; s1 and s2 run the same SQL
FAIL_STEP = "Total order amount per status"  # step s3
WS = "ws_offline"
RUN = "run_wired"


class SupportedCritic(BaseChatModel):
    """An L2 critic that finds every claim supported (and counts how often it was asked)."""

    n: int = 0

    @property
    def _llm_type(self) -> str:
        return "critic-fake"

    def _generate(self, messages: list[Any], stop=None, run_manager=None, **kwargs: Any):
        self.n += 1
        text = '{"verdict": "supported", "reasons": ["figures match the artifact"]}'
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class World:
    """What outlives a run in production: event sink, findings ledger, memory store."""

    def __init__(self, tmp_path: Path) -> None:
        self.sink = InMemoryEventSink()
        self.ledger = InMemoryFindingsLedger()
        self.store = InMemoryMemoryStore()
        self.manager = MemoryManager(
            self.store, evidence=RunEvidenceChecker(self.ledger, self.sink), sink=self.sink
        )
        self.artifacts = LocalArtifactStore(tmp_path / "artifacts")
        self.connector = SimConnector()
        self.sim = SimModel()
        self.reflect_model = scripted(reflect_reply())
        self.critic_model = SupportedCritic()

    def factory(self, sim: SimModel | None = None) -> Callable[[str], BaseChatModel]:
        model = sim or self.sim

        def make(caller: str) -> BaseChatModel:
            return self.reflect_model if caller == "reflect" else model

        return make

    def pipeline(self, sim: SimModel | None = None, **kw: Any) -> Pipeline:
        cfg = kw.pop(
            "config",
            PipelineConfig(
                fanout=True,
                max_parallel_investigators=4,
                llm_max_concurrency=0,
                memory=True,
                reflect=True,
                max_sql_calls=3,
            ),
        )
        return build_pipeline(
            run_id=kw.pop("run_id", RUN),
            connector=kw.pop("connector", self.connector),
            chat_model_factory=self.factory(sim),
            artifact_store=self.artifacts,
            sink=self.sink,
            ledger=kw.pop("ledger", self.ledger),
            memory=self.manager,
            memory_workspace_id=WS,
            critic=LlmCritic(self.critic_model),
            config=cfg,
            sandbox=kw.pop("sandbox", FakeSandbox()),
            **kw,
        )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def agent_runs(pipe: Pipeline, role: AgentRole) -> list[Any]:
    assert pipe.agents is not None
    return [a for a in pipe.agents.list(pipe.run_id) if a.role is role]


def kinds(pipe: Pipeline, kind: str) -> list[dict[str, Any]]:
    return [e.payload for e in pipe.sink.list_events(pipe.run_id) if e.payload.get("kind") == kind]


def test_fully_configured_run_end_to_end(world: World) -> None:
    world.store.insert(approved("mem_1", "orders_status", "Orders have a status column.", ws=WS))
    pipe = world.pipeline()
    result = pipe.run(CASE.task.question)

    # the report: full, every step done, findings audited (L3), figures from the artifacts
    assert result.status == "succeeded" and result.report_kind == "full", result.errors
    assert result.report is not None
    for desc, _ in CASE.steps:
        assert desc in result.report
    assert "claim coverage: " in result.report and "100%" in result.report
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None and [s.status for s in tree.steps] == [StepStatus.DONE] * 4

    # fan-out: one orchestrator run, four investigators, each with one data query
    [orch] = agent_runs(pipe, AgentRole.ORCHESTRATOR)
    invs = agent_runs(pipe, AgentRole.INVESTIGATOR)
    assert orch.status is AgentStatus.SUCCEEDED
    assert len(invs) == 4 and {a.status for a in invs} == {AgentStatus.SUCCEEDED}
    assert {a.usage.sql_calls for a in invs} == {1}
    assert all(a.parent_agent_run_id == orch.id for a in invs)
    assert len(world.ledger.list(RUN)) == 4  # merged from the private ledgers

    # shared cache: s1 and s2 asked for the same SQL; the connector and the store saw it once
    assert pipe.cache is not None and pipe.cache.stats.misses == 3 and pipe.cache.stats.hits == 1
    assert len(world.connector.sqls) == 3

    # toolset: the investigators were bound to the registry's execute-phase menu
    registry_menu = world.sim.bound_tools[0]
    assert "execute_python" in registry_menu
    assert set(registry_menu) == set(
        menu(_registry(world, pipe), Agent.INVESTIGATOR, Phase.EXECUTE)
    )

    # scan budget: the hook annotated the execute_sql results with its estimate
    scans = [
        e.payload["scan"]
        for e in pipe.sink.list_events(RUN)
        if e.event_type is EventType.TOOL_RESULT and "scan" in e.payload
    ]
    assert len(scans) == 4 and all(s["denied"] is None for s in scans)

    # verification: L1 on every finding, the L2 critic asked once per finding
    assert world.critic_model.n == 4
    assert kinds(pipe, "verified")[0]["verdict"] == "pass"

    # memory: the approved memory reached the planner; reflect ran and recorded its outcome
    assert "<workspace_memory" in world.sim.prompts("plan")[0]
    assert "mem_1" in world.sim.prompts("plan")[0]
    [reflection] = kinds(pipe, "reflection")
    assert not reflection.get("failed") and len(world.reflect_model.calls) == 1

    # the configuration is part of the run's record
    [cfg_event] = kinds(pipe, "pipeline_configured")
    assert cfg_event["fanout"] is True and cfg_event["max_parallel_investigators"] == 4


def _registry(world: World, pipe: Pipeline):
    from dataworker.investigator import InMemoryFindingsLedger
    from dataworker.pipeline.fanout_wiring import PipelineInvestigatorRunner

    runner = pipe.fanout.runner  # type: ignore[union-attr]
    assert isinstance(runner, PipelineInvestigatorRunner)
    return runner.registry_for(InMemoryFindingsLedger())


def test_without_the_toolset_investigators_get_the_five_tool_registry(world: World) -> None:
    cfg = PipelineConfig(fanout=True, toolset=False, llm_max_concurrency=0)
    pipe = world.pipeline(config=cfg)
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert world.sim.bound_tools[0] == [
        "describe_schema",
        "execute_sql",
        "list_tables",
        "record_finding",
        "sample_table",
    ]


def test_sql_call_cap_reaches_the_brief_and_the_agent_run(world: World) -> None:
    pipe = world.pipeline()
    pipe.run(CASE.task.question)
    invs = agent_runs(pipe, AgentRole.INVESTIGATOR)
    assert {a.brief["budget"]["max_sql_calls"] for a in invs} == {3}
    off = world.pipeline(
        run_id="run_nocap",
        config=PipelineConfig(fanout=True, max_sql_calls=0, llm_max_concurrency=0),
    )
    off.run(CASE.task.question)
    assert {
        a.brief["budget"]["max_sql_calls"] for a in agent_runs(off, AgentRole.INVESTIGATOR)
    } == {None}


class SizedConnector(SimConnector):
    """The sqlite table claims to be 1 KiB, so each query is estimated at 1 KiB."""

    def describe_table(self, name: str) -> Any:
        return super().describe_table(name).model_copy(update={"size_bytes": 1024})


def test_scan_budget_refuses_an_over_budget_query_and_the_run_still_finishes(
    world: World,
) -> None:
    pipe = world.pipeline(
        connector=SizedConnector(),
        config=PipelineConfig(
            fanout=True, scan_budget_bytes=2048, llm_max_concurrency=0, shared_cache=False
        ),
    )
    result = pipe.run(CASE.task.question)
    scans = [e.payload["scan"] for e in pipe.sink.list_events(RUN) if "scan" in e.payload]
    denied = [s["denied"] for s in scans if s["denied"]]
    # four queries of 1 KiB against a 2 KiB run budget: two go through, the others are refused
    assert denied and set(denied) == {"scan_budget_exhausted"}
    assert len(scans) - len(denied) == 2
    assert result.status in ("succeeded", "partial")  # a refusal is data for the agent, not a crash


def test_run_budget_exhaustion_produces_a_partial_report(world: World) -> None:
    pipe = world.pipeline(budgets=BudgetConfig(max_tokens=3_000))
    result = pipe.run(CASE.task.question)
    assert result.status == "partial" and result.report_kind == "partial"
    assert result.report is not None and result.report.startswith("# Partial report")
    assert "token budget too low for investigators" in "; ".join(result.errors)
    assert world.sim.calls("investigate") == 0  # nothing was started it could not pay for
    [orch] = agent_runs(pipe, AgentRole.ORCHESTRATOR)
    assert orch.status is AgentStatus.SUCCEEDED  # closed, not left running
    assert pipe.state().budget_exhausted is not None


def test_budget_for_only_some_steps_runs_those_and_reports_the_rest_as_not_executed(
    world: World,
) -> None:
    budget = 8_400  # the plan and two investigators fit (a quarter stays reserved for the report)
    pipe = world.pipeline(budgets=BudgetConfig(max_tokens=budget))
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded" and result.report is not None
    spent = sum(e["tokens"] for e in kinds(pipe, "fan_out_collected"))
    assert 0 < spent <= 0.75 * budget  # in aggregate the investigators stayed in their share
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None
    done = [s.id for s in tree.steps if s.status is StepStatus.DONE]
    pending = [s.id for s in tree.steps if s.status is StepStatus.PENDING]
    assert done == ["r1.s1", "r1.s2"] and pending == ["r1.s3", "r1.s4"]
    assert "token budget too low for investigators" in "; ".join(result.errors)
    assert "Step r1.s4 (Count orders per status) was not executed." in result.report
    assert len(world.ledger.list(RUN)) == 2


def test_one_failing_investigator_does_not_stop_its_siblings(world: World) -> None:
    sim = SimModel(fail_steps=(FAIL_STEP,), fail_times=1)  # crashes once, the retry works
    pipe = world.pipeline(sim)
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    invs = agent_runs(pipe, AgentRole.INVESTIGATOR)
    by_status = sorted(a.status.value for a in invs)
    assert by_status == ["failed", "succeeded", "succeeded", "succeeded", "succeeded"]
    [failed] = [a for a in invs if a.status is AgentStatus.FAILED]
    assert "simulated provider failure" in (failed.error or "")
    # the siblings ran exactly once: only the failed step was re-run
    assert sim.calls("investigate") == 3 * 3 + 1 + 3  # 3 siblings x 3 calls, 1 crash, 3 retry
    assert result.report is not None and "Total order amount per status" in result.report
    first_wave = kinds(pipe, "fan_out_collected")[0]
    assert first_wave["failed"] == ["r1.s3"] and len(first_wave["done"]) == 3


def test_a_permanently_failing_investigator_ends_in_a_partial_report_not_a_crash(
    world: World,
) -> None:
    sim = SimModel(fail_steps=(FAIL_STEP,), fail_times=99)
    pipe = world.pipeline(sim)
    result = pipe.run(CASE.task.question)
    assert result.status == "partial"
    assert any("simulated provider failure" in e for e in result.errors)
    assert len(world.ledger.list(RUN)) >= 3
    statuses = {a.status for a in agent_runs(pipe, AgentRole.INVESTIGATOR)}
    assert statuses == {AgentStatus.FAILED, AgentStatus.SUCCEEDED}


def test_cancellation_stops_running_investigators_and_queued_steps_stay_pending(
    world: World,
) -> None:
    sim = SimModel(latency_s=0.15)
    cfg = PipelineConfig(fanout=True, max_parallel_investigators=2, llm_max_concurrency=0)
    pipe = world.pipeline(sim, config=cfg, cancel_check=lambda _rid: sim.calls("investigate") >= 2)
    t0 = time.monotonic()
    with pytest.raises(RunCancelled):
        pipe.run(CASE.task.question)
    assert time.monotonic() - t0 < 5  # no investigator ran to completion unattended
    [orch] = agent_runs(pipe, AgentRole.ORCHESTRATOR)
    assert orch.status is AgentStatus.CANCELLED
    invs = agent_runs(pipe, AgentRole.INVESTIGATOR)
    assert invs and all(a.status in (AgentStatus.CANCELLED, AgentStatus.SUCCEEDED) for a in invs)
    assert sum(a.status is AgentStatus.CANCELLED for a in invs) >= 2  # incl. the queued ones
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None
    assert any(s.status is StepStatus.PENDING for s in tree.steps)  # a resume can run these
    assert sim.calls("investigate") < 12  # the full run needs 12 investigator calls


def test_llm_queue_bounds_parallel_model_calls_across_investigators(world: World) -> None:
    sim = SimModel(latency_s=0.05)
    recorder = InMemoryUsageRecorder()

    def managed(caller: str) -> BaseChatModel:
        if caller == "reflect":
            return world.reflect_model
        return ManagedChatModel(inner=sim, recorder=recorder, run_id=RUN, caller=caller)

    queue = LlmCallQueue(QueueConfig(max_concurrent=2))
    pipe = build_pipeline(
        run_id=RUN,
        connector=world.connector,
        chat_model_factory=managed,
        artifact_store=world.artifacts,
        sink=world.sink,
        llm_queue=queue,
        config=PipelineConfig(fanout=True, max_parallel_investigators=4, llm_max_concurrency=2),
    )
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert sim.max_concurrent_calls == 2  # 4 investigators, never more than 2 calls in flight
    stats = queue.stats()
    assert stats["calls"] >= 13 if "calls" in stats else True
    assert recorder.totals(RUN).calls >= 13


def test_queue_is_per_process_and_shared_by_runs_with_the_same_limits() -> None:
    from dataworker.pipeline.fanout_wiring import queue_for, reset_queues

    reset_queues()
    a = queue_for(PipelineConfig(llm_max_concurrency=3))
    b = queue_for(PipelineConfig(llm_max_concurrency=3))
    c = queue_for(PipelineConfig(llm_max_concurrency=5))
    assert a is b and a is not c and a is not None
    assert queue_for(PipelineConfig(llm_max_concurrency=0)) is None
    reset_queues()


def test_default_config_keeps_the_single_agent_path(world: World) -> None:
    sink = InMemoryEventSink()
    pipe = build_pipeline(
        run_id="run_default",
        connector=world.connector,
        chat_model_factory=lambda _c: world.sim,
        artifact_store=world.artifacts,
        sink=sink,
    )
    assert pipe.fanout is None and pipe.cache is None and pipe.pipeline_config is None
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded"
    assert world.sim.calls("investigate") == 0 and world.sim.calls("generate") == 4
    assert not [
        e for e in sink.list_events("run_default") if e.payload.get("kind") == "pipeline_configured"
    ]


def test_flags_build_default_memory_and_reflect_when_none_is_given(tmp_path: Path) -> None:
    sim = SimModel()
    reflect_model = scripted(reflect_reply())
    sink = InMemoryEventSink()
    pipe = build_pipeline(
        run_id="run_flags",
        connector=SimConnector(),
        chat_model_factory=lambda c: reflect_model if c == "reflect" else sim,
        artifact_store=LocalArtifactStore(tmp_path),
        sink=sink,
        config=PipelineConfig(memory=True, reflect=True, llm_max_concurrency=0),
    )
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert len(reflect_model.calls) == 1  # the Reflect phase ran with its own model
    assert [e for e in sink.list_events("run_flags") if e.payload.get("kind") == "reflection"]


def test_parallel_runs_do_not_share_cache_or_ledger(world: World) -> None:
    results: dict[str, Any] = {}

    def go(run_id: str) -> None:
        results[run_id] = world.pipeline(run_id=run_id, ledger=InMemoryFindingsLedger()).run(
            CASE.task.question
        )

    pool = [threading.Thread(target=go, args=(f"run_p{i}",)) for i in range(2)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    assert all(r.status == "succeeded" for r in results.values())
    # two runs, three distinct queries each: the second run did not reuse the first one's results
    assert len(world.connector.sqls) == 6
