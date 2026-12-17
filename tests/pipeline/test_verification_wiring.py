"""Verification in the real pipeline: the verifier agent, per-level ablation flags, the critic
flag. Fake models only (no LLM, no network)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from dataworker.db.models import AgentRole
from dataworker.eval.offline import OFFLINE_CASES, SimConnector, SimModel
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, build_pipeline
from dataworker.pipeline.config import PipelineConfig

CASE = OFFLINE_CASES[0]
RUN = "run_ver"
COUNT_SQL = {"sql": "SELECT COUNT(*) AS n FROM orders", "purpose": "independent count"}


class FakeVerifier(BaseChatModel):
    """Runs one query, then answers with `verdict` (needs its own result to count)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    verdict: str = "inconclusive"
    bound: list[list[str]] = []  # noqa: RUF012
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-verifier"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        self.bound.append(sorted(getattr(t, "name", str(t)) for t in tools))
        return self.bind()

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.calls += 1
        if any(isinstance(m, ToolMessage) for m in messages):
            body = {
                "verdict": self.verdict,
                "rederived_values": {},
                "reasons": ["my count differs"],
            }
            msg = AIMessage(content=json.dumps(body))
        else:
            call = {"name": "execute_sql", "args": COUNT_SQL, "id": "c1", "type": "tool_call"}
            msg = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class SupportedCritic(BaseChatModel):
    asked: list[int] = []  # noqa: RUF012  # shared with the copy the pipeline makes for its callbacks

    @property
    def n(self) -> int:
        return len(self.asked)

    @property
    def _llm_type(self) -> str:
        return "fake-critic"

    def _generate(self, messages: list[Any], stop=None, run_manager=None, **kwargs: Any):
        self.asked.append(1)
        text = '{"verdict": "supported", "reasons": ["figures match"]}'
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class Env:
    def __init__(self, tmp_path: Path, verifier: FakeVerifier | None = None) -> None:
        self.sink = InMemoryEventSink()
        self.sim = SimModel()
        self.verifier = verifier or FakeVerifier()
        self.critic = SupportedCritic()
        self.callers: list[str] = []
        self.artifacts = LocalArtifactStore(tmp_path / "artifacts")

    def factory(self, caller: str) -> BaseChatModel:
        self.callers.append(caller)
        if caller == "verifier":
            return self.verifier
        return self.critic if caller == "critic" else self.sim

    def pipeline(self, **flags: Any) -> Pipeline:
        return build_pipeline(
            run_id=RUN,
            connector=SimConnector(),
            chat_model_factory=self.factory,
            artifact_store=self.artifacts,
            sink=self.sink,
            budgets=BudgetConfig(max_retries_total=1),
            config=PipelineConfig(llm_max_concurrency=0, **flags),
        )

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [e.payload for e in self.sink.list_events(RUN) if e.payload.get("kind") == kind]


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_defaults_build_no_verifier_and_no_critic(env: Env) -> None:
    pipe = env.pipeline()
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert "verifier" not in env.callers and "critic" not in env.callers
    assert env.kinds("verifier") == [] and env.kinds("verification_skipped") == []
    assert env.verifier.calls == 0 and env.critic.n == 0
    assert env.kinds("verified")[0]["skipped_levels"] == []


def test_verifier_agent_flag_runs_isolated_agent_with_its_own_agent_run(env: Env) -> None:
    pipe = env.pipeline(verifier_agent=True)
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert "verifier" in env.callers  # the verifier tier's model caller
    events = env.kinds("verifier")
    assert len(events) == len(CASE.steps) and {e["verdict"] for e in events} == {"inconclusive"}
    assert all(e["agent_run_id"] for e in events)  # events carry the verifier's agent run
    assert pipe.agents is not None
    runs = [a for a in pipe.agents.list(RUN) if a.role is AgentRole.VERIFIER]
    assert len(runs) == len(CASE.steps)
    # read-only toolbox: SQL yes, writing a finding no
    menu = env.verifier.bound[0]
    assert "execute_sql" in menu and "record_finding" not in menu
    assert env.kinds("verified")[0]["verifier"] is True


def test_contradicted_claim_flows_into_replan(tmp_path: Path) -> None:
    env = Env(tmp_path, FakeVerifier(verdict="contradicted"))
    pipe = env.pipeline(verifier_agent=True)
    pipe.run(CASE.task.question)
    rounds = env.kinds("verified")
    assert rounds[0]["verdict"] == "replan"
    assert rounds[0]["rejected"] and all("verifier:" in r for r in rounds[0]["rejected"].values())
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None and tree.rev > 1  # the planner was asked again


def test_verify_finding_off_disables_the_verifier_and_critic(env: Env) -> None:
    pipe = env.pipeline(verifier_agent=True, critic=True, verify_finding=False)
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert "verifier" not in env.callers and "critic" not in env.callers
    assert {e["level"] for e in env.kinds("verification_skipped")} == {"finding"}
    assert env.kinds("verified")[0]["skipped_levels"] == ["finding"]


def test_verify_step_off_skips_l1_and_says_so(env: Env) -> None:
    result = env.pipeline(verify_step=False).run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert {e["level"] for e in env.kinds("verification_skipped")} == {"step"}
    # no L1 result was recorded as a warning/failure for any finding
    assert all(not v["l1"] for v in env.kinds("verification"))


def test_verify_report_off_skips_the_audit_and_says_so(env: Env) -> None:
    result = env.pipeline(verify_report=False).run(CASE.task.question)
    assert result.status == "succeeded" and result.report is not None
    assert "claim coverage" not in result.report
    assert {e["level"] for e in env.kinds("verification_skipped")} == {"report"}


def test_critic_flag_builds_the_critic_with_the_critic_caller(env: Env) -> None:
    result = env.pipeline(critic=True).run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    assert "critic" in env.callers and env.critic.n == len(CASE.steps)


def test_flags_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_VERIFY_STEP", "false")
    monkeypatch.setenv("PIPELINE_VERIFY_REPORT", "0")
    monkeypatch.setenv("PIPELINE_CRITIC", "1")
    monkeypatch.setenv("PIPELINE_VERIFIER_AGENT", "true")
    c = PipelineConfig()
    assert (c.verify_step, c.verify_finding, c.verify_report) == (False, True, False)
    assert c.critic and c.verifier_agent


def test_verifier_node_gets_the_memory_manager_for_the_veto(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    import dataworker.pipeline.nodes as nodes

    seen: dict[str, Any] = {}
    real = nodes.make_verifier_node

    def spy(**kwargs: Any):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(nodes, "make_verifier_node", spy)
    manager = MagicMock()
    build_pipeline(
        run_id=RUN,
        connector=SimConnector(),
        chat_model_factory=env.factory,
        artifact_store=env.artifacts,
        sink=env.sink,
        budgets=BudgetConfig(max_retries_total=1),
        config=PipelineConfig(llm_max_concurrency=0),
        memory=manager,
        memory_workspace_id="ws1",
    )
    assert seen["memory"] is manager and seen["memory_workspace_id"] == "ws1"
