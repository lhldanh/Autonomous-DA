"""`PIPELINE_ORCHESTRATOR_TOOLS` through `build_pipeline`, offline: the flag wires the agent
(model caller `orchestrator`), and with the flag off the run is the deterministic fan-out."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from dataworker.db.models import AgentRole
from dataworker.pipeline import Pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import StepStatus
from tests.orchestrator.test_orchestrator_agent import call, model_for, say
from tests.pipeline.test_wired_pipeline import CASE, World

STEPS = ["r1.s1", "r1.s2", "r1.s3", "r1.s4"]  # ids the offline planner gives


class OrchestratedWorld(World):
    def __init__(self, tmp_path: Path, orchestrator: BaseChatModel | None = None) -> None:
        super().__init__(tmp_path)
        self.orchestrator = orchestrator
        self.callers: list[str] = []

    def factory(self, sim: Any = None) -> Callable[[str], BaseChatModel]:
        inner = super().factory(sim)

        def make(caller: str) -> BaseChatModel:
            self.callers.append(caller)
            if caller == "orchestrator":
                assert self.orchestrator is not None, "the orchestrator model is not wanted here"
                return self.orchestrator
            return inner(caller)

        return make


def cfg(**kw: Any) -> PipelineConfig:
    return PipelineConfig(
        fanout=True, max_parallel_investigators=4, llm_max_concurrency=0, max_sql_calls=3, **kw
    )


def _no_ms(text: str | None) -> str:
    """The report without what varies with timing: durations, artifact ids, token counts."""
    out = re.sub(r"\d+ ms", "N ms", text or "")
    out = re.sub(r"\d+(?:\.\d+)? s\b", "N s", out)
    out = re.sub(r"art-[0-9a-f]+", "art-X", out)
    return re.sub(r"tokens: \d+", "tokens: N", out)


def events_of(pipe: Pipeline) -> Counter[tuple[str, str | None, str]]:
    return Counter(
        (e.event_type.value, e.node, str(e.payload.get("kind")))
        for e in pipe.sink.list_events(pipe.run_id)
        if e.payload.get("kind") != "pipeline_configured"
    )


def test_flag_is_off_by_default_and_needs_fanout() -> None:
    assert PipelineConfig().orchestrator_tools is False
    assert PipelineConfig().orchestrator_max_turns == 12
    assert PipelineConfig(orchestrator_tools=True).describe()["orchestrator_tools"] is True


def test_flag_off_is_the_deterministic_fanout(tmp_path: Path) -> None:
    a = OrchestratedWorld(tmp_path / "a")
    b = OrchestratedWorld(tmp_path / "b")
    pipe_a = a.pipeline(config=cfg(), run_id="run_eq")
    pipe_b = b.pipeline(config=cfg(orchestrator_tools=False), run_id="run_eq")
    assert pipe_a.fanout is not None and pipe_a.fanout.orchestrator_loop is None
    res_a, res_b = pipe_a.run(CASE.task.question), pipe_b.run(CASE.task.question)
    assert res_a.status == res_b.status == "succeeded"
    assert _no_ms(res_a.report) == _no_ms(res_b.report)
    ev_a, ev_b = events_of(pipe_a), events_of(pipe_b)
    assert ev_a.keys() == ev_b.keys()  # fan_out_started may be split differently by timing
    assert not any("orchestrator_" in kind for _, _, kind in ev_a)
    assert "orchestrator" not in a.callers and "orchestrator" not in b.callers
    claims = lambda w: sorted(f.claim for f in w.ledger.list("run_eq"))  # noqa: E731
    assert claims(a) == claims(b) and len(claims(a)) == 4


def test_flag_without_fanout_is_ignored(tmp_path: Path) -> None:
    w = OrchestratedWorld(tmp_path)
    pipe = w.pipeline(config=PipelineConfig(orchestrator_tools=True, llm_max_concurrency=0))
    assert pipe.fanout is None and "orchestrator" not in w.callers


def test_orchestrated_run_end_to_end(tmp_path: Path) -> None:
    model = model_for(
        say(
            "four independent steps, start them all",
            *[call("spawn_investigation", {"step_id": s}, f"c{i}") for i, s in enumerate(STEPS)],
        ),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c9")),
        say("all four answered"),
    )
    w = OrchestratedWorld(tmp_path, model)
    pipe = w.pipeline(config=cfg(orchestrator_tools=True, orchestrator_max_turns=5))
    result = pipe.run(CASE.task.question)

    assert result.status == "succeeded" and result.report_kind == "full", result.errors
    assert "orchestrator" in w.callers  # the tier-aware caller label
    tree = pipe.plan_repo.get_current(pipe.run_id)
    assert tree is not None and [s.status for s in tree.steps] == [StepStatus.DONE] * 4
    assert len(w.ledger.list(pipe.run_id)) == 4
    assert pipe.agents is not None
    [orch] = [a for a in pipe.agents.list(pipe.run_id) if a.role is AgentRole.ORCHESTRATOR]
    invs = [a for a in pipe.agents.list(pipe.run_id) if a.role is AgentRole.INVESTIGATOR]
    assert len(invs) == 4 and all(a.parent_agent_run_id == orch.id for a in invs)
    decisions = [
        e.payload
        for e in pipe.sink.list_events(pipe.run_id)
        if e.payload.get("kind") == "orchestrator_decision"
    ]
    assert [d["tool"] for d in decisions] == ["spawn_investigation"] * 4 + ["collect_findings"]
    assert all(d["ok"] for d in decisions), [
        (d["tool"], d["args"], d["code"], d["message"]) for d in decisions
    ]
    [cfg_event] = [
        e.payload
        for e in pipe.sink.list_events(pipe.run_id)
        if e.payload.get("kind") == "pipeline_configured"
    ]
    assert cfg_event["orchestrator_tools"] is True


def test_a_broken_orchestrator_model_still_completes_the_run(tmp_path: Path) -> None:
    w = OrchestratedWorld(tmp_path, model_for(RuntimeError("provider is down")))
    pipe = w.pipeline(config=cfg(orchestrator_tools=True))
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    tree = pipe.plan_repo.get_current(pipe.run_id)
    assert tree is not None and all(s.status is StepStatus.DONE for s in tree.steps)
    assert len(w.ledger.list(pipe.run_id)) == 4


@pytest.mark.parametrize("turns", [0, 51])
def test_turn_cap_is_validated(turns: int) -> None:
    with pytest.raises(ValueError):
        PipelineConfig(orchestrator_max_turns=turns)
