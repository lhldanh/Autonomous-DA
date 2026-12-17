"""The Execute-time clarification and the investigator-resume switch through `build_pipeline`,
offline: flag wiring, the pause / answer round trip, the non-interactive default."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataworker.clarify import load_clarified_objective
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import StepStatus
from dataworker.runs import memory_checkpointer
from tests.orchestrator.test_orchestrator_agent import call, model_for, say
from tests.pipeline.test_orchestrator_pipeline import CASE, STEPS, OrchestratedWorld, cfg

QUESTION = "Should returned orders count as revenue? I assume they do not."


def _script() -> list:
    return [
        say(
            "start the first two",
            call("spawn_investigation", {"step_id": STEPS[0]}, "c0"),
            call("spawn_investigation", {"step_id": STEPS[1]}, "c1"),
        ),
        say(
            "returns matter for the rest",
            call("request_clarification", {"question": QUESTION}, "c2"),
        ),
    ]


def _resumed_script() -> list:
    return [
        say(
            "start the rest",
            call("spawn_investigation", {"step_id": STEPS[2]}, "d0"),
            call("spawn_investigation", {"step_id": STEPS[3]}, "d1"),
        ),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "d2")),
        say("all four answered"),
    ]


def test_switches_default_off_and_read_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert PipelineConfig().investigator_resume is False
    monkeypatch.setenv("PIPELINE_INVESTIGATOR_RESUME", "true")
    assert PipelineConfig().investigator_resume is True


def test_the_investigator_checkpoints_only_with_the_flag(tmp_path: Path) -> None:
    saver = memory_checkpointer()
    off = OrchestratedWorld(tmp_path / "a").pipeline(config=cfg(), checkpointer=saver)
    on = OrchestratedWorld(tmp_path / "b").pipeline(
        config=cfg(investigator_resume=True), checkpointer=saver
    )
    assert off.fanout is not None and on.fanout is not None
    assert off.fanout.runner.checkpointer is None  # type: ignore[attr-defined]
    assert on.fanout.runner.checkpointer is saver  # type: ignore[attr-defined]


def test_an_interactive_run_pauses_for_the_orchestrators_question_and_finishes(
    tmp_path: Path,
) -> None:
    first = model_for(*_script())
    w = OrchestratedWorld(tmp_path, first)
    pipe = w.pipeline(
        config=cfg(orchestrator_tools=True),
        clarification=True,
        interactive=True,
    )
    assert pipe.fanout is not None and pipe.fanout.interactive is True
    result = pipe.run(CASE.task.question)
    while result.status == "paused" and result.question != QUESTION:  # Understand may ask first
        result = pipe.answer("")
    assert result.status == "paused" and result.question == QUESTION

    # the model now plays the resumed pass
    first.script.extend(_resumed_script())
    done = pipe.answer("returns do not count")
    assert done.status == "succeeded" and done.report_kind == "full", done.errors
    tree = pipe.plan_repo.get_current(pipe.run_id)
    assert tree is not None and [s.status for s in tree.steps] == [StepStatus.DONE] * 4
    assert len(w.ledger.list(pipe.run_id)) == 4  # each step investigated once
    clarified = load_clarified_objective(pipe.sink, pipe.run_id)
    assert clarified is not None and "returns do not count" in clarified.objective
    assert "returns do not count" in (done.report or "")  # listed with the other assumptions


def test_a_non_interactive_run_never_pauses_for_it(tmp_path: Path) -> None:
    model = model_for(
        say("ask first", call("request_clarification", {"question": QUESTION}, "c0")),
        say(
            "go on",
            *[call("spawn_investigation", {"step_id": s}, f"c{i}") for i, s in enumerate(STEPS)],
        ),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c9")),
        say("done"),
    )
    w = OrchestratedWorld(tmp_path, model)
    pipe = w.pipeline(config=cfg(orchestrator_tools=True), clarification=True, interactive=False)
    assert pipe.fanout is not None and pipe.fanout.interactive is False
    result = pipe.run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    clarified = load_clarified_objective(pipe.sink, pipe.run_id)
    assert clarified is not None and any(QUESTION in a for a in clarified.assumptions)
