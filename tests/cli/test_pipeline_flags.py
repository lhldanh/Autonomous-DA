"""CLI pipeline flags (--fanout, --max-parallel, --memory, ...) and PipelineConfig sources."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from dataworker.cli import main
from dataworker.cli.app import build_parser, config_from_args, drive
from dataworker.config import Settings
from dataworker.eval.offline import OFFLINE_CASES, SimConnector, SimModel
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import build_pipeline
from dataworker.pipeline.config import GIB, PipelineConfig

CASE = OFFLINE_CASES[0]


def args_for(*flags: str) -> Any:
    return build_parser().parse_args(["run", "q", "--yes", *flags])


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in [k for k in os.environ if k.startswith("PIPELINE_")]:
        monkeypatch.delenv(key)


def test_defaults_are_safe_and_documented() -> None:
    c = PipelineConfig()
    assert (c.fanout, c.memory, c.reflect, c.verifier_agent) == (False, False, False, False)
    assert c.shared_cache and c.toolset  # protective / harmless: on
    assert c.scan_budget_bytes == 50 * GIB and c.llm_max_concurrency == 4
    assert c.max_parallel_investigators == 3 and c.max_sql_calls == 12


def test_environment_overrides_defaults_and_arguments_override_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_FANOUT", "true")
    monkeypatch.setenv("PIPELINE_MAX_PARALLEL_INVESTIGATORS", "5")
    monkeypatch.setenv("PIPELINE_SCAN_BUDGET_BYTES", "0")
    c = PipelineConfig()
    assert c.fanout and c.max_parallel_investigators == 5 and c.scan_budget_bytes == 0
    assert PipelineConfig(fanout=False).fanout is False
    with pytest.raises(ValueError):
        PipelineConfig(max_parallel_investigators=0)


def test_queue_limits_come_from_the_llm_settings_unless_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = Settings(llm_max_concurrency=9, llm_requests_per_minute=120.0)
    c = PipelineConfig.from_settings(s)
    assert c.llm_max_concurrency == 9 and c.llm_requests_per_minute == 120.0
    assert PipelineConfig.from_settings(s, llm_max_concurrency=2).llm_max_concurrency == 2
    monkeypatch.setenv("PIPELINE_LLM_MAX_CONCURRENCY", "7")
    assert PipelineConfig.from_settings(s).llm_max_concurrency == 7  # PIPELINE_* beats LLM_*


def test_flags_map_to_config_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    unset = config_from_args(args_for())
    assert unset == PipelineConfig.from_settings(Settings())  # nothing given: defaults
    c = config_from_args(
        args_for(
            "--fanout",
            "--max-parallel",
            "6",
            "--max-sql-calls",
            "4",
            "--no-cache",
            "--no-toolset",
            "--scan-budget-gib",
            "2",
            "--llm-concurrency",
            "0",
            "--memory",
            "--reflect",
            "--synthesis",
            "--verifier-agent",
        )
    )
    assert c.fanout and c.max_parallel_investigators == 6 and c.max_sql_calls == 4
    assert not c.shared_cache and not c.toolset
    assert c.scan_budget_bytes == 2 * GIB and c.llm_max_concurrency == 0
    assert c.memory and c.reflect and c.verifier_agent and c.synthesis
    assert not config_from_args(args_for("--synthesis", "--no-synthesis")).synthesis
    monkeypatch.setenv("PIPELINE_FANOUT", "1")
    assert config_from_args(args_for()).fanout  # env applies when the flag is absent
    assert not config_from_args(args_for("--no-fanout")).fanout  # and the flag beats it


def test_default_runtime_factory_carries_the_flags(tmp_path: Path) -> None:
    from dataworker.cli.app import default_runtime_factory

    args = build_parser().parse_args(
        ["run", "q", "--yes", "--fanout", "--max-parallel", "2", "--artifacts-dir", str(tmp_path)]
    )
    runtime = default_runtime_factory(args)  # builds an engine lazily: no database is contacted
    cfg = getattr(runtime, "pipeline_config", None)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.fanout and cfg.max_parallel_investigators == 2


class SimRuntime:
    """The CLI `Runtime` over the offline fakes, configured like the real one from the flags."""

    def __init__(self, config: PipelineConfig, tmp: Path) -> None:
        self.config, self.tmp = config, tmp
        self.sink = InMemoryEventSink()
        self.model = SimModel()

    def describe(self) -> str:
        return "offline"

    def run(self, objective: str, *, run_id: str, ask: Any) -> Any:
        pipe = build_pipeline(
            run_id=run_id,
            connector=SimConnector(),
            chat_model_factory=lambda _c: self.model,
            artifact_store=LocalArtifactStore(self.tmp),
            sink=self.sink,
            config=self.config,
        )
        return drive(pipe, objective, ask)

    def answer(self, run_id: str, text: str, *, ask: Any) -> Any:
        raise NotImplementedError

    def events(self, run_id: str) -> list[Any]:
        return self.sink.list_events(run_id)


def test_run_with_fanout_flags_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    holder: list[SimRuntime] = []

    def factory(args: Any) -> SimRuntime:
        rt = SimRuntime(config_from_args(args), tmp_path)
        holder.append(rt)
        return rt

    code = main(
        [
            "run",
            CASE.task.question,
            "--yes",
            "--run-id",
            "run_flags",
            "--fanout",
            "--max-parallel",
            "4",
            "--llm-concurrency",
            "0",
        ],
        runtime_factory=factory,
        stdin=io.StringIO(),
    )
    out, err = capsys.readouterr()
    assert code == 0 and out.startswith("# Report: ") and "run run_flags: succeeded" in err
    rt = holder[0]
    assert rt.model.calls("investigate") == 12 and rt.model.calls("generate") == 0
    configured = [
        e.payload for e in rt.events("run_flags") if e.payload.get("kind") == "pipeline_configured"
    ]
    assert configured and configured[0]["fanout"] is True
    assert configured[0]["max_parallel_investigators"] == 4
