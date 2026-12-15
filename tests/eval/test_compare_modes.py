"""Single-agent vs fan-out harness (ADA-202), offline: scripted model, simulated latency."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataworker.eval.compare_modes import (
    FANOUT,
    SINGLE,
    CompareReport,
    agreement,
    compare,
    default_modes,
    main,
    mode_stats,
    offline_solver_factory,
    render_markdown,
)
from dataworker.eval.offline import offline_tasks
from dataworker.eval.runner import Pricing, RunRecord


def record(task: str, run: int = 0, **kw: object) -> RunRecord:
    base: dict[str, object] = {
        "task_id": task,
        "run_idx": run,
        "solver": "pipeline",
        "sql": None,
        "result_columns": ["n"],
        "result_preview": [[5]],
        "result_row_count": 1,
        "correct": True,
        "matched": "primary",
        "reason": "",
        "error_kind": None,
        "error_message": None,
        "llm_calls": 4,
        "input_tokens": 1000,
        "output_tokens": 100,
        "cost_usd": 0.5,
        "solve_latency_s": 2.0,
        "exec_latency_s": 0.0,
        "latency_s": 2.0,
        "model_versions": [],
        "started_at": "2026-12-16T00:00:00+00:00",
        "pipeline_status": "succeeded",
    }
    return RunRecord.model_validate({**base, **kw})


def test_mode_stats_aggregates_per_run_means_and_totals() -> None:
    recs = [record("a"), record("b", correct=False, llm_calls=6, latency_s=4.0, cost_usd=1.5)]
    s = mode_stats(SINGLE, recs)
    assert (s.runs, s.correct) == (2, 1) and s.accuracy == pytest.approx(0.5)
    assert s.llm_calls == pytest.approx(5.0) and s.input_tokens == pytest.approx(1000)
    assert s.wall_s_total == pytest.approx(6.0) and s.wall_s_mean == pytest.approx(3.0)
    assert s.cost_usd == pytest.approx(2.0) and s.statuses == {"succeeded": 2}
    assert mode_stats(SINGLE, [record("a", cost_usd=None)]).cost_usd is None
    assert mode_stats(SINGLE, [], wall_total=1.0).accuracy == 0.0


def test_agreement_compares_the_result_tables_per_task_and_run() -> None:
    a = [record("t1"), record("t2"), record("t3", 1)]
    b = [record("t1"), record("t2", result_preview=[[6]]), record("t4")]
    ag = agreement(a, b)
    assert (ag.compared, ag.same, ag.differing) == (2, 1, ["t2#0"])


def test_render_markdown_puts_the_modes_side_by_side() -> None:
    single = mode_stats(SINGLE, [record("a")], wall_total=2.0)
    fan = mode_stats(FANOUT, [record("a", llm_calls=9, latency_s=1.0)], wall_total=1.0)
    report = CompareReport([single, fan], agreement([record("a")], [record("a")]), ["a"], 1, "note")
    text = render_markdown(report)
    assert "| metric | single | fanout |" in text
    assert "| LLM calls / run | 4.0 | 9.0 |" in text
    assert "| accuracy | 100.0% (1/1) | 100.0% (1/1) |" in text
    assert "Same answer in both modes: 1/1." in text and "speedup of fan-out: 2.00x" in text
    assert report.speedup == pytest.approx(2.0)
    assert "$0.500000" in text and text.rstrip().endswith("note")


def test_default_modes_differ_only_in_fanout() -> None:
    single, fan = default_modes(max_parallel=5)
    assert (single.name, fan.name) == (SINGLE, FANOUT)
    diff = {k for k, v in fan.config.model_dump().items() if v != single.config.model_dump()[k]}
    assert diff == {"fanout", "max_parallel_investigators"}
    assert fan.config.max_parallel_investigators == 5


def test_fanout_cuts_wall_time_and_gives_the_same_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wall time is judged by overlap, not by a wall-clock ratio (which flaked on loaded CI):
    the simulated model records how many calls were in flight at once. Sequential investigators
    never overlap; fan-out ones must. Latency only has to be long enough for threads to meet."""
    import threading

    import dataworker.eval.offline as offline

    lock = threading.Lock()
    inflight: dict[str, int] = {}
    peak: dict[str, int] = {}
    current: list[str] = []  # the mode whose solver is being built / run (modes run one by one)

    class RecordingModel(offline.SimModel):
        def _generate(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
            mode = current[-1]
            with lock:
                inflight[mode] = inflight.get(mode, 0) + 1
                peak[mode] = max(peak.get(mode, 0), inflight[mode])
            try:
                return super()._generate(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                with lock:
                    inflight[mode] -= 1

    monkeypatch.setattr(offline, "SimModel", RecordingModel)
    inner = offline_solver_factory(llm_latency_s=0.05, query_latency_s=0.05, artifacts_dir=tmp_path)

    def factory(mode):  # type: ignore[no-untyped-def]
        current.append(mode.name)
        return inner(mode)

    tasks = offline_tasks()[:2]
    report = compare(
        tasks,
        default_modes(max_parallel=4),
        factory,
        runs=1,
        pricing=Pricing(1.0, 2.0),
        sql_counter=lambda conn: len(conn.sqls),
    )
    single, fan = report.by_mode(SINGLE), report.by_mode(FANOUT)
    # same answers, all correct
    assert single.accuracy == fan.accuracy == 1.0
    assert report.agreement.compared == 2 and report.agreement.same == 2
    assert single.statuses == fan.statuses == {"succeeded": 2}
    # 4 independent steps: sequentially every model call waits for the previous one; with fan-out
    # the investigators' calls overlap (critical path: 1 plan + one investigator, not the sum).
    assert peak[SINGLE] == 1
    assert peak[FANOUT] >= 2
    # ...and it is not free: every investigator re-reads its brief and the tool schemas
    assert single.llm_calls == 5 and fan.llm_calls == 13
    assert fan.input_tokens > single.input_tokens
    assert (
        fan.cost_usd is not None and single.cost_usd is not None and fan.cost_usd > single.cost_usd
    )
    # the shared cache ran the duplicate query of the first task once
    assert single.sql_executed == 8 and fan.sql_executed == 7


def test_cli_offline_prints_the_table_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "report.json"
    code = main(
        [
            "--tasks",
            "offline_status_mix",
            "--llm-latency-ms",
            "0",
            "--query-latency-ms",
            "0",
            "--max-parallel",
            "4",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "| metric | single | fanout |" in text and "Same answer in both modes: 1/1." in text
    assert "illustrative" in text  # offline pricing is labelled as such
    data = json.loads(out.read_text())
    assert [m["mode"] for m in data["modes"]] == [SINGLE, FANOUT]
    assert data["agreement"]["same"] == 1 and data["tasks"] == ["offline_status_mix"]
    assert main(["--runs", "0"]) == 2
