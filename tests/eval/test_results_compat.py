"""Result-file schema: the committed baseline_v0 still loads and compares; new files are v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataworker.eval.cli import main, select_tasks
from dataworker.eval.paired import compare_files, compare_summaries, render_comparison
from dataworker.eval.results import SCHEMA_VERSION, ResultFileError, load_summary
from dataworker.eval.runner import RunRecord, render_markdown, summarize
from dataworker.eval.tasks import REPO_ROOT, load_tasks

BASELINE = REPO_ROOT / "benchmarks" / "results" / "baseline_v0.json"
TASKS = {t.id: t for t in load_tasks()}


def test_baseline_v0_loads_as_legacy_version_1() -> None:
    s = load_summary(BASELINE)
    assert s["schema_version"] == 1
    assert s["solver"] == "naive" and s["n_runs_total"] == 45
    assert len(s["per_task"]) >= 15


def test_baseline_compares_with_itself() -> None:
    c = compare_files(BASELINE, BASELINE, n_boot=500)
    assert c["diff"]["b_minus_a"] == 0 and c["mcnemar"]["p_value"] == 1.0
    assert c["changed_tasks"] == []
    md = render_comparison(c)
    assert "McNemar exact p" in md and "| accuracy | 93.3% | 93.3% |" in md


def test_baseline_vs_modified_copy(tmp_path: Path) -> None:
    data = json.loads(BASELINE.read_text())
    better = json.loads(BASELINE.read_text())
    for t in better["per_task"]:
        if t["passes"] == 0:
            t["passes"] = t["runs"]
    better["name"] = "better"
    better["schema_version"] = 2
    path = tmp_path / "better.json"
    path.write_text(json.dumps(better))
    c = compare_summaries(data, load_summary(path), seed=1, n_boot=500)
    assert c["mcnemar"]["only_b_passes"] == 1 and c["mcnemar"]["only_a_passes"] == 0
    assert c["diff"]["b_minus_a"] == pytest.approx(1 / len(data["per_task"]))
    assert [t["task_id"] for t in c["changed_tasks"]] == ["t12_total_revenue_2017"]


def test_compare_cli_prints_markdown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["compare", str(BASELINE), str(BASELINE), "--seed", "3", "--bootstrap", "200"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Eval comparison: baseline_v0 vs baseline_v0")
    assert "seed 3" in out and "| paired tasks |" in out


def test_compare_cli_reports_bad_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    assert main(["compare", str(bad), str(BASELINE)]) == 2
    assert "not an eval summary" in capsys.readouterr().err
    future = json.loads(BASELINE.read_text())
    future["schema_version"] = SCHEMA_VERSION + 1
    bad.write_text(json.dumps(future))
    with pytest.raises(ResultFileError, match="not supported"):
        load_summary(bad)


def test_disjoint_task_sets_are_rejected() -> None:
    a: dict[str, Any] = {"per_task": [{"task_id": "x", "runs": 1, "passes": 1}]}
    b: dict[str, Any] = {"per_task": [{"task_id": "y", "runs": 1, "passes": 1}]}
    for s in (a, b):
        s["schema_version"] = 1
    with pytest.raises(ValueError, match="share no task ids"):
        compare_summaries(a, b)


def test_legacy_summary_still_renders_without_new_sections() -> None:
    legacy = json.loads(BASELINE.read_text())
    md = render_markdown(legacy, "Eval: baseline_v0")
    assert "## Per-task pass rate" in md and "## Statistics" not in md
    # and the committed markdown is still what the legacy renderer produces
    committed = (BASELINE.with_suffix(".md")).read_text()
    assert md == committed


def test_old_jsonl_records_load_with_defaults() -> None:
    old = {
        "task_id": "t01",
        "run_idx": 0,
        "solver": "naive",
        "sql": "SELECT 1",
        "result_columns": ["n"],
        "result_preview": [[1]],
        "result_row_count": 1,
        "correct": True,
        "matched": "primary",
        "reason": "match",
        "error_kind": None,
        "error_message": None,
        "llm_calls": 1,
        "input_tokens": 1,
        "output_tokens": 1,
        "cost_usd": None,
        "solve_latency_s": 0.1,
        "exec_latency_s": 0.1,
        "latency_s": 0.2,
        "model_versions": [],
        "started_at": "2026-01-01T00:00:00+00:00",
    }
    rec = RunRecord.model_validate(old)
    assert rec.clarified is False and rec.judge is None and rec.steps is None
    s = summarize([rec], [TASKS["t01_delivered_order_count"]], {"solver": "naive"})
    assert s["schema_version"] == SCHEMA_VERSION


def test_select_tasks_globs_and_unknown_patterns() -> None:
    tasks = list(TASKS.values())
    assert [t.id for t in select_tasks(tasks, ["t01_*", "t02_average_review_score"])] == [
        "t01_delivered_order_count",
        "t02_average_review_score",
    ]
    assert select_tasks(tasks, None) == tasks
    with pytest.raises(SystemExit, match="nothing_here"):
        select_tasks(tasks, ["nothing_here*"])


def test_judge_flag_requires_pipeline_solver() -> None:
    with pytest.raises(SystemExit, match="--solver pipeline"):
        main(["--solver", "naive", "--judge"])
