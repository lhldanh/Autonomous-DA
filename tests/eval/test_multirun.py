"""Multi-run summary statistics, ordering seed and rendering."""

from __future__ import annotations

from typing import Any

import pytest

from dataworker.eval.runner import Pricing, render_markdown, run_eval, summarize
from dataworker.eval.solvers import DirectAnswer, SolverOutput
from dataworker.eval.tasks import load_tasks
from tests.eval.test_runner import ScriptedSolver, StubConnector

TASKS = {t.id: t for t in load_tasks()}
T1 = TASKS["t01_delivered_order_count"]
T2 = TASKS["t02_average_review_score"]


def ans(v: Any) -> SolverOutput:
    return SolverOutput(answer=DirectAnswer(["n"], [[v]]), input_tokens=100, output_tokens=0)


def make_summary():
    assert T1.expected_answer and T2.expected_answer
    good1, good2 = T1.expected_answer.value, T2.expected_answer.value  # type: ignore[union-attr]
    # run-major order: run0 [t1, t2], run1 [t1, t2], run2 [t1, t2]
    outs = [ans(good1), ans(-1), ans(good1), ans(good2), ans(-1), ans(-1)]
    recs = run_eval(
        [T1, T2],
        ScriptedSolver(outs),
        StubConnector({}),
        runs=3,
        pricing=Pricing(10.0, 0.0),
    )
    meta = {
        "solver": "scripted",
        "model": "fake",
        "model_versions_seen": [],
        "llm_settings": {},
        "connector": "stub",
        "dataset": {"name": "olist", "counts_sha256": "0" * 64},
        "task_set_sha256": "1" * 64,
        "date": "2026-01-01",
    }
    return recs, summarize(recs, [T1, T2], meta)


def test_statistics_block() -> None:
    recs, s = make_summary()
    assert [r.correct for r in recs] == [True, False, True, True, False, False]
    st = s["statistics"]
    t1, t2 = s["per_task"]
    assert (
        t1["outcomes"] == [True, True, False]
        and t1["flaky"]
        and t1["pass_at_1"] == pytest.approx(0.6667, abs=1e-4)
    )
    assert t2["outcomes"] == [False, True, False] and t2["stdev"] == pytest.approx(0.5774, abs=1e-4)
    assert st["flaky_tasks"] == [T1.id, T2.id]
    assert st["pass_at_1_mean"] == pytest.approx(0.5, abs=1e-4)
    assert st["per_run_accuracy_mean"] == pytest.approx(0.5) and st[
        "per_run_accuracy_stdev"
    ] == pytest.approx(0.5)
    lo, hi = st["accuracy_ci95_runs"]
    assert lo < 0.5 < hi and lo > 0.1 and hi < 0.9
    # 3 of 6 runs correct, 600 input tokens at $10 per 1M
    assert st["cost_per_correct_usd"] == pytest.approx(0.002)
    assert st["tokens_per_correct"] == 200.0
    assert s["schema_version"] == 2


def test_cost_per_correct_is_none_without_pricing_or_correct_runs() -> None:
    recs = run_eval([T1], ScriptedSolver([ans(-1)]), StubConnector({}), runs=1)
    st = summarize(recs, [T1], {})["statistics"]
    assert st["cost_per_correct_usd"] is None and st["tokens_per_correct"] is None


def test_markdown_has_statistics_and_labels() -> None:
    _, s = make_summary()
    md = render_markdown(s, "T")
    assert "## Statistics" in md and "Wilson 95% CI" in md and "flaky" in md
    assert "## LLM judge" not in md  # off by default: no judge section


def test_seed_shuffles_task_order_reproducibly() -> None:
    def order(seed: int | None) -> list[str]:
        outs = [ans(0)] * 6
        recs = run_eval([T1, T2], ScriptedSolver(list(outs)), StubConnector({}), runs=3, seed=seed)
        return [r.task_id for r in recs]

    assert order(None) == [T1.id, T2.id] * 3
    assert order(5) == order(5)
    assert any(order(s) != order(None) for s in range(1, 6))
    assert all(sorted(order(5)[i : i + 2]) == sorted([T1.id, T2.id]) for i in (0, 2, 4))
