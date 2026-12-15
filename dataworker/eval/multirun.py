"""Multi-run statistics for a summary: pass@1, spread, intervals, flakiness, cost per correct.

All inputs are run records and the per-task rows ``runner.summarize`` builds. Nothing here calls
a model; the LLM judge block only aggregates verdicts that were stored on the records.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from dataworker.eval.judge import JUDGE_LABEL, JUDGE_PROMPT_VERSION, calibrate_records
from dataworker.eval.stats import is_flaky, majority_outcome, mean, stdev, wilson_interval

STATS_CAVEAT = (
    "Intervals treat runs as independent and tasks as a random sample; both are only roughly "
    "true. With few tasks they are wide and approximate. See docs/eval.md."
)


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def task_row_stats(outcomes: Sequence[bool]) -> dict[str, Any]:
    n = len(outcomes)
    passes = sum(outcomes)
    return {
        "outcomes": list(outcomes),
        "pass_at_1": _r(passes / n if n else None),
        "stdev": _r(stdev([float(o) for o in outcomes])),
        "flaky": is_flaky(passes, n),
        "majority_pass": majority_outcome(passes, n),
    }


def statistics_block(
    records: Sequence[Any],
    per_task: Sequence[dict[str, Any]],
    per_run_accuracy: Sequence[float],
) -> dict[str, Any]:
    n = len(records)
    correct = sum(r.correct for r in records)
    lo, hi = wilson_interval(correct, n)
    rates = [p["passes"] / p["runs"] for p in per_task if p["runs"]]
    majority = sum(majority_outcome(p["passes"], p["runs"]) for p in per_task)
    m_lo, m_hi = wilson_interval(majority, len(per_task))
    costs = [r.cost_usd for r in records if r.cost_usd is not None]
    tokens = sum(r.input_tokens + r.output_tokens for r in records)
    return {
        "pass_at_1_mean": _r(mean(rates)),
        "accuracy_ci95_runs": [round(lo, 4), round(hi, 4)],
        "per_run_accuracy_mean": _r(mean(per_run_accuracy)),
        "per_run_accuracy_stdev": _r(stdev(per_run_accuracy)),
        "task_majority_accuracy": _r(majority / len(per_task) if per_task else None),
        "task_majority_ci95": [round(m_lo, 4), round(m_hi, 4)],
        "flaky_tasks": [p["task_id"] for p in per_task if is_flaky(p["passes"], p["runs"])],
        "cost_per_correct_usd": _r(sum(costs) / correct, 6) if costs and correct else None,
        "tokens_per_correct": round(tokens / correct, 1) if correct else None,
        "caveat": STATS_CAVEAT,
    }


def clarification_block(records: Sequence[Any], ambiguous_ids: set[str]) -> dict[str, Any] | None:
    """Clarified vs correct on the ambiguous-metric tasks (clarifying is not a pass)."""
    rs = [r for r in records if r.task_id in ambiguous_ids]
    if not rs:
        return None
    clarified = [r for r in rs if r.clarified]
    both = sum(1 for r in clarified if r.correct)
    defaults: dict[str, int] = defaultdict(int)
    for r in clarified:
        for a in r.assumptions:
            defaults[a] += 1
    return {
        "ambiguous_tasks": len(ambiguous_ids),
        "n_runs": len(rs),
        "clarified_runs": len(clarified),
        "clarified_rate": round(len(clarified) / len(rs), 4),
        "correct_runs": sum(r.correct for r in rs),
        "correct_rate": round(sum(r.correct for r in rs) / len(rs), 4),
        "clarified_and_correct": both,
        "clarified_not_correct": len(clarified) - both,
        "not_clarified_correct": sum(1 for r in rs if r.correct and not r.clarified),
        "assumed_defaults": dict(sorted(defaults.items())),
    }


def judge_block(records: Sequence[Any]) -> dict[str, Any] | None:
    judged = [r for r in records if r.judge]
    if not judged:
        return None
    ok = [r for r in judged if r.judge.get("status") == "ok"]
    scores = [r.judge["score"] for r in ok if r.judge.get("score") is not None]
    return {
        "label": JUDGE_LABEL,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "n_judged": len(judged),
        "n_invalid_or_error": len(judged) - len(ok),
        "mean_score": _r(mean(scores)),
        "good_rate": _r(sum(1 for r in ok if r.judge.get("good")) / len(ok) if ok else None),
        "calibration_vs_execution_accuracy": calibrate_records(judged),
    }


def pipeline_block(records: Sequence[Any]) -> dict[str, Any] | None:
    stepped = [r.steps for r in records if r.steps is not None]
    if not stepped:
        return None
    status: dict[str, int] = defaultdict(int)
    for r in records:
        if r.pipeline_status:
            status[r.pipeline_status] += 1
    return {
        "mean_steps": _r(mean([float(s) for s in stepped]), 2),
        "status_counts": dict(sorted(status.items())),
        "answer_source": sorted({r.answer_source for r in records if r.answer_source}),
    }
