"""Dollar budget through the real graph (scripted model, in-memory sqlite): partial report,
events, report footer, unpriced models, and the config surfaces (env, API options, CLI flag)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dataworker.api.models import RunOptions
from dataworker.cli.app import build_parser, config_from_args
from dataworker.db.models import EventType
from dataworker.execution import LocalArtifactStore
from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel, ModelPrice, PriceTable
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import Pipeline, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import RoutedChatModel, SqliteConnector, new_model, plan_reply, sql_reply

OBJECTIVE = "Which order statuses are most common and what do they bring in?"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
TWO_STEPS = plan_reply(("s1", "Count orders", []), ("s2", "Total amount", ["s1"]))
# every scripted call is 20 in + 10 out tokens: $0.03 on "paid", unknown on "mystery"
PRICES = PriceTable({"paid": ModelPrice(1000.0, 1000.0)})


def build(
    tmp_path: Path,
    model: RoutedChatModel,
    model_name: str,
    **kw: Any,
) -> Pipeline:
    recorder = InMemoryUsageRecorder()

    def factory(caller: str) -> ManagedChatModel:
        return ManagedChatModel(
            inner=model, recorder=recorder, model_name=model_name, run_id=RUN_ID, caller=caller
        )

    return build_pipeline(
        run_id=RUN_ID,
        connector=SqliteConnector(),
        chat_model_factory=factory,
        artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
        prices=PRICES,
        **kw,
    )


def tool_events(pipe: Pipeline, kind: str) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in pipe.sink.list_events(RUN_ID)
        if e.event_type is EventType.TOOL_RESULT and e.payload.get("kind") == kind
    ]


def test_exhausted_dollars_end_in_a_partial_report(tmp_path: Path) -> None:
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    pipe = build(tmp_path, model, "paid", budgets=BudgetConfig(max_cost_usd=0.05))

    result = pipe.run(OBJECTIVE)

    assert result.status == "partial" and result.report_kind == "partial"
    assert "cost_budget_exhausted" in (result.report or "")
    assert "cost: $" in (result.report or "")
    assert model.seen == ["plan", "generate"]  # the second generation was refused, not sent
    assert pipe.state().budget_exhausted is not None
    assert pipe.state().budget.cost_usd >= 0.05


def test_cost_budget_snapshots_at_phase_boundaries(tmp_path: Path) -> None:
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    pipe = build(tmp_path, model, "paid", budgets=BudgetConfig(max_cost_usd=10.0))

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded"
    snaps = tool_events(pipe, "cost_budget")
    phases = [s["phase"] for s in snaps]
    assert phases[:6] == ["understand", "explore", "plan", "execute", "verify", "report"]
    last = snaps[-1]
    assert last["max_usd"] == 10.0 and last["status"] == "ok"
    assert last["spent_usd"] == pytest.approx(0.09)  # plan + two generations
    assert last["remaining_usd"] == pytest.approx(10.0 - 0.09)
    assert set(last["by_tier"]) == {"planner", "investigator"}
    assert last["by_tier"]["planner"]["cost_usd"] == pytest.approx(0.03)
    assert last["by_tier"]["investigator"]["cost_usd"] == pytest.approx(0.06)
    # the footer of the full report states the dollars
    assert "- cost: $0.0900" in (result.report or "")


def test_unpriced_model_logs_an_event_and_only_tokens_are_enforced(tmp_path: Path) -> None:
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    # a dollar budget no priced run could meet: it must not end this one
    pipe = build(tmp_path, model, "mystery", budgets=BudgetConfig(max_cost_usd=0.0001))

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded"
    unpriced = tool_events(pipe, "cost_unpriced")
    assert len(unpriced) == 1 and unpriced[0]["model"] == "mystery"
    assert tool_events(pipe, "cost_budget")[-1]["status"] == "unknown"
    assert "cost: unknown" in (result.report or "")
    assert pipe.state().budget.cost_unpriced


def test_no_dollar_budget_is_unchanged(tmp_path: Path) -> None:
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    pipe = build(tmp_path, model, "paid")
    result = pipe.run(OBJECTIVE)
    assert result.status == "succeeded"
    assert tool_events(pipe, "cost_budget") == [] and tool_events(pipe, "cost_unpriced") == []
    assert "cost:" not in (result.report or "")
    assert not pipe.state().budget.cost_metered


def test_env_var_sets_the_dollar_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE_MAX_COST_USD", "0.05")
    cfg = PipelineConfig()
    assert cfg.max_cost_usd == 0.05
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    result = build(tmp_path, model, "paid", config=cfg).run(OBJECTIVE)
    assert result.status == "partial" and "cost_budget_exhausted" in (result.report or "")


def test_an_explicit_budget_beats_the_env_value(tmp_path: Path) -> None:
    model = new_model(plan=[TWO_STEPS], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    cfg = PipelineConfig(max_cost_usd=0.01)
    pipe = build(tmp_path, model, "paid", config=cfg, budgets=BudgetConfig(max_cost_usd=5.0))
    assert pipe.run(OBJECTIVE).status == "succeeded"


def test_api_run_options_and_cli_flag() -> None:
    opts = RunOptions(max_cost_usd=0.25)
    assert BudgetConfig(**opts.model_dump(exclude_none=True)).max_cost_usd == 0.25
    with pytest.raises(ValueError):
        RunOptions(max_cost_usd=0)
    args = build_parser().parse_args(["run", "q", "--max-cost-usd", "1.5"])
    assert config_from_args(args).max_cost_usd == 1.5
    assert config_from_args(build_parser().parse_args(["run", "q"])).max_cost_usd is None
