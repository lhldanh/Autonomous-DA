"""PIPELINE_SYNTHESIS through the real graph: scripted planner / Text-to-SQL / synthesizer and an
in-memory sqlite connector. Off changes nothing; on, `## Answer` leads the full and the partial
report, the model is called once after the final verify, never for a cancelled run, and the call is
counted like every other caller's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataworker.db.models import EventType
from dataworker.events import RunCancelled
from dataworker.execution import LocalArtifactStore
from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel
from dataworker.orchestrator import BudgetConfig
from dataworker.pipeline import build_pipeline
from dataworker.pipeline.config import PipelineConfig
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import SqliteConnector, new_model, plan_reply, sql_reply

OBJECTIVE = "Which order statuses are most common and what do they bring in?"
COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
TWO_STEPS = plan_reply(("s1", "Count orders per status", []), ("s2", "Total amount per status", []))
OFF = PipelineConfig(llm_max_concurrency=0)
ON = PipelineConfig(synthesis=True, llm_max_concurrency=0)


class Lazy(list):  # type: ignore[type-arg]
    """A reply script whose items are built when the call happens (finding ids exist only then)."""

    def pop(self, index: int = -1):  # type: ignore[override]
        return super().pop(index)()


def good(answer: str = "Delivered is the most common status, with 3 orders.") -> str:
    return json.dumps(
        {
            "answer": answer,
            "key_points": [{"text": "3 orders were delivered.", "finding_ids": ["FIRST"]}],
            "limits": ["Only five orders were analysed."],
            "confidence": "medium",
        }
    )


def kinds(pipe, kind: str):
    return [e.payload for e in pipe.sink.list_events(RUN_ID) if e.payload.get("kind") == kind]


def first_finding(pipe) -> str:
    return pipe.ledger.list(RUN_ID)[0].id


def run_on(make_pipeline, model, config=ON, **kw):
    pipe = make_pipeline(model, config=config, **kw)
    return pipe, pipe.run(OBJECTIVE)


def sqls():
    return [sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)]


def test_flag_is_off_by_default() -> None:
    assert PipelineConfig().synthesis is False


def test_flag_off_report_has_no_answer_and_never_calls_the_model(make_pipeline) -> None:
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[good()])
    pipe, result = run_on(make_pipeline, model, OFF)
    assert result.status == "succeeded"
    assert "## Answer" not in (result.report or "") and "synthesize" not in model.seen
    assert not kinds(pipe, "synthesis_built") and not kinds(pipe, "synthesis_fallback")
    assert (result.report or "").startswith(f"# Report: {OBJECTIVE}\n\n## Findings")


def test_flag_on_puts_the_answer_first_and_calls_the_model_once_after_verify(
    make_pipeline,
) -> None:
    model = new_model(plan=[TWO_STEPS], generate=sqls())
    pipe = make_pipeline(model, config=ON)
    model.routes["synthesize"] = Lazy([lambda: good().replace("FIRST", first_finding(pipe))])
    result = pipe.run(OBJECTIVE)
    report = result.report or ""
    fid = first_finding(pipe)
    assert result.status == "succeeded" and model.seen.count("synthesize") == 1
    head, _, rest = report.partition("## Answer")
    assert head == f"# Report: {OBJECTIVE}\n\n"
    assert rest.index("Delivered is the most common status, with 3 orders.") < rest.index(
        "## Findings"
    )
    assert "**Confidence:** medium" in rest and "- Only five orders were analysed." in rest
    assert f"- 3 orders were delivered. (`{fid}`)" in rest
    order = [e.node for e in pipe.sink.list_events(RUN_ID) if e.event_type is EventType.NODE_START]
    assert order == ["understand", "explore", "plan", "execute", "verify", "report", "reflect"]
    events = pipe.sink.list_events(RUN_ID)
    verified = next(e.seq for e in events if e.payload.get("kind") == "verified")
    llm = [e for e in events if e.event_type is EventType.LLM_CALL and e.node == "synthesizer"]
    assert len(llm) == 1 and llm[0].seq > verified
    [built] = kinds(pipe, "synthesis_built")
    assert built["key_points"] == 1 and built["dropped_sentences"] == 0 and built["tokens"] == 30
    assert built["fallback"] is False and built["findings"] == 2
    assert not kinds(pipe, "synthesis_fallback")
    assert any(
        c["agent"] == "synthesizer" and c["excluded"] == [] for c in kinds(pipe, "context_built")
    )
    # the answer is not audited as a claim of the report: no figure of it is flagged
    assert "Not traced to any stored result" not in report


def test_a_wrong_key_point_id_and_an_invented_figure_are_dropped_and_noted(make_pipeline) -> None:
    reply = good("Delivered is the most common status, with 3 orders. Revenue grew 77%.").replace(
        "FIRST", "f-made-up"
    )
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[reply])
    pipe, result = run_on(make_pipeline, model)
    report = result.report or ""
    assert "77%" not in report.split("## Findings")[0]
    assert "3 orders were delivered." not in report
    assert "2 statement(s) written for this summary were removed" in report
    [built] = kinds(pipe, "synthesis_built")
    assert built["dropped_sentences"] == 2 and built["key_points"] == 0


def test_unusable_reply_falls_back_to_the_findings(make_pipeline) -> None:
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=["nope", "still nope"])
    pipe, result = run_on(make_pipeline, model)
    report = result.report or ""
    assert result.status == "succeeded" and model.seen.count("synthesize") == 2  # one repair turn
    assert "## Answer" in report and report.index("## Answer") < report.index("## Findings")
    assert "The verified findings state:" in report and "built from the findings" in report
    [fb] = kinds(pipe, "synthesis_fallback")
    assert fb["reason"].startswith("invalid_reply") and fb["findings"] == 2
    [built] = kinds(pipe, "synthesis_built")
    assert built["fallback"] is True and built["tokens"] == 60


def test_a_model_error_still_yields_an_answer_section(make_pipeline) -> None:
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[])  # exhausted: raises
    pipe, result = run_on(make_pipeline, model)
    assert result.status == "succeeded" and "## Answer" in (result.report or "")
    [fb] = kinds(pipe, "synthesis_fallback")
    assert fb["reason"].startswith("model_error")


def test_partial_run_gets_a_partial_answer_after_the_headline(make_pipeline) -> None:
    reply = good("Delivered is the most common status, with 3 orders; revenue is open.")
    model = new_model(
        plan=[TWO_STEPS],
        generate=sqls(),
        synthesize=[reply.replace("FIRST", "x")],
    )
    pipe, result = run_on(make_pipeline, model, budgets=BudgetConfig(max_steps=4))
    report = result.report or ""
    assert result.status == "partial" and result.report_kind == "partial"
    assert report.startswith(
        f"# Partial report: {OBJECTIVE}\n\nThis analysis is incomplete because"
    )
    assert report.index("This analysis is incomplete because") < report.index("## Answer")
    assert report.index("## Answer") < report.index("## Findings so far")
    answer = report.split("## Answer")[1].split("## Findings so far")[0]
    assert "This analysis is incomplete" in answer and "**Confidence:** low" in answer
    assert answer.count("incomplete") == 1  # said once, not repeated among the limits
    [built] = kinds(pipe, "synthesis_built")
    assert built["partial"] is True and built["confidence"] == "low"
    assert built["model_confidence"] == "medium" and built["confidence_ceiling"] == "low"
    assert "partial_run" in built["ceiling_rules"] and built["ceiling_inputs"]["partial"] is True


def test_partial_run_without_findings_still_has_an_answer_and_calls_no_model(
    make_pipeline,
) -> None:
    model = new_model(
        plan=[plan_reply(("s1", "Count orders per status", []))],
        generate=[sql_reply("SELECT nope FROM orders")],
        repair=[sql_reply("SELECT nada FROM orders"), sql_reply("SELECT zip FROM orders")],
    )
    pipe, result = run_on(make_pipeline, model, budgets=BudgetConfig(max_retries_total=0))
    assert result.status == "partial" and "No finding was verified" in (result.report or "")
    assert "synthesize" not in model.seen
    assert kinds(pipe, "synthesis_fallback")[0]["reason"] == "no_findings"


def test_a_cancelled_run_is_never_synthesized(make_pipeline) -> None:
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[good()])
    pipe = make_pipeline(model, config=ON, cancel_check=lambda _rid: True)
    with pytest.raises(RunCancelled):
        pipe.run(OBJECTIVE)
    assert "synthesize" not in model.seen
    assert not kinds(pipe, "synthesis_built") and not kinds(pipe, "synthesis_fallback")


def test_cancel_seen_while_the_report_node_runs_skips_the_call(make_pipeline) -> None:
    """The graph checks before every node; the synthesis step asks once more before the call."""
    counter = {"n": 0, "cancel_at": 10**9}

    def check(_rid: str) -> bool:
        counter["n"] += 1
        return counter["n"] == counter["cancel_at"]

    first = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[good()])
    run_on(make_pipeline, first, cancel_check=check)
    assert first.seen.count("synthesize") == 1
    total = counter["n"]
    counter.update(n=0, cancel_at=total - 1)  # the synthesis step's own check (reflect asks last)
    second = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[good()])
    pipe, result = run_on(make_pipeline, second, cancel_check=check)
    assert "synthesize" not in second.seen
    assert "## Answer" not in (result.report or "") and not kinds(pipe, "synthesis_built")


def test_calls_are_counted_by_the_orchestrator_tier(tmp_path: Path) -> None:
    recorder = InMemoryUsageRecorder()
    model = new_model(plan=[TWO_STEPS], generate=sqls(), synthesize=[good()])

    def factory(caller: str):
        return ManagedChatModel(
            inner=model, recorder=recorder, model_name="fake", run_id=RUN_ID, caller=caller
        )

    pipe = build_pipeline(
        run_id=RUN_ID,
        connector=SqliteConnector(),
        chat_model_factory=factory,
        artifact_store=LocalArtifactStore(tmp_path),
        config=ON,
    )
    pipe.run(OBJECTIVE)
    by_tier = recorder.by_tier(RUN_ID)
    assert by_tier["orchestrator"].calls == 1 and by_tier["orchestrator"].input_tokens == 20
    assert recorder.totals(RUN_ID).calls == 4  # plan + 2 text2sql + synthesizer
    state = pipe.state()
    assert state.budget.tokens >= 30  # the synthesizer's tokens count against the run
