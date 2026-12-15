"""LLM judge with fake models: strict parsing, repair, isolation, calibration, no pass/fail."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from dataworker.eval.judge import (
    CRITERIA,
    JUDGE_LABEL,
    JUDGE_PROMPT_VERSION,
    JudgeInput,
    LlmJudge,
    calibrate,
    make_input,
    parse_verdict,
    render_input,
)
from dataworker.eval.runner import run_eval, summarize
from dataworker.eval.solvers import DirectAnswer, SolverOutput
from dataworker.eval.tasks import load_tasks
from tests.eval.test_runner import ScriptedSolver, StubConnector
from tests.llm.conftest import ScriptedChatModel

TASK = next(t for t in load_tasks() if t.id == "t01_delivered_order_count")


def verdict_json(**over: Any) -> str:
    body: dict[str, Any] = dict.fromkeys(CRITERIA, True) | {"rationale": "fine"}
    return json.dumps(body | over)


def judge_with(*script: Any) -> tuple[LlmJudge, ScriptedChatModel]:
    model = ScriptedChatModel(script=list(script), calls=[])
    return LlmJudge(model), model


INP = make_input("How many?", "There are 5.", "| n |\n|---|\n| 5 |")


def test_parses_bare_and_fenced_json() -> None:
    assert parse_verdict(verdict_json())[0] is not None
    v, errs = parse_verdict("```json\n" + verdict_json(caveats_stated=False) + "\n```")
    assert v is not None and not errs and v.score == pytest.approx(0.75) and not v.good


@pytest.mark.parametrize(
    "text",
    [
        "looks good to me",
        "[1, 2]",
        json.dumps({"answers_question": True}),  # missing criteria
        verdict_json(answers_question="yes"),  # strict: a string is not a bool
        verdict_json(extra_field=1),  # extra keys forbidden
    ],
)
def test_strict_parsing_rejects(text: str) -> None:
    v, errs = parse_verdict(text)
    assert v is None and errs


def test_ok_first_try() -> None:
    judge, model = judge_with(verdict_json())
    res = judge.judge(INP)
    assert (
        res.status == "ok"
        and res.good is True
        and res.score == pytest.approx(1.0)
        and not res.repaired
    )
    assert res.label == JUDGE_LABEL and res.prompt_version == JUDGE_PROMPT_VERSION
    assert (res.input_tokens, res.output_tokens) == (10, 5) and len(model.calls) == 1


def test_one_repair_attempt_then_ok() -> None:
    judge, model = judge_with("not json", verdict_json(no_unsupported_claims=False))
    res = judge.judge(INP)
    assert res.status == "ok" and res.repaired and res.good is False
    assert (res.input_tokens, res.output_tokens) == (20, 10) and len(model.calls) == 2


def test_invalid_after_repair_and_llm_errors_do_not_raise() -> None:
    judge, model = judge_with("nope", "still nope", verdict_json())
    res = judge.judge(INP)
    assert res.status == "invalid" and res.verdict is None and res.good is None
    assert len(model.calls) == 2  # exactly one repair, never more
    judge, _ = judge_with(RuntimeError("down"))
    assert judge.judge(INP).status == "error"


def test_prompt_contains_only_question_report_and_evidence() -> None:
    seen: list[str] = []

    class Spy(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
            seen.extend(str(m.content) for m in messages)
            return super()._generate(messages, stop, run_manager, **kwargs)

    LlmJudge(Spy(script=[verdict_json()], calls=[])).judge(INP)
    prompt = "\n".join(seen)
    assert "QUESTION:\nHow many?" in prompt and "REPORT:\nThere are 5." in prompt
    assert "EVIDENCE:" in prompt
    # nothing from the gold task can reach it: the input type has exactly three fields
    assert set(JudgeInput.model_fields) == {"question", "report", "evidence"}
    with pytest.raises(ValidationError):
        JudgeInput(question="q", report="r", evidence="e", reference_sql="SELECT 1")  # type: ignore[call-arg]
    assert "reference" not in render_input(INP).lower()


def test_calibration_agreement_and_kappa() -> None:
    judge, _ = judge_with(verdict_json(), verdict_json(), verdict_json(answers_question=False))
    good = judge.judge(INP).model_dump()
    bad = judge.judge(INP)
    bad2 = judge.judge(INP).model_dump()
    assert bad.good is True and bad2["good"] is False
    cal = calibrate([(True, good), (False, bad), (False, bad2), (True, None)])
    assert cal["n"] == 3 and cal["skipped_without_judge"] == 1
    assert cal["agreement"] == pytest.approx(2 / 3, abs=1e-4)
    assert cal["confusion"]["judge_good_but_incorrect"] == 1
    assert cal["label"] == JUDGE_LABEL
    assert calibrate([])["agreement"] is None and calibrate([])["n"] == 0


def _outputs() -> list[SolverOutput]:
    return [
        SolverOutput(
            answer=DirectAnswer(["n"], [[1]]), report="# R\nThere is 1.", evidence="| n |"
        ),
        SolverOutput(
            answer=DirectAnswer(["n"], [[96478]]), report="# R\n96478 orders.", evidence="| n |"
        ),
    ]


def test_judge_never_changes_correctness_and_is_off_by_default() -> None:
    off = run_eval([TASK], ScriptedSolver(_outputs()), StubConnector({}), runs=2)
    assert all(r.judge is None for r in off)
    # a judge that loves every report must not turn the wrong answer into a pass
    judge, _ = judge_with(verdict_json(), verdict_json())
    on = run_eval([TASK], ScriptedSolver(_outputs()), StubConnector({}), runs=2, judge=judge)
    assert [r.correct for r in on] == [r.correct for r in off] == [False, True]
    assert all(r.judge and r.judge["status"] == "ok" for r in on)
    s_on = summarize(on, [TASK], {})
    s_off = summarize(off, [TASK], {})
    assert s_on["execution_accuracy"] == pytest.approx(0.5)
    assert s_off["execution_accuracy"] == pytest.approx(0.5)
    assert "judge" not in s_off and s_on["judge"]["label"] == JUDGE_LABEL
    assert s_on["judge"]["calibration_vs_execution_accuracy"]["agreement"] == pytest.approx(0.5)


def test_judge_failure_is_recorded_not_raised() -> None:
    class Boom:
        def judge(self, inp: JudgeInput) -> Any:
            raise RuntimeError("kaput")

    out = SolverOutput(answer=DirectAnswer(["n"], [[96478]]), report="r", evidence="e")
    rec = run_eval([TASK], ScriptedSolver([out]), StubConnector({}), runs=1, judge=Boom())  # type: ignore[arg-type]
    assert rec[0].correct and rec[0].judge and rec[0].judge["status"] == "error"
