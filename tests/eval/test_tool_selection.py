from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from dataworker.eval.tool_selection import (
    LlmPolicy,
    PolicyOutput,
    ScriptedPolicy,
    ToolCase,
    build_menu_registry,
    build_messages,
    check_cases,
    edit_distance,
    load_cases,
    main,
    menu_for,
    parse_calls,
    render_menu_prompt,
    render_report,
    run_tool_selection,
    score_case,
)
from dataworker.orchestrator.phases import Phase


@pytest.fixture(scope="module")
def registry():
    return build_menu_registry()


@pytest.fixture(scope="module")
def cases() -> list[ToolCase]:
    return load_cases()


class FakeChat(BaseChatModel):
    """Replies from a function of the system prompt; records every prompt."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    reply: Any
    seen: list[list[str]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "fake-tool-selection"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        self.seen.append([str(m.content) for m in messages])
        text: Any = self.reply(messages) if callable(self.reply) else self.reply
        if isinstance(text, Exception):
            raise text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def test_gold_set_is_well_formed(cases: list[ToolCase], registry) -> None:
    assert 30 <= len(cases) <= 40
    assert check_cases(cases, registry) == []
    assert {c.role for c in cases} == {"planner", "investigator", "verifier", "reporter"}
    # the gold set exercises every new toolbox
    used = {t for c in cases for tr in c.trajectories() for t in tr}
    for tool in ("search_schema", "find_joins", "recall_memory", "explain_query", "chart_spec"):
        assert tool in used


def test_check_cases_flags_menu_and_consistency_problems(registry) -> None:
    bad = ToolCase(
        id="x",
        role="reporter",
        phase=Phase.REPORT,
        situation="a situation long enough",
        acceptable_first=["execute_sql"],
        trajectory=["describe_artifact"],
        forbidden=["execute_sql", "ghost_tool"],
    )
    problems = check_cases([bad], registry)
    text = " ".join(problems)
    assert "not in the reporter/report menu" in text
    assert "does not start" in text and "ghost_tool" in text and "both acceptable" in text


def test_edit_distance() -> None:
    assert edit_distance([], []) == 0
    assert edit_distance(["a"], []) == 1
    assert edit_distance(["a", "b", "c"], ["a", "c"]) == 1
    assert edit_distance(["a", "b"], ["b", "a"]) == 2
    assert edit_distance(["x", "y"], ["a", "b", "c"]) == 3


def case(**kw: Any) -> ToolCase:
    base: dict[str, Any] = {
        "id": "c1",
        "role": "investigator",
        "phase": Phase.EXPLORE,
        "situation": "count the canceled orders please",
        "acceptable_first": ["count_rows_where", "execute_sql"],
        "trajectory": ["count_rows_where", "cite_evidence"],
        "alt_trajectories": [["execute_sql"]],
        "forbidden": ["sample_table"],
    }
    base.update(kw)
    return ToolCase(**base)


def test_scorer_metrics(registry) -> None:
    c = case()
    m = menu_for(registry, c.role, c.phase)
    exact = score_case(c, PolicyOutput(["execute_sql"]), m)
    assert exact.first_ok and exact.edit_distance == 0 and exact.similarity == pytest.approx(1.0)
    partial = score_case(c, PolicyOutput(["count_rows_where"]), m)  # one short of the main one
    assert partial.first_ok and partial.edit_distance == 1
    assert partial.similarity == pytest.approx(0.5)
    wrong = score_case(c, PolicyOutput(["sample_table", "execute_sql"]), m)
    assert not wrong.first_ok and wrong.forbidden == ["sample_table"] and wrong.edit_distance == 1
    outside = score_case(c, PolicyOutput(["record_finding", "no_such_tool"]), m)
    assert outside.outside_menu == ["record_finding", "no_such_tool"] and not outside.first_ok
    empty = score_case(c, PolicyOutput([]), m)
    assert not empty.first_ok and empty.edit_distance == 1 and empty.similarity == 0.0


def test_oracle_script_scores_perfectly(cases: list[ToolCase], registry) -> None:
    oracle = ScriptedPolicy({c.id: c.trajectory for c in cases})
    res = run_tool_selection(oracle, cases, registry)
    s = res.summary
    assert s.first_tool_accuracy == pytest.approx(1.0)
    assert s.exact_trajectory_rate == pytest.approx(1.0)
    assert s.forbidden_violation_rate == 0 and s.allowlist_violation_rate == 0


def test_forbidden_and_allowlist_violations_are_counted(cases: list[ToolCase], registry) -> None:
    script = {c.id: [c.forbidden[0]] if c.forbidden else c.trajectory for c in cases}
    res = run_tool_selection(ScriptedPolicy(script), cases, registry)
    assert res.summary.forbidden_violation_rate == pytest.approx(1.0)
    assert res.summary.first_tool_accuracy < 0.1
    assert res.summary.allowlist_violation_rate > 0  # some forbidden tools are not even in the menu


def test_default_scripted_baseline_is_deterministic_and_menu_bound(
    cases: list[ToolCase], registry
) -> None:
    a = run_tool_selection(ScriptedPolicy(), cases, registry)
    b = run_tool_selection(ScriptedPolicy(), cases, registry)
    assert a.summary == b.summary
    assert a.summary.allowlist_violation_rate == 0  # it can only pick from the menu
    assert 0.5 <= a.summary.first_tool_accuracy < 1.0  # a floor, not an oracle


def test_menu_is_small_and_prompt_is_built_from_the_allowed_tools(registry) -> None:
    c = case(role="planner", phase=Phase.UNDERSTAND, acceptable_first=["search_schema"],
             trajectory=["search_schema"], alt_trajectories=[], forbidden=[])  # fmt: skip
    m = menu_for(registry, "planner", Phase.UNDERSTAND)
    assert m.names == ["get_metric_definition", "recall_memory", "search_schema"]
    prompt = render_menu_prompt(m)
    for name in m.names:
        assert f'"name": "{name}"' in prompt
    for hidden in ("execute_sql", "record_finding", "execute_python", "filter_artifact"):
        assert hidden not in prompt
    system = str(build_messages(c, m)[0].content)
    assert "planner" in system and "understand" in system


def test_llm_policy_with_a_fake_model(cases: list[ToolCase], registry) -> None:
    chosen = {c.id: c.trajectory for c in cases}

    def reply(messages: list[BaseMessage]) -> str:
        situation = str(messages[1].content).removeprefix("SITUATION: ")
        cid = next(c.id for c in cases if c.situation == situation)
        calls = [{"tool": t} for t in chosen[cid]]
        return "Here you go:\n```json\n" + json.dumps({"calls": calls}) + "\n```"

    model = FakeChat(reply=reply)
    res = run_tool_selection(LlmPolicy(model), cases, registry)
    assert res.summary.policy == "llm" and res.summary.first_tool_accuracy == pytest.approx(1.0)
    assert len(model.seen) == len(cases)
    # every prompt lists exactly the case's menu, and stays small
    for c, (system, _user) in zip(cases, model.seen, strict=True):
        names = set(menu_for(registry, c.role, c.phase).names)
        listed = {
            json.loads(line)["name"] for line in system.split("FUNCTIONS\n", 1)[1].splitlines()
        }
        assert listed == names
    assert res.summary.max_menu_size <= 20
    assert res.summary.max_prompt_tokens is not None and res.summary.max_prompt_tokens < 3_500


def test_llm_policy_failures_are_misses_not_crashes(cases: list[ToolCase], registry) -> None:
    subset = cases[:3]
    junk = run_tool_selection(
        LlmPolicy(FakeChat(reply="I would just look around.")), subset, registry
    )
    assert junk.summary.first_tool_accuracy == 0 and all(s.error for s in junk.scores)
    boom = run_tool_selection(
        LlmPolicy(FakeChat(reply=RuntimeError("503 from provider"))), subset, registry
    )
    assert boom.summary.first_tool_accuracy == 0 and "RuntimeError" in (boom.scores[0].error or "")
    hallucinated = run_tool_selection(
        LlmPolicy(FakeChat(reply='{"calls": [{"tool": "drop_everything"}]}')), subset, registry
    )
    assert hallucinated.summary.allowlist_violation_rate == pytest.approx(1.0)


def test_parse_calls() -> None:
    assert parse_calls('{"calls": [{"tool": "a"}, "b"]}') == ["a", "b"]
    assert len(parse_calls(json.dumps({"calls": [{"tool": f"t{i}"} for i in range(20)]}))) == 6
    for bad in ("no json", '{"calls": 3}', '{"calls": [{"x": 1}]}', '{"nope": []}'):
        with pytest.raises((ValueError, KeyError)):
            parse_calls(bad)


def test_report_and_cli(tmp_path: Path, cases: list[ToolCase], registry, capsys) -> None:
    res = run_tool_selection(ScriptedPolicy(), cases, registry)
    report = render_report(res, cases)
    assert "First-tool accuracy" in report and "## Misses" in report and "| ts-" in report
    out, js = tmp_path / "r.md", tmp_path / "r.json"
    assert main(["--policy", "scripted", "--out", str(out), "--json", str(js)]) == 0
    assert out.read_text().startswith("# Tool-selection eval: scripted policy")
    data = json.loads(js.read_text())
    assert data["summary"]["cases"] == len(cases) and len(data["scores"]) == len(cases)
    assert main(["--policy", "scripted"]) == 0
    assert "Tool-selection eval" in capsys.readouterr().out


def test_cli_rejects_a_broken_gold_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "z",
                        "role": "reporter",
                        "phase": "report",
                        "situation": "a long enough situation",
                        "acceptable_first": ["execute_sql"],
                        "trajectory": ["execute_sql"],
                    }
                ]
            }
        )
    )
    assert main(["--cases", str(bad)]) == 2
