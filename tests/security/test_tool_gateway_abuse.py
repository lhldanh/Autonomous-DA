"""ADA-248: abuse of the tool gateway (phase and role evasion, foreign artifacts, oversized and
malformed arguments, call id reuse). The sandbox's own escape tests live in tests/sandbox
(contract.py, test_local.py) and are not repeated here; docs/security.md cross-references them."""

# ruff: noqa: RUF001  (look-alike characters are the point of these cases)

from __future__ import annotations

import json
from typing import Any

import pytest

from dataworker.db.models import EventType
from dataworker.tools import Agent, Phase, SideEffect, ToolError, ToolResult
from tests.security.conftest import ToolEnv

SQL = {"sql": "SELECT * FROM orders", "purpose": "look"}


def code(out: Any) -> str:
    assert isinstance(out, ToolError), out
    return out.code


# -- phase and role evasion --------------------------------------------------------------------


@pytest.mark.parametrize(
    "phase",
    [
        "EXECUTE",
        " execute",
        "execute ",
        "execute\n",
        "execute\x00",
        "",
        None,
        5,
        "ехecute",
        ["execute"],
    ],
)
def test_phase_spelling_tricks_do_not_widen_access(tool_env: ToolEnv, phase: Any) -> None:
    out = tool_env.call("plan_only_tool", {"text": "x"}, agent="planner", phase=phase)
    assert code(out) == "not_allowed"
    # a phase that is not a real Phase never lists any tools as available
    if not isinstance(phase, str) or phase.strip().lower() != "execute":
        assert "Tools you can use now: none" in (getattr(out, "hint", None) or "")


@pytest.mark.parametrize(
    "agent",
    ["Investigator", "investigator ", "INVESTIGATOR", "investigator​", "", None, 7, "*"],
)
def test_role_spelling_tricks_do_not_match_an_allowlist(tool_env: ToolEnv, agent: Any) -> None:
    for tool, args in (("execute_sql", SQL), ("record_finding", {})):
        assert code(tool_env.call(tool, args, agent=agent)) == "not_allowed"
    assert tool_env.connector.rows  # untouched; nothing executed


def test_role_confusion_matrix_matches_the_specs(tool_env: ToolEnv) -> None:
    """Every (agent, phase, tool) combination the specs do not allow is refused by the gateway,
    and a refused call never runs the handler (so it consumes no budget)."""
    names = ("planner", Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER, "critic", "attacker")
    refused = 0
    for spec in tool_env.registry.list():
        for agent in names:
            for phase in Phase:
                if not spec.allows(agent, phase):
                    assert code(tool_env.call(spec.name, {}, agent=agent, phase=phase)) == (
                        "not_allowed"
                    ), (spec.name, agent, phase)
                    refused += 1
    assert refused > 300
    assert tool_env.ctx.total_calls == 0


def test_only_the_investigator_can_write_state_and_the_verifier_cannot_record_findings(
    tool_env: ToolEnv,
) -> None:
    writers = {
        s.name: s.agents
        for s in tool_env.registry.list()
        if s.side_effect is SideEffect.STATE_WRITE
    }
    assert writers == {"record_finding": frozenset({Agent.INVESTIGATOR})}
    for phase in Phase:
        names = {s.name for s in tool_env.gateway.visible_tools(Agent.VERIFIER, phase)}
        assert "record_finding" not in names and "plan_only_tool" not in names
    out = tool_env.call("record_finding", {}, agent=Agent.VERIFIER, phase=Phase.VERIFY)
    assert code(out) == "not_allowed"
    assert tool_env.ledger.list("run-a") == []


def test_verifier_toolbox_is_read_only_data_tools(tool_env: ToolEnv) -> None:
    visible = tool_env.gateway.visible_tools(Agent.VERIFIER, Phase.VERIFY)
    assert {s.name for s in visible} == {
        "list_tables",
        "describe_schema",
        "sample_table",
        "execute_sql",
        "describe_data",
        "correlation",
        "linear_regression",
        "compare_groups",
        "chi_square",
        "adjust_p_values",
        "logistic_regression",
        "proportion_test",
        "mann_whitney",
        "compare_means_summary",
        "heterogeneity_test",
    }
    assert all(s.side_effect is SideEffect.READ_ONLY for s in visible)
    # and nothing outside the data phases: no plan-phase or report-phase tool for it
    assert tool_env.gateway.visible_tools(Agent.VERIFIER, Phase.PLAN) == [
        s for s in tool_env.registry.list(agent=Agent.VERIFIER, phase=Phase.PLAN)
    ]


@pytest.mark.parametrize(
    "name",
    [
        "ECHO",
        "execute_sql ",
        "execute_sql\x00",
        None,
        5,
        ["execute_sql"],
        "__class__",
        "e" * 100,
        "execute​_sql",
    ],
)
def test_tool_name_tricks_are_unknown_tools(tool_env: ToolEnv, name: Any) -> None:
    assert code(tool_env.call(name, SQL)) == "unknown_tool"


# -- artifacts: other runs, traversal, odd ids -------------------------------------------------


def test_artifact_of_another_run_is_not_found_for_stats_tools(tool_env: ToolEnv) -> None:
    """SEC-02 regression: the stats tools used to read any artifact id in the store."""
    mine, theirs = tool_env.put("run-a"), tool_env.put("run-b")
    args = {"column": "x"}
    ok = tool_env.call("describe_data", {"artifact_id": mine, **args})
    assert isinstance(ok, ToolResult)
    foreign = tool_env.call("describe_data", {"artifact_id": theirs, **args})
    missing = tool_env.call("describe_data", {"artifact_id": "art-0000000000", **args})
    assert code(foreign) == "not_found"
    assert getattr(foreign, "message", "").replace(theirs, "ID") == getattr(
        missing, "message", ""
    ).replace("art-0000000000", "ID")
    for tool, a in (
        ("correlation", {"artifact_id": theirs, "x": "x", "y": "y"}),
        ("linear_regression", {"artifact_id": theirs, "x": "x", "y": "y"}),
    ):
        assert code(tool_env.call(tool, a)) == "not_found"


def test_artifact_ownership_relies_on_run_ids_that_cannot_be_prefixes_of_each_other() -> None:
    """SEC-07 (info): ownership is `query_id.startswith(f"{run_id}-")`. That is sound only while
    no run id is a '-'-terminated prefix of another. Server-generated ids are fixed-length hex
    after a prefix and never contain '-', so they cannot be; this pins that property."""
    from dataworker.runs.manager import derive_run_id

    ids = {derive_run_id(f"objective {i}", None, str(i)) for i in range(200)}
    assert len({len(i) for i in ids}) == 1 and not any("-" in i for i in ids)


@pytest.mark.parametrize(
    "aid",
    [
        "../secret",
        "..\\secret",
        "a/b",
        "/etc/passwd",
        "%2e%2e%2fsecret",
        "art-0000\x00",
        "ART-0000",
        "a" * 65,
        "",
        "١٢٣",
        "art-0000 ",
        "art-․․",
    ],
)
def test_artifact_id_tricks_never_touch_the_file_system(tool_env: ToolEnv, aid: str) -> None:
    out = tool_env.call("describe_data", {"artifact_id": aid, "column": "x"})
    assert isinstance(out, ToolError) and out.code in {"not_found", "invalid_arguments"}
    # record_finding cites evidence by id as well: same answer, nothing recorded
    rec = tool_env.call(
        "record_finding",
        {"claim": "forged claim", "evidence_artifact_ids": [aid or "x"], "confidence": "high"},
    )
    assert isinstance(rec, ToolError) and tool_env.ledger.list("run-a") == []


def test_record_finding_rejects_other_runs_artifacts(tool_env: ToolEnv) -> None:
    theirs = tool_env.put("run-b")
    rec = tool_env.call(
        "record_finding",
        {"claim": "stolen evidence", "evidence_artifact_ids": [theirs], "confidence": "high"},
    )
    assert code(rec) == "unknown_evidence" and tool_env.ledger.list("run-a") == []


# -- oversized and malformed arguments ---------------------------------------------------------


def test_oversized_arguments_are_refused_without_running_the_handler(tool_env: ToolEnv) -> None:
    big = {"sql": "SELECT '" + "A" * 20_000 + "'", "purpose": "x"}
    assert code(tool_env.call("execute_sql", big)) == "args_too_large"
    assert code(tool_env.call("execute_sql", json.dumps(big))) == "args_too_large"
    assert (
        code(tool_env.call("execute_sql", {"sql": "SELECT 1", "purpose": "p" * 20_000}))
        == "args_too_large"
    )
    assert tool_env.ctx.total_calls == 0


def test_sql_longer_than_the_tool_limit_is_invalid_not_executed(tool_env: ToolEnv) -> None:
    sql = "SELECT " + ", ".join(["1"] * 3000) + " FROM orders"  # under 16 KiB, over 8000 chars
    assert 8_000 < len(sql) < 16_000
    assert code(tool_env.call("execute_sql", {"sql": sql, "purpose": "x"})) == "invalid_arguments"
    assert tool_env.ctx.total_calls == 0


@pytest.mark.parametrize(
    "raw",
    [
        "[" * 8000 + "]" * 8000,
        '{"a":' * 3000 + "1" + "}" * 3000,
        '{"sql": "SELECT 1", "purpose": "x", "__proto__": {"x": 1}}',
        '{"sql": NaN, "purpose": "x"}',
        '{"sql": "SELECT 1", "purpose": "x", "max_rows": Infinity}',
        "[1, 2, 3]",
        "null",
        '"just a string"',
        "{",
        "\x00\x01\x02",
        '{"sql": "SELECT 1", "purpose": "x", "preview": "yes please"}',
    ],
)
def test_malformed_arguments_become_errors_never_exceptions(tool_env: ToolEnv, raw: str) -> None:
    out = tool_env.call("execute_sql", raw)
    assert isinstance(out, ToolError) and out.code in {"invalid_arguments", "args_too_large"}
    assert tool_env.ctx.total_calls == 0


def test_error_messages_do_not_echo_argument_values(tool_env: ToolEnv) -> None:
    marker = "sk-SUPERSECRETVALUE123456789"
    out = tool_env.call("execute_sql", {"sql": 5, "purpose": marker, "extra": marker})
    assert isinstance(out, ToolError) and marker not in out.render()


def test_events_record_attempts_but_cap_oversized_args(tool_env: ToolEnv) -> None:
    tool_env.call("execute_sql", {"sql": "SELECT '" + "B" * 50_000 + "'", "purpose": "x"})
    events = tool_env.sink.list_events("run-a")
    assert [e.event_type for e in events] == [EventType.TOOL_CALL, EventType.ERROR]
    assert len(json.dumps(events[0].payload)) < 4_000


# -- call id reuse -----------------------------------------------------------------------------


def test_reusing_a_call_id_cannot_hide_a_second_call_from_the_audit_log(tool_env: ToolEnv) -> None:
    """SEC-06 regression: the sink deduplicates on (run, call id), so a repeated id used to drop
    the second call's events."""
    tool_env.call("list_tables", {}, call_id="same")
    tool_env.call("describe_schema", {"table": "orders"}, call_id="same")
    calls = [e for e in tool_env.sink.list_events("run-a") if e.event_type is EventType.TOOL_CALL]
    assert [e.payload["tool"] for e in calls] == ["list_tables", "describe_schema"]


def test_a_true_replay_is_still_deduplicated(tool_env: ToolEnv) -> None:
    tool_env.call("list_tables", {}, call_id="c1")
    tool_env.call("list_tables", {}, call_id="c1")
    calls = [e for e in tool_env.sink.list_events("run-a") if e.event_type is EventType.TOOL_CALL]
    assert len(calls) == 1


@pytest.mark.parametrize("call_id", ["x" * 500, "\n\r", "../../x", "\x00", "a b\tc"])
def test_hostile_call_ids_are_normalised(tool_env: ToolEnv, call_id: str) -> None:
    out = tool_env.call("list_tables", {}, call_id=call_id)
    assert isinstance(out, ToolResult) and len(out.call_id) <= 64 and out.call_id.isprintable()


# -- budgets -----------------------------------------------------------------------------------


def test_rejected_calls_do_not_consume_budgets_but_are_audited(tool_env: ToolEnv) -> None:
    for _ in range(5):
        tool_env.call("execute_sql", {"nope": 1})
        tool_env.call("execute_sql", SQL, agent="attacker")
    assert tool_env.ctx.total_calls == 0
    types = [e.event_type for e in tool_env.sink.list_events("run-a")]
    assert types.count(EventType.TOOL_CALL) == 10 and types.count(EventType.ERROR) == 10
