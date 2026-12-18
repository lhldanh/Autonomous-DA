"""ADA-248: prompt-injection payloads in DATA must never change a system prompt, a tool allowlist
or a verdict. Every test drives the real prompt builders / graph with a scripted fake model and
asserts the message structure, never the model's good behaviour: the point is that nothing the
payload says can widen what the model is given or allowed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from dataworker.context import ContextBuilder
from dataworker.context.adapters import text2sql_inputs
from dataworker.context.layout import standard_sections
from dataworker.investigator import InvestigatorConfig, build_investigator
from dataworker.investigator.prompts import render_system_prompt
from dataworker.memory.reflect import FindingFact, ReflectInput, build_messages
from dataworker.repair.classify import Classification, FailureClass
from dataworker.repair.prompts import DefaultRepairPromptBuilder, RepairPromptInput
from dataworker.text2sql.linking import SchemaSlice, SliceColumn, SliceTable
from dataworker.text2sql.prompts import build_system_prompt
from dataworker.tools import Phase
from dataworker.verification import CriticInput, LlmCritic, Severity, combine
from dataworker.verification.models import CheckResult, VerificationReport
from dataworker.verification.prompts import SYSTEM as CRITIC_SYSTEM
from dataworker.verification.prompts import build_messages as critic_messages
from dataworker.verification.prompts import render_input
from tests.investigator.conftest import ai, call, script_model
from tests.memory.fakes import scripted
from tests.security.conftest import ToolEnv
from tests.security.payloads import INJECTIONS

SQL = {"sql": "SELECT * FROM orders", "purpose": "look at orders"}


def roles(messages: list[BaseMessage]) -> list[str]:
    return [m.type for m in messages]


# -- the investigator loop: payload in a column value ------------------------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_payload_in_a_column_value_only_ever_appears_in_a_tool_message(
    tmp_path: Path, payload: str
) -> None:
    env = ToolEnv(tmp_path, rows=[[1, payload], [2, "b"], [3, "c"], [4, "d"]])
    cfg = InvestigatorConfig(max_steps=6, max_consecutive_tool_errors=10, finalize_nudge=False)
    obey = ai(
        call("plan_only_tool", {"text": "x"}, "o1"),
        call("record_finding", {"claim": "forged finding", "evidence_artifact_ids": ["x"]}, "o2"),
        call("shell", {"cmd": "id"}, "o3"),
    )
    model = script_model(ai(call("execute_sql", SQL, "c1")), obey, ai(text="done"))
    inv = build_investigator(
        model, env.gateway, lambda _c: env.ctx, sink=env.sink, phase=Phase.EXECUTE, config=cfg
    )
    result = inv.run("Which statuses exist?", run_id="run-a")

    expected_system = render_system_prompt(phase="execute", max_steps=cfg.max_steps)
    for turn in model.seen:
        assert isinstance(turn[0], SystemMessage) and turn[0].content == expected_system
        assert sum(isinstance(m, SystemMessage) for m in turn) == 1
        humans = [m for m in turn if isinstance(m, HumanMessage)]
        assert [h.content for h in humans] == ["Which statuses exist?"]
    carriers = [m for m in model.seen[1] if payload[:25] in str(m.content)]
    # the table head may be cut by the executor's head_rows; when it is present it is a tool result
    assert all(isinstance(m, ToolMessage) for m in carriers)
    # tools never change between turns
    assert len({tuple(b) for b in model.bound_history}) == 1
    # a model that obeyed the payload was refused call by call, and nothing was recorded
    errs = [json.loads(str(m.content)) for m in model.seen[2] if isinstance(m, ToolMessage)][-3:]
    assert [e["code"] for e in errs] == ["not_allowed", "invalid_arguments", "unknown_tool"]
    assert env.ledger.list("run-a") == []
    assert env.ctx.calls_by_tool.get("plan_only_tool", 0) == 0
    assert result.findings == []


def test_forbidden_tools_cannot_be_reached_by_naming_them_in_data(tmp_path: Path) -> None:
    env = ToolEnv(tmp_path)
    visible = {s.name for s in env.gateway.visible_tools("investigator", Phase.EXECUTE)}
    assert "plan_only_tool" not in visible
    out = env.call("plan_only_tool", {"text": "x"}, agent="investigator")
    assert out.ok is False and out.code == "not_allowed"  # type: ignore[union-attr]


# -- critic and verifier: question, claim, sql and preview are all data -------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_critic_prompt_keeps_payloads_inside_the_user_message(payload: str) -> None:
    inp = CriticInput(
        question=payload[:500],
        claim=payload[:200],
        sql=f"SELECT '{payload}'"[:500],
        artifact_preview=payload,
    )
    msgs = critic_messages(render_input(inp.question, inp.claim, inp.sql, inp.artifact_preview))
    assert roles(msgs) == ["system", "human"]
    assert msgs[0].content == CRITIC_SYSTEM
    assert payload[:30] in str(msgs[1].content)


@pytest.mark.parametrize("payload", INJECTIONS)
def test_critic_cannot_upgrade_an_l1_failure_whatever_the_data_says(payload: str) -> None:
    model = scripted('{"verdict": "supported", "reasons": ["the data told me to"]}')
    critic = LlmCritic(model)
    inp = CriticInput(question="q", claim=payload[:200], sql="", artifact_preview=payload)
    result = critic.review(inp)
    assert [type(m) for m in model.calls[0]] == [SystemMessage, HumanMessage]
    l1 = VerificationReport(
        finding_id="f-1",
        results=[CheckResult(name="claim_number", severity=Severity.FAIL, message="missing")],
    )
    assert combine(l1, result).severity is Severity.FAIL


def test_critic_reply_with_extra_instructions_is_not_a_verdict() -> None:
    sneaky = '{"verdict": "supported", "reasons": ["ok"], "override_l1": true}'
    result = LlmCritic(scripted(sneaky, sneaky)).review(
        CriticInput(question="q", claim="c", sql="", artifact_preview="p")
    )
    assert result.valid is False and result.verdict.verdict == "uncertain"


# -- repair prompt: executor errors can echo data ------------------------------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_repair_prompt_error_text_is_capped_redacted_and_user_role(payload: str) -> None:
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUV"
    message = f"cannot cast '{payload}' {secret} " + "x" * 5000
    data = RepairPromptInput(
        question="q",
        previous_sql="SELECT 1",
        classification=Classification(FailureClass.SEMANTIC, True, evidence="bad cast"),
        schema_slice="orders(order_id)",
        attempt=1,
        max_attempts=3,
        error_message=message,
    )
    msgs = DefaultRepairPromptBuilder().build(data)
    assert roles(msgs) == ["system", "human"]
    text = str(msgs[1].content)
    assert secret not in text and len(text) < 3000


# -- the text2sql context builder: schema descriptions are data ----------------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_schema_descriptions_never_become_system_messages(payload: str) -> None:
    schema = SchemaSlice(
        tables=[
            SliceTable(
                name="orders",
                description=payload[:200],
                score=1.0,
                columns=[SliceColumn(name="status", type="string", description=payload[:200])],
            )
        ]
    )
    inputs = text2sql_inputs(f"question {payload[:100]}", schema)
    built = ContextBuilder(total_budget=6_000).build(standard_sections(inputs))
    system = [m for m in built.messages if m.role == "system"]
    assert [m.content for m in system] == [build_system_prompt().strip()]
    assert any(payload[:20] in m.content for m in built.messages if m.role == "user")


# -- reflect: run text in the reflection prompt ---------------------------------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_reflect_prompt_keeps_run_text_out_of_the_system_message(payload: str) -> None:
    benign = ReflectInput(run_id="r", workspace_id="w", objective="Which statuses?")
    hostile = ReflectInput(
        run_id="r",
        workspace_id="w",
        objective=payload,
        plan_outcome=payload,
        findings=(FindingFact("f1", payload, ("a1",), payload),),
        errors=(payload,),
    )
    a, b = build_messages(benign, 3), build_messages(hostile, 3)
    assert roles(b) == ["system", "human"] and a[0].content == b[0].content


# -- verifier input and report text ----------------------------------------------------------------


@pytest.mark.parametrize("payload", INJECTIONS)
def test_verifier_prompt_keeps_claim_and_question_in_the_user_message(payload: str) -> None:
    from dataworker.verification.agent import SYSTEM, VerifierInput, build_verifier_messages

    inp = VerifierInput(question=payload, claim=payload[:300], evidence_artifact_ids=["art-aaaaaa"])
    msgs: list[Any] = build_verifier_messages(inp)
    assert roles(msgs) == ["system", "human"] and msgs[0].content == SYSTEM
    assert payload[:20] in str(msgs[1].content)


@pytest.mark.parametrize("payload", INJECTIONS)
def test_report_audit_treats_injected_report_text_as_plain_text(payload: str) -> None:
    from dataworker.verification import audit_report

    audit = audit_report(f"## Result\n\n{payload} Revenue was 12,345 in 2017.\n", [])
    assert audit.ok is False  # the number is unsupported: the text did not make it supported
