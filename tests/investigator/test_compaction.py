from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from dataworker.investigator import compact_messages, estimate_tokens
from dataworker.investigator.compaction import digest_tool_message


def _tool(i: int, rows: int = 7) -> ToolMessage:
    body = {
        "ok": True,
        "tool": "execute_sql",
        "call_id": f"c{i}",
        "data": {"summary": {"row_count": rows}, "head": [["x" * 50]] * 5},
        "artifact_ids": [f"art-{i}"],
    }
    return ToolMessage(
        content=json.dumps(body), tool_call_id=f"c{i}", name="execute_sql", id=f"t{i}"
    )


def _convo(n: int) -> list[BaseMessage]:
    out: list[BaseMessage] = [HumanMessage("task", id="h")]
    for i in range(n):
        out.append(
            AIMessage(
                "",
                id=f"a{i}",
                tool_calls=[
                    {"name": "execute_sql", "args": {}, "id": f"c{i}", "type": "tool_call"}
                ],
            )
        )
        out.append(_tool(i))
    return out


def test_estimate_is_chars_over_four() -> None:
    assert estimate_tokens([HumanMessage("x" * 400)]) == 100


def test_under_budget_is_untouched() -> None:
    msgs = _convo(3)
    assert compact_messages(msgs, budget_tokens=10_000, keep_last=2) == msgs


def test_keeps_last_k_messages_and_digests_older_tool_results() -> None:
    msgs = _convo(5)  # 11 messages
    out = compact_messages(msgs, budget_tokens=1, keep_last=4)
    assert len(out) == len(msgs)
    assert out[-4:] == msgs[-4:]  # last K verbatim
    older = [m for m in out[:-4] if isinstance(m, ToolMessage)]
    assert len(older) == 3
    for m in older:
        text = str(m.content)
        assert text.startswith("[digest] execute_sql ok") and "\n" not in text
        assert "rows=7" in text and "artifact=art-" in text and "xxxx" not in text
    # structure intact: ids and tool_call_ids unchanged, non-tool messages are the same objects
    assert [m.id for m in out] == [m.id for m in msgs]
    assert [getattr(m, "tool_call_id", None) for m in out] == [
        getattr(m, "tool_call_id", None) for m in msgs
    ]
    assert out[0] is msgs[0] and out[1] is msgs[1]


def test_digests_oldest_first_only_until_it_fits() -> None:
    msgs = _convo(5)
    first_tool = msgs[2]
    assert isinstance(first_tool, ToolMessage)
    saved = estimate_tokens([first_tool]) - len(digest_tool_message(first_tool)) // 4
    out = compact_messages(msgs, budget_tokens=estimate_tokens(msgs) - saved, keep_last=2)
    digested = [str(m.content).startswith("[digest]") for m in out if isinstance(m, ToolMessage)]
    assert digested == [True, False, False, False, False]


def test_idempotent_and_original_messages_not_mutated() -> None:
    msgs = _convo(4)
    before = [str(m.content) for m in msgs]
    once = compact_messages(msgs, budget_tokens=1, keep_last=2)
    twice = compact_messages(once, budget_tokens=1, keep_last=2)
    assert [str(m.content) for m in msgs] == before
    assert [str(m.content) for m in once] == [str(m.content) for m in twice]


def test_digest_of_errors_and_non_json() -> None:
    err = ToolMessage(
        content=json.dumps({"ok": False, "code": "not_allowed", "message": "no\nway " * 80}),
        tool_call_id="x",
        name="execute_sql",
    )
    text = digest_tool_message(err)
    assert text.startswith("[digest] execute_sql error not_allowed:") and "\n" not in text
    assert len(text) < 200
    plain = ToolMessage(content="plain words", tool_call_id="y", name="t")
    assert digest_tool_message(plain) == "[digest] t: plain words"
