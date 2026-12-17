from __future__ import annotations

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from dataworker.investigator import compact_messages, estimate_tokens
from dataworker.investigator.compaction import compact_messages_with_stats, digest_tool_message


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
    assert out[0] is msgs[0]  # the human message is never touched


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


# -- assistant messages -----------------------------------------------------------------------
def _pairs_ok(msgs: list[BaseMessage]) -> bool:
    """Every tool call has its tool message right after, every tool message has its call."""
    call_ids = [tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    tool_ids = [m.tool_call_id for m in msgs if isinstance(m, ToolMessage)]
    return call_ids == tool_ids


def _chatty(n: int) -> list[BaseMessage]:
    out: list[BaseMessage] = [HumanMessage("task", id="h")]
    for i in range(n):
        out.append(
            AIMessage(
                f"thinking about step {i} " + "blah " * 60,
                id=f"a{i}",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {"sql": "SELECT " + "col, " * 80 + "x FROM t", "limit": 5},
                        "id": f"c{i}",
                        "type": "tool_call",
                    }
                ],
            )
        )
        out.append(_tool(i))
    return out


def test_old_assistant_messages_are_collapsed_keeping_tool_call_ids() -> None:
    msgs = _chatty(6)  # 13 messages
    out = compact_messages(msgs, budget_tokens=1, keep_last=4)
    assert len(out) == len(msgs) and [m.id for m in out] == [m.id for m in msgs]
    assert _pairs_ok(out)
    old_ai = [m for m in out[:-4] if isinstance(m, AIMessage)]
    assert len(old_ai) == 4
    for i, m in enumerate(old_ai):
        assert str(m.content).startswith("[digest] assistant called execute_sql#c")
        assert m.tool_calls[0]["id"] == f"c{i}" and m.tool_calls[0]["name"] == "execute_sql"
        assert set(m.tool_calls[0]["args"]) == {"sql", "limit"}  # keys kept, values clipped
        assert len(m.tool_calls[0]["args"]["sql"]) <= 60 and m.tool_calls[0]["args"]["limit"] == 5
    assert out[-4:] == msgs[-4:]  # last K verbatim
    assert estimate_tokens(out) < estimate_tokens(msgs) * 0.6


def test_tool_results_go_first_and_assistant_messages_only_if_still_over_budget() -> None:
    msgs = _chatty(5)
    tools_only = [m for m in msgs if isinstance(m, ToolMessage)]
    saved = sum(estimate_tokens([m]) - len(digest_tool_message(m)) // 4 for m in tools_only[:-1])
    out = compact_messages(msgs, budget_tokens=estimate_tokens(msgs) - saved + 10, keep_last=2)
    assert not any(str(m.content).startswith("[digest] assistant") for m in out)
    out = compact_messages(msgs, budget_tokens=estimate_tokens(msgs) - saved - 50, keep_last=2)
    assert any(str(m.content).startswith("[digest] assistant") for m in out)
    assert _pairs_ok(out)


def test_assistant_collapse_is_idempotent_and_does_not_mutate_inputs() -> None:
    msgs = _chatty(4)
    before = [(m.content, getattr(m, "tool_calls", None)) for m in msgs]
    once = compact_messages(msgs, budget_tokens=1, keep_last=2)
    twice = compact_messages(once, budget_tokens=1, keep_last=2)
    assert [(m.content, getattr(m, "tool_calls", None)) for m in msgs] == before
    assert [m.content for m in once] == [m.content for m in twice]
    assert [getattr(m, "tool_calls", None) for m in once] == [
        getattr(m, "tool_calls", None) for m in twice
    ]


def test_keep_last_turns_keeps_whole_turns_verbatim() -> None:
    msgs = _chatty(6)
    out, stats = compact_messages_with_stats(msgs, budget_tokens=1, keep_last=1, keep_last_turns=2)
    assert out[-4:] == msgs[-4:]  # two turns = two assistant messages and their results
    assert out[-5] is not msgs[-5]  # the turn before is compacted
    assert stats.kept_verbatim == 4 and stats.changed and stats.tokens_after < stats.tokens_before
    assert len(stats.digested_ai) == 4 and len(stats.digested_tool) == 4
    assert _pairs_ok(out)


def test_stats_report_nothing_changed_when_under_budget() -> None:
    msgs = _chatty(2)
    out, stats = compact_messages_with_stats(msgs, budget_tokens=10**6, keep_last=2)
    assert out == msgs and not stats.changed and stats.tokens_before == stats.tokens_after
