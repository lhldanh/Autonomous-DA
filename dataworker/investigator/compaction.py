"""Message compaction: keep the recent turns verbatim, shrink older tool results and older
assistant messages to a digest.

Tool results are already small (the gateway caps them and returns summary + head + artifact id,
never full rows), but a long loop still accumulates them. A digest keeps the handle that matters,
the artifact id, so the model can keep citing evidence it saw earlier. An old assistant message
is collapsed too (its text and tool-call arguments), but every tool call keeps its id and name:
the chat API rejects a tool message whose call is missing and a call without its tool message.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

TokenCounter = Callable[[Sequence[BaseMessage]], int]
DIGEST_PREFIX = "[digest] "
PINNED_KEY = "pinned"  # additional_kwargs flag of a message compaction must never rewrite
_DIGEST_TEXT = 120


def estimate_tokens(messages: Sequence[BaseMessage]) -> int:
    """Rough size: characters / 4 over content and tool-call arguments."""
    chars = 0
    for m in messages:
        chars += len(m.content) if isinstance(m.content, str) else len(json.dumps(m.content))
        if isinstance(m, AIMessage):
            chars += sum(
                len(json.dumps(tc.get("args", {}))) + len(tc["name"]) for tc in m.tool_calls
            )
    return chars // 4


def _clip(text: object, n: int) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= n else one_line[: n - 1] + "…"


def digest_tool_message(msg: ToolMessage) -> str:
    """One line: tool, outcome, the artifact id(s) and the most useful number or message."""
    name = msg.name or "tool"
    text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
    if text.startswith(DIGEST_PREFIX):
        return text
    try:
        body = json.loads(text)
    except ValueError:
        return f"{DIGEST_PREFIX}{name}: {_clip(text, _DIGEST_TEXT)}"
    if not isinstance(body, dict):
        return f"{DIGEST_PREFIX}{name}: {_clip(text, _DIGEST_TEXT)}"
    if body.get("ok") is False:
        return f"{DIGEST_PREFIX}{name} error {body.get('code', '?')}: " + _clip(
            body.get("message", ""), _DIGEST_TEXT
        )
    data = body.get("data") if isinstance(body.get("data"), dict) else {}
    parts = []
    if ids := body.get("artifact_ids"):
        parts.append("artifact=" + ",".join(map(str, ids)))
    rows = (data.get("summary") or {}).get("row_count") if isinstance(data, dict) else None
    if rows is not None:
        parts.append(f"rows={rows}")
    if isinstance(data, dict) and data.get("finding_id"):
        parts.append(f"finding={data['finding_id']}")
    if isinstance(data, dict) and data.get("tables"):
        parts.append("tables=" + _clip(",".join(map(str, data["tables"])), _DIGEST_TEXT))
    if isinstance(data, dict) and data.get("columns") and not rows:
        cols = [c.get("name", c) if isinstance(c, dict) else c for c in data["columns"]]
        parts.append("columns=" + _clip(",".join(map(str, cols)), _DIGEST_TEXT))
    return f"{DIGEST_PREFIX}{name} ok" + (": " + " ".join(parts) if parts else "")


_ARG_TEXT = 60
_AI_TEXT = 160


def is_pinned(msg: BaseMessage) -> bool:
    """A pinned message (the scratchpad section) is rendered fresh for every model call and is
    never digested or collapsed, whatever its type."""
    return bool(msg.additional_kwargs.get(PINNED_KEY))


def _is_digest(msg: BaseMessage) -> bool:
    return is_pinned(msg) or (
        isinstance(msg.content, str) and msg.content.startswith(DIGEST_PREFIX)
    )


def digest_ai_message(msg: AIMessage) -> str:
    """One line: what the assistant said (clipped) and which calls it made, by name and id."""
    text = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
    calls = ", ".join(f"{tc['name']}#{tc['id']}" for tc in msg.tool_calls)
    parts = []
    if calls:
        parts.append("called " + calls)
    if text.strip():
        parts.append("said: " + _clip(text, _AI_TEXT))
    return f"{DIGEST_PREFIX}assistant " + ("; ".join(parts) if parts else "turn")


def _short_args(args: dict) -> dict:
    return {k: (_clip(v, _ARG_TEXT) if isinstance(v, str) else v) for k, v in args.items()}


def collapse_ai_message(msg: AIMessage) -> AIMessage:
    """A digest in place of the content and clipped string arguments. Tool-call ids, names and
    the argument keys stay, so every tool message still has its call. Same message id."""
    extra = {
        k: v for k, v in msg.additional_kwargs.items() if k not in ("tool_calls", "function_call")
    }
    return msg.model_copy(
        update={
            "content": digest_ai_message(msg),
            "tool_calls": [{**tc, "args": _short_args(tc["args"])} for tc in msg.tool_calls],
            "additional_kwargs": extra,
        }
    )


@dataclass(frozen=True)
class CompactionStats:
    tokens_before: int
    tokens_after: int
    budget_tokens: int
    kept_verbatim: int  # messages in the tail that were never touched
    digested_tool: tuple[str, ...] = ()  # tool_call_ids whose result became a digest
    digested_ai: tuple[str, ...] = ()  # message ids of collapsed assistant messages
    # Digested only because the history was still over budget with the verbatim tail in it
    # (`enforce_budget`): tool_call_ids and message ids, a subset of the two lists above.
    forced_tool: tuple[str, ...] = ()
    forced_ai: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.digested_tool or self.digested_ai)

    @property
    def over_budget(self) -> bool:
        """Still over budget after everything compaction may touch (the first message, the task
        or brief, and pinned messages are never rewritten)."""
        return self.tokens_after > self.budget_tokens


def _tail_start(msgs: Sequence[BaseMessage], keep_last: int, keep_last_turns: int | None) -> int:
    """Index where the verbatim tail starts: the last ``keep_last`` messages, or with
    ``keep_last_turns`` the last K assistant turns (an assistant message and its tool results)."""
    if keep_last_turns is None:
        return max(len(msgs) - keep_last, 0)
    seen = 0
    for i in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[i], AIMessage):
            seen += 1
            if seen == keep_last_turns:
                return i
    return 0


def compact_messages_with_stats(
    messages: Sequence[BaseMessage],
    *,
    budget_tokens: int,
    keep_last: int,
    keep_last_turns: int | None = None,
    count_tokens: TokenCounter = estimate_tokens,
    enforce_budget: bool = False,
) -> tuple[list[BaseMessage], CompactionStats]:
    """``enforce_budget`` makes the budget a bound on the whole history: when digesting
    everything older than the verbatim tail is not enough, the tail's own tool results and
    assistant messages are digested too (oldest first), except the latest turn (the last
    assistant message and its tool results), which is digested only as a last resort, largest
    result first. Without it the tail is always kept verbatim and may exceed the budget."""
    out = list(messages)
    before = count_tokens(out)
    cutoff = _tail_start(out, keep_last, keep_last_turns)
    tools: list[str] = []
    ais: list[str] = []
    if before > budget_tokens:
        # First the tool results (the bulk), oldest first; assistant messages only if that
        # was not enough.
        for i in range(cutoff):
            m = out[i]
            if not isinstance(m, ToolMessage) or _is_digest(m):
                continue
            out[i] = m.model_copy(update={"content": digest_tool_message(m)})
            tools.append(m.tool_call_id)
            if count_tokens(out) <= budget_tokens:
                break
        else:
            for i in range(cutoff):
                m = out[i]
                if not isinstance(m, AIMessage) or _is_digest(m):
                    continue
                small = collapse_ai_message(m)
                if count_tokens([small]) >= count_tokens([m]):
                    continue  # a digest that is not smaller only loses information
                out[i] = small
                ais.append(m.id or str(i))
                if count_tokens(out) <= budget_tokens:
                    break
    forced_tools: list[str] = []
    forced_ais: list[str] = []
    if enforce_budget and count_tokens(out) > budget_tokens:
        _enforce(out, cutoff, budget_tokens, count_tokens, forced_tools, forced_ais)
    tools += forced_tools
    ais += forced_ais
    untouched = sum(1 for a, b in zip(out[cutoff:], messages[cutoff:], strict=True) if a is b)
    stats = CompactionStats(
        before,
        count_tokens(out),
        budget_tokens,
        untouched,
        tuple(tools),
        tuple(ais),
        tuple(forced_tools),
        tuple(forced_ais),
    )
    return out, stats


def _enforce(
    out: list[BaseMessage],
    cutoff: int,
    budget_tokens: int,
    count_tokens: TokenCounter,
    forced_tools: list[str],
    forced_ais: list[str],
) -> None:
    """Digest the verbatim tail until the history fits (see ``enforce_budget``). In place."""
    last_ai = max((i for i, m in enumerate(out) if isinstance(m, AIMessage)), default=len(out))

    def fits() -> bool:
        return count_tokens(out) <= budget_tokens

    def tool_digest(i: int) -> None:
        m = out[i]
        assert isinstance(m, ToolMessage)
        out[i] = m.model_copy(update={"content": digest_tool_message(m)})
        forced_tools.append(m.tool_call_id)

    # 1. tool results of earlier turns of the tail, oldest first
    for i in range(cutoff, last_ai):
        m = out[i]
        if isinstance(m, ToolMessage) and not _is_digest(m):
            tool_digest(i)
            if fits():
                return
    # 2. assistant messages of earlier turns of the tail
    for i in range(cutoff, last_ai):
        m = out[i]
        if isinstance(m, AIMessage) and not _is_digest(m):
            small = collapse_ai_message(m)
            if count_tokens([small]) >= count_tokens([m]):
                continue
            out[i] = small
            forced_ais.append(m.id or str(i))
            if fits():
                return
    # 3. last resort: the results of the latest turn, the largest first
    latest = [
        i
        for i in range(max(last_ai, cutoff), len(out))
        if isinstance(out[i], ToolMessage) and not _is_digest(out[i])
    ]
    for i in sorted(latest, key=lambda j: count_tokens([out[j]]), reverse=True):
        tool_digest(i)
        if fits():
            return


def compact_messages(
    messages: Sequence[BaseMessage],
    *,
    budget_tokens: int,
    keep_last: int,
    keep_last_turns: int | None = None,
    count_tokens: TokenCounter = estimate_tokens,
) -> list[BaseMessage]:
    """Same-length list where, if over budget, messages older than the verbatim tail (the last
    ``keep_last`` messages, or the last ``keep_last_turns`` turns when given) are replaced oldest
    first by digests until it fits: tool messages first, then assistant messages.

    Message order, ids and tool-call/tool-result pairing are untouched (a collapsed assistant
    message keeps every tool call's id, name and argument keys), so the provider still sees a
    valid conversation. Idempotent: digests are never digested again. A pinned message
    (``additional_kwargs["pinned"]``, the scratchpad) is never touched.
    """
    return compact_messages_with_stats(
        messages,
        budget_tokens=budget_tokens,
        keep_last=keep_last,
        keep_last_turns=keep_last_turns,
        count_tokens=count_tokens,
    )[0]
