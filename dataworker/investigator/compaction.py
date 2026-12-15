"""Message compaction: keep the recent turns verbatim, shrink older tool results to a digest.

Tool results are already small (the gateway caps them and returns summary + head + artifact id,
never full rows), but a long loop still accumulates them. A digest keeps the handle that matters,
the artifact id, so the model can keep citing evidence it saw earlier.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

TokenCounter = Callable[[Sequence[BaseMessage]], int]
DIGEST_PREFIX = "[digest] "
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


def compact_messages(
    messages: Sequence[BaseMessage],
    *,
    budget_tokens: int,
    keep_last: int,
    count_tokens: TokenCounter = estimate_tokens,
) -> list[BaseMessage]:
    """Same-length list where, if over budget, tool messages older than the last ``keep_last``
    messages are replaced (oldest first, same id and tool_call_id) by digests until it fits.

    Message order and tool-call/tool-result pairing are untouched, so the provider still sees a
    valid conversation. Idempotent: digests are never digested again.
    """
    out = list(messages)
    if count_tokens(out) <= budget_tokens:
        return out
    cutoff = max(len(out) - keep_last, 0)
    for i in range(cutoff):
        m = out[i]
        if not isinstance(m, ToolMessage) or str(m.content).startswith(DIGEST_PREFIX):
            continue
        out[i] = m.model_copy(update={"content": digest_tool_message(m)})
        if count_tokens(out) <= budget_tokens:
            break
    return out
