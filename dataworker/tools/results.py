"""What the gateway returns to the agent: a small, structured success or failure."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# A tool result is shown to the LLM verbatim; this is the hard cap on its serialized size.
DEFAULT_MAX_RESULT_BYTES = 8_192


class ToolErrorCode(StrEnum):
    """Gateway-level codes. Handlers may add their own (e.g. executor codes) as plain strings."""

    UNKNOWN_TOOL = "unknown_tool"
    NOT_ALLOWED = "not_allowed"
    INVALID_ARGUMENTS = "invalid_arguments"
    ARGS_TOO_LARGE = "args_too_large"
    BUDGET_EXCEEDED = "budget_exceeded"
    TOOL_FAILED = "tool_failed"
    INTERNAL = "internal"


class ToolError(BaseModel):
    ok: Literal[False] = False
    tool: str
    call_id: str
    code: str
    message: str
    retryable: bool = False  # the same call may succeed unchanged
    repairable: bool = False  # a changed call may succeed; ``hint`` says how
    hint: str | None = None

    @model_validator(mode="after")
    def _message_is_never_empty(self) -> ToolError:
        """The model reads ``message``; an empty one leaves it nothing to act on."""
        if not self.message.strip():
            self.message = f"Tool '{self.tool}' failed ({self.code}) and gave no details." + (
                "" if self.hint else " Change the call or work with the results you have."
            )
        return self

    def render(self, max_bytes: int = DEFAULT_MAX_RESULT_BYTES) -> str:
        return _fit(self.model_dump_json(exclude_none=True), max_bytes)


class ToolResult(BaseModel):
    ok: Literal[True] = True
    tool: str
    call_id: str
    # Set when only a few calls of this tool are left. Before ``data`` so a cut never drops it.
    budget_note: str | None = None
    data: dict[str, Any]
    truncated: bool = False  # ``data`` was replaced by a cut preview (see ``data['note']``)
    artifact_ids: list[str] = Field(default_factory=list)

    def render(self, max_bytes: int = DEFAULT_MAX_RESULT_BYTES) -> str:
        return _fit(self.model_dump_json(exclude_none=True), max_bytes)


ToolOutcome = ToolResult | ToolError


class ToolHandlerError(Exception):
    """Raised by a tool handler for an expected failure the agent should see verbatim."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        repairable: bool = False,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.repairable = repairable
        self.hint = hint


TRUNCATION_MARKER = "...[TRUNCATED]"


def _cut(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    marker = TRUNCATION_MARKER.encode()
    keep = max(max_bytes - len(marker), 0)
    return raw[:keep].decode("utf-8", errors="ignore") + TRUNCATION_MARKER


def _fit(text: str, max_bytes: int) -> str:
    return _cut(text, max_bytes)


def cap_data(data: dict[str, Any], max_bytes: int) -> tuple[dict[str, Any], bool]:
    """Return ``data`` if its JSON fits in ``max_bytes``, else a marked, cut preview of it.

    Cutting JSON mid-way yields invalid JSON, so the replacement is a small valid object that
    says so explicitly; the agent must narrow the request instead of reading half a result.
    """
    text = json.dumps(data, ensure_ascii=False, default=str)
    size = len(text.encode("utf-8"))
    if size <= max_bytes:
        return data, False
    note = (
        f"Result was {size} bytes, over the {max_bytes} byte limit, and was cut. "
        "Request less (fewer rows or columns, aggregate first) or use the artifact id."
    )
    overhead = 600  # envelope fields + the note itself
    preview = _cut(text, max(max_bytes - overhead - len(note), 0))
    return {"truncated": True, "note": note, "preview": preview}, True
