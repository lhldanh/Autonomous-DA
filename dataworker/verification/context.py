"""The critic and verifier prompts as Context Builder sections (`build_verifier_context`).

An isolated verifier gets the claim and its evidence only (see `context.isolation`). With the
default budgets the messages are byte-identical to the legacy ones: the claim section carries the
text up to the evidence, the evidence section the rest, both bare, so the builder's "\\n\\n"
joiner reproduces the legacy layout. The token budgets only bite when lowered
(`PipelineConfig.context_*`) or for an input larger than them.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from dataworker.context.agent_contexts import build_verifier_context
from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import BuiltContext
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter

OnContext = Callable[[BuiltContext], None]


def build_verification_prompt(
    *,
    system: str,
    claim_text: str,
    evidence_text: str,
    schema_text: str = "",
    separator: str = "\n\n",
    budgets: ContextBudgets = DEFAULT_BUDGETS,
    counter: TokenCounter = DEFAULT_COUNTER,
    on_context: OnContext | None = None,
) -> list[BaseMessage]:
    """``[SystemMessage, HumanMessage]`` for a verifier-side prompt, built through the isolated
    verifier context. ``on_context`` receives the built context (telemetry; never raises out)."""
    built = build_verifier_context(
        system_rules=system,
        claim=claim_text,
        schema_text=schema_text,
        evidence_text=evidence_text,
        claim_title=None,
        evidence_title=None,
        evidence_separator=separator,
        budgets=budgets,
        counter=counter,
    )
    if on_context is not None:
        with contextlib.suppress(Exception):  # telemetry never breaks verification
            on_context(built)
    user = f"{claim_text}{separator}{evidence_text}"
    sys_text, user_text = built.messages[0].content, built.messages[1].content
    # the builder strips each section; put the legacy trailing whitespace back
    sys_text += system[len(system.rstrip()) :]
    user_text += user[len(user.rstrip()) :]
    return [SystemMessage(content=sys_text), HumanMessage(content=user_text)]


__all__ = ["OnContext", "build_verification_prompt"]
