"""Workspace-memory hooks of the pipeline prompts (ADA-292). Off unless a manager is given.

The planner and the Text-to-SQL prompts get a quoted `<workspace_memory>` block (approved
memories only, retrieved through the `MemoryManager`, marked as untrusted data). The system
prompts are never touched; the block is added to the user message only.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace

from dataworker.memory import MemoryManager
from dataworker.memory.context import memory_prompt_block
from dataworker.planning import Planner
from dataworker.planning.planner import PlannerInput, PlanResult

_SQL_TAIL = "\nWrite the Spark SQL query now."


class MemoryPlanner(Planner):
    """A `Planner` whose prompt carries the retrieved workspace memory for the objective."""

    def __init__(
        self,
        *args,
        manager: MemoryManager,
        workspace_id: str,
        budget_tokens: int,
        run_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._manager = manager
        self._workspace_id = workspace_id
        self._budget = budget_tokens
        self._run_id = run_id

    def plan(self, inp: PlannerInput) -> PlanResult:
        block = ""
        with contextlib.suppress(Exception):  # memory is an aid: a failure never blocks planning
            block = memory_prompt_block(
                self._manager,
                self._workspace_id,
                inp.objective,
                self._budget,
                run_id=self._run_id,
            )
        return super().plan(replace(inp, memory_text=block))


def memory_block_for(
    manager: MemoryManager | None,
    workspace_id: str | None,
    query: str,
    budget_tokens: int,
    run_id: str | None = None,
) -> str:
    if manager is None or workspace_id is None:
        return ""
    with contextlib.suppress(Exception):
        return memory_prompt_block(manager, workspace_id, query, budget_tokens, run_id=run_id)
    return ""


def add_memory_to_messages(messages: list[dict[str, str]], block: str) -> list[dict[str, str]]:
    """Put `block` in the LAST user message, before the closing instruction line. The system
    message is returned unchanged."""
    if not block:
        return messages
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m["role"] != "user":
            continue
        content = m["content"]
        head, sep, tail = content.rpartition(_SQL_TAIL)
        m["content"] = f"{head}\n{block}\n{sep}{tail}" if sep else f"{content}\n\n{block}"
        break
    return out
