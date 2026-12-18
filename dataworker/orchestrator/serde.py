"""Checkpoint serializer that knows our state types.

LangGraph's msgpack serializer revives only the types it knows. For any other it warns
("Deserializing unregistered type ... will be blocked in a future version") and, with
``LANGGRAPH_STRICT_MSGPACK=true``, refuses. Every type the orchestrator state (and the
investigator state) is made of is registered here, and every saver the project builds uses
this serializer, so strict mode works and the warning never fires.
"""

from __future__ import annotations

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from dataworker.orchestrator.budget import BudgetReason, BudgetUsage
from dataworker.orchestrator.phases import Phase
from dataworker.orchestrator.state import FindingRef, GraphState, Verdict

# Types that appear in a checkpoint of the orchestrator graph (`GraphState` and what it holds)
# or of an investigator subgraph (`FindingRef` in its findings channel).
CHECKPOINT_TYPES: tuple[type, ...] = (
    GraphState,
    BudgetUsage,
    BudgetReason,
    FindingRef,
    Phase,
    Verdict,
)


def checkpoint_serde() -> JsonPlusSerializer:
    """A serializer with an explicit allowlist: LangGraph's safe types plus ``CHECKPOINT_TYPES``."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(t.__module__, t.__qualname__) for t in CHECKPOINT_TYPES]
    )
