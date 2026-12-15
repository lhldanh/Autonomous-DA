"""Investigator: the ReAct loop (model node + gateway-wrapped tool node) as a LangGraph subgraph."""

from dataworker.investigator.compaction import compact_messages, estimate_tokens
from dataworker.investigator.execute_node import make_execute_node
from dataworker.investigator.graph import Investigator, build_investigator
from dataworker.investigator.ledger import (
    Finding,
    FindingsLedger,
    InMemoryFindingsLedger,
)
from dataworker.investigator.prompts import PROMPT_VERSION, render_system_prompt
from dataworker.investigator.state import (
    InvestigatorConfig,
    InvestigatorResult,
    StopReason,
    decide_stop,
)
from dataworker.investigator.tools import RECORD_FINDING, register_finding_tools

__all__ = [
    "PROMPT_VERSION",
    "RECORD_FINDING",
    "Finding",
    "FindingsLedger",
    "InMemoryFindingsLedger",
    "Investigator",
    "InvestigatorConfig",
    "InvestigatorResult",
    "StopReason",
    "build_investigator",
    "compact_messages",
    "decide_stop",
    "estimate_tokens",
    "make_execute_node",
    "register_finding_tools",
    "render_system_prompt",
]
