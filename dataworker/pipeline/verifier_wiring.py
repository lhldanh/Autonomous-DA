"""Verifier-agent wiring for `build_pipeline` (`PIPELINE_VERIFIER_AGENT`). See docs/verification.md.

The verifier is the plan's isolated context: it is given the question, one finding's claim and
its evidence artifact ids (`VerifierInput`) and nothing else. Its tools are the registry's
`verifier` allowlist (read-only SQL, statistics, `execute_python`) behind the same
`PolicyGateway` as everyone else's, with the run's scan budget. It gets a PRIVATE findings
ledger, so it cannot write into the run's, and no memory.
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel

from dataworker.investigator import InMemoryFindingsLedger
from dataworker.pipeline.config import GIB, PipelineConfig
from dataworker.pipeline.nodes import PipelineParts
from dataworker.repair.python_repair import (
    PYTHON_REPAIR_CALLER,
    PythonRepairer,
    enable_python_repair,
)
from dataworker.sandbox.base import Sandbox
from dataworker.tools import PolicyGateway, RunContext, ScanBudget, ScanBudgetHook
from dataworker.tools.toolset import ToolsetDeps, build_registry, toolset_budget
from dataworker.verification.agent import VerifierAgent

VERIFIER_CALLER = "verifier"  # model tier `verifier` (LLM_MODEL_VERIFIER, else LLM_MODEL)
CRITIC_CALLER = "critic"  # same tier


def build_verifier(
    parts: PipelineParts,
    config: PipelineConfig,
    *,
    chat_model_factory: Callable[[str], BaseChatModel],
    sandbox: Sandbox | None = None,
) -> tuple[VerifierAgent, RunContext]:
    """The run's verifier agent and its tool budget (shared by its findings, per tool)."""
    registry = build_registry(
        ToolsetDeps(
            executor=parts.executor,
            ledger=InMemoryFindingsLedger(),
            searcher=parts.linker.link if parts.linker is not None else None,
            semantic=parts.semantic,
            sandbox=sandbox,
            python_ast_gate=config.python_repair,
        )
    )
    hooks: list[ScanBudgetHook] = []
    observers = []
    if config.scan_budget_bytes > 0:
        hook = ScanBudgetHook(
            parts.connector,
            ScanBudget(
                max_bytes_per_query=min(10 * GIB, config.scan_budget_bytes),
                max_bytes_per_run=config.scan_budget_bytes,
            ),
            tools=("execute_sql",),
        )
        hooks.append(hook)
        observers.append(hook.observe)
    gateway = PolicyGateway(registry, parts.sink, hooks=hooks, observers=observers)
    if config.python_repair:
        gateway = enable_python_repair(
            gateway,
            PythonRepairer(
                chat_model_factory(PYTHON_REPAIR_CALLER.replace("investigator", "verifier", 1)),
                parts.store,
                sink=parts.sink,
                max_attempts=config.python_repair_max_attempts,
            ),
        )
    agent = VerifierAgent(
        chat_model_factory(VERIFIER_CALLER),
        gateway,
        sink=parts.sink,
        budgets=config.context_budgets(),
    )
    return agent, RunContext(parts.run_id, budget=toolset_budget())


__all__ = ["CRITIC_CALLER", "VERIFIER_CALLER", "build_verifier"]
