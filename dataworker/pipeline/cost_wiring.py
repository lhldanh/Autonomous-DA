"""Dollar budget wiring (docs/llm-queue-and-cost.md): the cost meter, the models that report to
it and the node guard that turns an exhausted budget into the partial-report path.

Everything here is inert without a dollar budget: `make_meter` returns None and the pipeline is
built exactly as before.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from langchain_core.language_models import BaseChatModel

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.llm import CostBudgetExceeded, CostMeter, ManagedChatModel, PriceTable
from dataworker.orchestrator import BudgetConfig, NodeResult, OrchestratorNodes, Phase
from dataworker.orchestrator.nodes import Node
from dataworker.pipeline.config import PipelineConfig
from dataworker.pipeline.events import PIPELINE_NODE, emit

EVENT_COST_BUDGET = "cost_budget"
EVENT_COST_UNPRICED = "cost_unpriced"
# After these the report must be written whatever it costs: budgets no longer apply.
_TAIL = (Phase.PARTIAL, Phase.REPORT, Phase.REFLECT)


def effective_budgets(budgets: BudgetConfig | None, cfg: PipelineConfig) -> BudgetConfig | None:
    """`budgets`, with `PIPELINE_MAX_COST_USD` filling in a dollar budget it does not set."""
    if cfg.max_cost_usd is None or (budgets is not None and budgets.max_cost_usd is not None):
        return budgets
    return (budgets or BudgetConfig()).model_copy(update={"max_cost_usd": cfg.max_cost_usd})


def make_meter(
    budgets: BudgetConfig | None,
    prices: PriceTable | None,
    sink: EventSink,
    run_id: str,
) -> CostMeter | None:
    if budgets is None or budgets.max_cost_usd is None:
        return None

    def on_event(kind: str, payload: dict[str, Any]) -> None:
        emit(
            sink,
            run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {"kind": kind, **payload},
            key=f"{PIPELINE_NODE}:{kind}:{payload.get('model', '')}",
        )

    return CostMeter(budgets.max_cost_usd, prices, on_event=on_event)


def with_cost_meter(model: BaseChatModel, meter: CostMeter | None) -> BaseChatModel:
    """`model` reporting to `meter` when it is a `ManagedChatModel` (fakes are returned as is)."""
    if meter is None or not isinstance(model, ManagedChatModel) or model.cost_meter is not None:
        return model
    return model.model_copy(update={"cost_meter": meter})


def guard_nodes(
    nodes: OrchestratorNodes, meter: CostMeter, sink: EventSink, run_id: str
) -> OrchestratorNodes:
    """Each phase node, wrapped to (1) end a refused call (`CostBudgetExceeded`) as a node that
    reports the error, so the graph's budget check routes to the partial report, and (2) emit a
    `cost_budget` snapshot (spent, remaining, by tier) at the phase boundary."""
    return dataclasses.replace(
        nodes,
        **{p.value: _guarded(p, getattr(nodes, p.value), meter, sink, run_id) for p in Phase},
    )


def _guarded(phase: Phase, node: Node, meter: CostMeter, sink: EventSink, run_id: str) -> Node:
    def run(state: Any, /) -> NodeResult:
        if phase in _TAIL:
            meter.suspend()
        try:
            result = node(state)
        except CostBudgetExceeded as exc:
            result = NodeResult(errors=[f"{phase.value}: {exc}"[:300]])
        emit(
            sink,
            run_id,
            EventType.TOOL_RESULT,
            PIPELINE_NODE,
            {"kind": EVENT_COST_BUDGET, "phase": phase.value, **meter.snapshot().as_payload()},
            key=f"{PIPELINE_NODE}:{EVENT_COST_BUDGET}:{phase.value}:{state.budget.steps}",
        )
        return result  # type: ignore[no-any-return]

    return run


__all__ = [
    "EVENT_COST_BUDGET",
    "EVENT_COST_UNPRICED",
    "effective_budgets",
    "guard_nodes",
    "make_meter",
    "with_cost_meter",
]
