"""The full toolset (ADA-150): one place that assembles every tool and owns the allowlist.

``build_registry(deps)`` registers the existing SQL, stats and Python tools and the catalog, data,
artifact and reporting tools, then applies ``ALLOWLIST`` below: the single source of truth for
which agent role may use which tool in which phase (the same table is in ``docs/tools.md`` and a
test keeps the two equal). A tool without a row, or a row without a tool, is a build error.
The orchestrator role has its own small table (``ORCHESTRATOR_ALLOWLIST``, dispatch tools only,
no data tool) applied by ``build_orchestrator_registry``.
``TOOL_CALL_LIMITS`` are the per-run call budgets (``toolset_budget`` wraps them in a
``ToolBudget``). The gateway still enforces everything; this module only declares it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dataworker.catalog.profile import ProfileStore
from dataworker.catalog.relationships import Relationships
from dataworker.execution import SafeExecutor
from dataworker.investigator.ledger import FindingsLedger, InMemoryFindingsLedger
from dataworker.investigator.tools import register_note_tool
from dataworker.orchestrator.phases import Phase
from dataworker.sandbox.base import Sandbox
from dataworker.text2sql.linking import CatalogDescriptions, SchemaIndex, SchemaLinker
from dataworker.text2sql.semantic import SemanticLayer
from dataworker.tools.artifact_tools import register_artifact_tools
from dataworker.tools.catalog_tools import MemoryRetriever, SchemaSearcher, register_catalog_tools
from dataworker.tools.context import ToolBudget
from dataworker.tools.data_tools import register_data_tools
from dataworker.tools.masking import DEFAULT_MASKER, Masker
from dataworker.tools.orchestrator_tools import OrchestratorBackend, register_orchestrator_tools
from dataworker.tools.python_tool import register_python_tools
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.reporting_tools import register_reporting_tools
from dataworker.tools.rollup_tools import register_rollup_tools
from dataworker.tools.spec import Agent
from dataworker.tools.sql_tools import register_sql_tools
from dataworker.tools.stats_tools import register_stats_tools

PLN, INV, VER, REP = Agent.PLANNER, Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER
ORC = Agent.ORCHESTRATOR
UND, CLA, EXP, PLA, EXE, VFY, RPT = (
    Phase.UNDERSTAND,
    Phase.CLARIFY,
    Phase.EXPLORE,
    Phase.PLAN,
    Phase.EXECUTE,
    Phase.VERIFY,
    Phase.REPORT,
)


@dataclass(frozen=True)
class Allow:
    agents: frozenset[str]
    phases: frozenset[Phase]


def _a(agents: tuple[str, ...], phases: tuple[Phase, ...]) -> Allow:
    return Allow(frozenset(agents), frozenset(phases))


_ALL_STATS = _a((INV, VER), (EXE, VFY))
ALLOWLIST: dict[str, Allow] = {
    # catalog / schema
    "list_tables": _a((INV, PLN), (EXP, PLA)),
    "describe_schema": _a((INV, PLN), (EXP, PLA, EXE)),
    "search_schema": _a((INV, PLN), (UND, EXP, PLA)),
    "profile_table": _a((INV, PLN), (EXP, PLA)),
    "find_joins": _a((INV, PLN), (EXP, PLA)),
    "get_metric_definition": _a((INV, PLN, VER, REP), (UND, CLA, EXP, PLA, EXE, VFY, RPT)),
    "recall_memory": _a((INV, PLN), (UND, CLA, EXP, PLA)),
    # data
    "sample_table": _a((INV,), (EXP,)),
    "explain_query": _a((INV, PLN), (EXP, PLA, EXE)),
    "execute_sql": _a((INV, VER), (EXP, EXE, VFY)),
    "count_rows_where": _a((INV, VER), (EXP, VFY)),
    "distinct_values": _a((INV, VER), (EXP, VFY)),
    "materialize_rollup": _a((INV,), (EXP, EXE)),
    # artifacts
    "describe_artifact": _a((INV, VER, REP), (EXP, EXE, VFY, RPT)),
    "preview_artifact": _a((INV, VER), (EXP, EXE, VFY)),
    "join_artifacts": _a((INV, VER), (EXE, VFY)),
    "filter_artifact": _a((INV, VER), (EXE, VFY)),
    "aggregate_artifact": _a((INV, VER), (EXE, VFY)),
    "chart_spec": _a((INV, REP), (EXE, RPT)),
    # analysis
    "execute_python": _a((INV, VER), (EXE, VFY)),
    "describe_data": _ALL_STATS,
    "correlation": _ALL_STATS,
    "linear_regression": _ALL_STATS,
    "compare_groups": _ALL_STATS,
    "chi_square": _ALL_STATS,
    "adjust_p_values": _ALL_STATS,
    "logistic_regression": _ALL_STATS,
    "proportion_test": _ALL_STATS,
    "mann_whitney": _ALL_STATS,
    "compare_means_summary": _ALL_STATS,
    "heterogeneity_test": _ALL_STATS,
    # reporting
    "record_finding": _a((INV,), (EXE,)),
    "cite_evidence": _a((INV, VER, REP), (EXE, VFY, RPT)),
}

# Tools that exist only behind a flag, so they are not rows of the tables above (their absence
# must not be a build error and the documented matrix stays the default one). `apply_allowlist`
# applies a row when its tool is registered.
OPTIONAL_ALLOWLIST: dict[str, Allow] = {
    "note": _a((INV,), (EXE,)),  # PIPELINE_SCRATCHPAD: the investigator's working notes
}
OPTIONAL_CALL_LIMITS: dict[str, int] = {"note": 30}
# Rows of ``ALLOWLIST`` whose tool is registered only when a sandbox backend is configured
# (``ToolsetDeps.sandbox``, ``SANDBOX_BACKEND=docker``). The statistics tools run in-process and
# need none. Without a sandbox the row is simply unused; the documented matrix assumes one.
SANDBOX_TOOLS: frozenset[str] = frozenset({"execute_python"})

# Per-run call budgets (tool -> max calls). Tight on expensive or repetitive tools.
TOOL_CALL_LIMITS: dict[str, int] = {
    "list_tables": 5,
    "describe_schema": 30,
    "search_schema": 15,
    "profile_table": 10,
    "find_joins": 10,
    "get_metric_definition": 15,
    "recall_memory": 6,
    "sample_table": 10,
    "explain_query": 15,
    "execute_sql": 40,
    "count_rows_where": 20,
    "distinct_values": 20,
    "materialize_rollup": 10,
    "describe_artifact": 30,
    "preview_artifact": 30,
    "join_artifacts": 10,
    "filter_artifact": 20,
    "aggregate_artifact": 20,
    "chart_spec": 10,
    "execute_python": 10,
    "describe_data": 20,
    "correlation": 20,
    "linear_regression": 20,
    "compare_groups": 20,
    "chi_square": 20,
    "adjust_p_values": 20,
    "logistic_regression": 20,
    "proportion_test": 20,
    "mann_whitney": 20,
    "compare_means_summary": 20,
    "heterogeneity_test": 20,
    "record_finding": 20,
    "cite_evidence": 20,
}

# The orchestrator role has its own table: dispatch tools only, no data tool, and none of the
# data and analysis tools above may name it (a test pins both). `build_orchestrator_registry`
# applies it; the investigators' `build_registry` never sees these tools.
ORCHESTRATOR_ALLOWLIST: dict[str, Allow] = {
    "spawn_investigation": _a((ORC,), (EXE,)),
    "collect_findings": _a((ORC,), (EXE,)),
    "cancel_investigation": _a((ORC,), (EXE,)),
    "request_clarification": _a((ORC,), (UND, EXE)),
}
ORCHESTRATOR_CALL_LIMITS: dict[str, int] = {
    "spawn_investigation": 30,
    "collect_findings": 60,
    "cancel_investigation": 10,
    "request_clarification": 2,
}

AGENT_ORDER = (PLN, INV, VER, REP)
PHASE_ORDER = (UND, CLA, EXP, PLA, EXE, VFY, RPT)
MAX_MENU = 25  # no (agent, phase) may be offered more tools than this


class ToolsetError(ValueError):
    pass


def toolset_budget(*, optional: int = 0, **overrides: object) -> ToolBudget:
    """A ``ToolBudget`` carrying the per-tool limits above (other fields via ``overrides``).

    ``optional`` > 0 adds the limits of the flag-gated tools (``OPTIONAL_CALL_LIMITS``) times
    ``optional`` (1 for one agent's budget, the number of agents for a run-wide one); the
    default 0 adds none, which is what a run without those tools gets."""
    limits = dict(TOOL_CALL_LIMITS)
    limits.update({n: c * optional for n, c in OPTIONAL_CALL_LIMITS.items() if optional > 0})
    return ToolBudget(max_calls_per_tool=limits, **overrides)  # type: ignore[arg-type]


@dataclass
class ToolsetDeps:
    executor: SafeExecutor
    ledger: FindingsLedger = dataclasses.field(default_factory=InMemoryFindingsLedger)
    searcher: SchemaSearcher | None = None
    profiles: ProfileStore | None = None
    relationships: Relationships | Callable[[], Relationships | None] | None = None
    semantic: SemanticLayer | None = None
    memory: MemoryRetriever | None = None
    workspace_for_run: Callable[[str], str | None] | None = None
    sandbox: Sandbox | None = None
    blob_dir: str | Path | None = None
    masker: Masker = DEFAULT_MASKER
    python_ast_gate: bool = False  # PIPELINE_PYTHON_REPAIR: static check before every run
    # memories the investigator's brief showed (what `record_finding` may cite)
    brief_memory_ids: tuple[str, ...] = ()
    scratchpad: bool = False  # PIPELINE_SCRATCHPAD: also register the investigator's `note` tool


def build_registry(deps: ToolsetDeps) -> ToolRegistry:
    ex = deps.executor
    scratch = ToolRegistry()
    register_sql_tools(scratch, ex)
    searcher = deps.searcher
    if searcher is None:
        index = SchemaIndex(CatalogDescriptions(tables={}), ex.catalog)
        searcher = SchemaLinker(index).link
    register_catalog_tools(
        scratch,
        connector=ex.connector,
        catalog=ex.catalog,
        searcher=searcher,
        profiles=deps.profiles,
        relationships=deps.relationships,
        semantic=deps.semantic,
        memory=deps.memory,
        workspace_for_run=deps.workspace_for_run,
        masker=deps.masker,
    )
    register_data_tools(scratch, ex, masker=deps.masker)
    register_rollup_tools(scratch, ex)
    access = register_artifact_tools(scratch, ex.store, masker=deps.masker)
    register_reporting_tools(scratch, access, deps.ledger, brief_memory_ids=deps.brief_memory_ids)
    register_stats_tools(scratch, ex.store)
    if deps.sandbox is not None:  # without a backend the tool could only ever fail
        register_python_tools(
            scratch,
            ex.store,
            deps.sandbox,
            blob_dir=deps.blob_dir,
            ast_gate=deps.python_ast_gate,
        )
    if deps.scratchpad:
        register_note_tool(scratch, ex.store)
    return apply_allowlist(scratch)


def apply_allowlist(
    scratch: ToolRegistry,
    allowlist: dict[str, Allow] | None = None,
    limits: dict[str, int] | None = None,
) -> ToolRegistry:
    names = {s.name for s in scratch.list()}
    use_default = allowlist is None
    if allowlist is None:
        allowlist = {**ALLOWLIST, **{n: r for n, r in OPTIONAL_ALLOWLIST.items() if n in names}}
    if limits is None:
        limits = {
            **TOOL_CALL_LIMITS,
            **{n: c for n, c in OPTIONAL_CALL_LIMITS.items() if n in names},
        }
    missing = sorted(names - set(allowlist))
    extra = sorted(set(allowlist) - names - (SANDBOX_TOOLS if use_default else set()))
    no_budget = sorted(names - set(limits))
    if missing or extra or no_budget:
        raise ToolsetError(
            f"allowlist out of sync: tools without a row {missing}, rows without a tool {extra}, "
            f"tools without a call budget {no_budget}"
        )
    final = ToolRegistry()
    for spec in scratch.list():
        rule = allowlist[spec.name]
        final.register(dataclasses.replace(spec, agents=rule.agents, phases=rule.phases))
    return final


def build_orchestrator_registry(backend: OrchestratorBackend) -> ToolRegistry:
    """The orchestrator agent's registry: the four dispatch tools over ``backend`` (a
    ``FanOut`` session), under ``ORCHESTRATOR_ALLOWLIST``."""
    scratch = ToolRegistry()
    register_orchestrator_tools(scratch, backend)
    return apply_allowlist(scratch, ORCHESTRATOR_ALLOWLIST, ORCHESTRATOR_CALL_LIMITS)


def orchestrator_budget(**overrides: object) -> ToolBudget:
    """A ``ToolBudget`` with the orchestrator's per-tool call limits."""
    return ToolBudget(
        max_calls_per_tool=dict(ORCHESTRATOR_CALL_LIMITS),
        default_max_calls_per_tool=None,
        **overrides,  # type: ignore[arg-type]
    )


def menu(registry: ToolRegistry, agent: str, phase: Phase) -> list[str]:
    """Names of the tools offered to ``agent`` in ``phase`` (sorted)."""
    return [s.name for s in registry.list(agent=agent, phase=phase) if s.allows(agent, phase)]


def menu_sizes(
    registry: ToolRegistry, agents: tuple[str, ...] = AGENT_ORDER
) -> dict[tuple[str, Phase], int]:
    return {(a, p): len(menu(registry, a, p)) for a in agents for p in PHASE_ORDER}


_LETTER = {PLN: "P", INV: "I", VER: "V", REP: "R", ORC: "O"}


def render_allowlist_markdown(registry: ToolRegistry, agents: tuple[str, ...] = AGENT_ORDER) -> str:
    """The allowlist matrix as a markdown table (embedded in ``docs/tools.md``)."""
    cols = " | ".join(p.value for p in PHASE_ORDER)
    lines = [
        f"| Tool | Toolbox | Cost | Effect | {cols} |",
        "|------|---------|------|--------|" + "|".join("---" for _ in PHASE_ORDER) + "|",
    ]
    for spec in sorted(registry.list(), key=lambda s: (s.toolbox, s.name)):
        cells = []
        for ph in PHASE_ORDER:
            who = "".join(_LETTER[a] for a in agents if spec.allows(a, ph))
            cells.append(who or "-")
        lines.append(
            f"| `{spec.name}` | {spec.toolbox} | {spec.cost.value} | "
            f"{'writes' if spec.side_effect.value == 'state_write' else 'read'} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def render_menu_sizes_markdown(
    registry: ToolRegistry, agents: tuple[str, ...] = AGENT_ORDER
) -> str:
    sizes = menu_sizes(registry, agents)
    head = "| Agent | " + " | ".join(p.value for p in PHASE_ORDER) + " |"
    lines = [head, "|-------|" + "|".join("---" for _ in PHASE_ORDER) + "|"]
    for a in agents:
        lines.append(f"| {a} | " + " | ".join(str(sizes[(a, p)]) for p in PHASE_ORDER) + " |")
    return "\n".join(lines)
