"""Inventory, allowlist matrix, budgets and description lint for the full toolset (ADA-150)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from dataworker.orchestrator.phases import Phase
from dataworker.tools import Agent, ToolRegistrationError, ToolRegistry
from dataworker.tools.toolset import (
    ALLOWLIST,
    MAX_MENU,
    TOOL_CALL_LIMITS,
    ToolsetError,
    apply_allowlist,
    menu_sizes,
    render_allowlist_markdown,
    render_menu_sizes_markdown,
    toolset_budget,
)
from tests.tools.toolset_env import Toolset

DOCS = Path(__file__).resolve().parents[2] / "docs" / "tools.md"
EXISTING = {
    "list_tables", "describe_schema", "sample_table", "execute_sql", "execute_python",
    "describe_data", "correlation", "linear_regression", "compare_groups", "chi_square",
    "adjust_p_values",
}  # fmt: skip


@pytest.fixture(scope="module")
def ts() -> Toolset:
    return Toolset()


def test_inventory_is_about_25_tools(ts: Toolset) -> None:
    names = {s.name for s in ts.registry.list()}
    assert names == set(ALLOWLIST) == set(TOOL_CALL_LIMITS)
    assert names >= EXISTING
    assert 24 <= len(names) <= 32
    assert ts.registry.toolboxes() == [
        "artifacts", "catalog", "data", "python", "reporting", "rollup", "sql", "stats",
    ]  # fmt: skip


def test_every_tool_is_declared_safe_and_bounded(ts: Toolset) -> None:
    for s in ts.registry.list():
        assert s.agents <= {Agent.PLANNER, Agent.INVESTIGATOR, Agent.VERIFIER, Agent.REPORTER}
        assert s.phases <= set(Phase)
        assert s.timeout_s <= 120
        schema = s.args_model.model_json_schema()
        assert all(p.get("description") for p in schema.get("properties", {}).values()), s.name
        # no argument can carry a path
        assert not any("path" in p.lower() for p in schema.get("properties", {})), s.name


def test_menu_per_phase_is_small(ts: Toolset) -> None:
    sizes = menu_sizes(ts.registry)
    assert max(sizes.values()) <= MAX_MENU
    assert sizes[(Agent.INVESTIGATOR, Phase.EXPLORE)] < len(ts.registry) * 0.6


def test_allowlist_never_leaks_across_roles(ts: Toolset) -> None:
    reg = ts.registry
    # the reporter cannot touch data, the planner cannot write findings or run code
    assert not reg.get("execute_sql").allows(Agent.REPORTER, Phase.REPORT)
    assert not reg.get("record_finding").allows(Agent.VERIFIER, Phase.VERIFY)
    assert not reg.get("execute_python").allows(Agent.PLANNER, Phase.EXECUTE)
    assert not reg.get("execute_sql").allows(Agent.INVESTIGATOR, Phase.UNDERSTAND)
    assert reg.get("cite_evidence").allows(Agent.REPORTER, Phase.REPORT)


def test_allowlist_matrix_in_docs_matches_code(ts: Toolset) -> None:
    text = DOCS.read_text()
    for name, table in (
        ("allowlist", render_allowlist_markdown(ts.registry)),
        ("menu-sizes", render_menu_sizes_markdown(ts.registry)),
    ):
        m = re.search(rf"<!-- {name}:start -->\n(.*?)\n<!-- {name}:end -->", text, re.S)
        assert m, f"docs/tools.md lacks the {name} markers"
        assert m.group(1).strip() == table.strip(), f"docs/tools.md {name} table is stale"


def test_budgets_cover_every_tool() -> None:
    b = toolset_budget()
    assert set(b.max_calls_per_tool) == set(ALLOWLIST)
    assert all(v > 0 for v in b.max_calls_per_tool.values())


def test_allowlist_out_of_sync_is_a_build_error() -> None:
    from tests.tools.helpers import make_registry

    with pytest.raises(ToolsetError, match="out of sync"):
        apply_allowlist(make_registry())
    assert isinstance(ToolRegistry(), ToolRegistry) and ToolRegistrationError


def test_budget_is_enforced_per_tool() -> None:
    ts = Toolset()
    ts.ctx.budget.max_calls_per_tool["list_tables"] = 1
    assert ts.call("list_tables", {}).ok
    out = ts.call("list_tables", {})
    assert not out.ok and out.code == "budget_exceeded"  # type: ignore[union-attr]


# -- description lint ----------------------------------------------------------------------------

NEW_TOOLS = set(ALLOWLIST) - EXISTING


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].rstrip(".")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - {"a", "an", "the", "of", "to", "and", "or"}


def test_descriptions_lint(ts: Toolset) -> None:
    specs = ts.registry.list()
    assert len({s.name for s in specs}) == len(specs)
    firsts = {s.name: _first_sentence(s.description) for s in specs}
    assert len(set(firsts.values())) == len(firsts), "duplicate first sentences"
    for s in specs:
        assert 20 <= len(s.description) <= 600, f"{s.name}: description length"
        assert len(firsts[s.name]) <= 200, f"{s.name}: first sentence too long"
    names = sorted(firsts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            wa, wb = _words(firsts[a]), _words(firsts[b])
            overlap = len(wa & wb) / max(1, min(len(wa), len(wb)))
            assert overlap < 0.7, f"first sentences of {a} and {b} overlap ({overlap:.2f})"
            assert not (a.startswith(b) or b.startswith(a)), f"{a} / {b} names too similar"


def test_new_tool_descriptions_have_when_not_and_example(ts: Toolset) -> None:
    for name in sorted(NEW_TOOLS):
        d = ts.registry.get(name).description
        assert len(d) <= 520, f"{name}: new descriptions stay under 520 chars"
        assert "Use when:" in d, name
        assert "Not for:" in d, name
        assert "Example:" in d, name
