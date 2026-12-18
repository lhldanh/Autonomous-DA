"""Tool-selection eval (ADA-155): does a policy pick the right tool from the phase's menu?

A gold case is ``(situation, phase, role) -> acceptable first tools + an acceptable trajectory``
(``benchmarks/tool_selection/cases.json``). The policy sees only the tools the allowlist offers to
that role in that phase (the same menu the gateway would advertise) and returns the tool names it
would call, in order. The scorer reports:

* first-tool accuracy (the first call is one of ``acceptable_first``),
* trajectory edit distance to the nearest acceptable trajectory (Levenshtein over tool names),
* forbidden-tool violations (the case's tempting-but-wrong tools were called),
* allowlist violations (a tool outside the menu, or unknown, was called).

Policies: ``ScriptedPolicy`` (offline; a keyword router, or a fixed script per case id) and
``LlmPolicy`` (one function-calling-style prompt per case through ``get_chat_model``; never used
by tests against a real model). The prompt is built from the registry's allowed tools for the phase,
so its size is also the cost of the tool menu: it is reported per case.

``python -m dataworker.eval.tool_selection --policy scripted|llm``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from dataworker.connectors.base import (
    ConnectorCapabilities,
    ConnectorError,
    ErrorKind,
    ExplainResult,
    QueryResult,
    TableInfo,
    TableProfile,
)
from dataworker.context.tokens import DEFAULT_COUNTER
from dataworker.eval.tasks import REPO_ROOT
from dataworker.execution import SafeExecutor
from dataworker.orchestrator.phases import Phase
from dataworker.sandbox import FakeSandbox
from dataworker.sql import SchemaCatalog
from dataworker.text2sql.text import BM25, tokenize
from dataworker.tools.memory_store import InMemoryArtifactStore
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.spec import ToolSpec
from dataworker.tools.toolset import ToolsetDeps, build_registry, menu

CASES_PATH = REPO_ROOT / "benchmarks" / "tool_selection" / "cases.json"
REPORTS_DIR = REPO_ROOT / "benchmarks" / "reports"
PROMPT_VERSION = "tool-selection-v1"
MAX_CALLS = 6


class ToolCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    role: str
    phase: Phase
    situation: str = Field(min_length=10)
    acceptable_first: list[str] = Field(min_length=1)
    trajectory: list[str] = Field(min_length=1)  # a reference acceptable trajectory
    alt_trajectories: list[list[str]] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)  # tempting wrong tools for this case

    def trajectories(self) -> list[list[str]]:
        return [self.trajectory, *self.alt_trajectories]


def load_cases(path: Path | str = CASES_PATH) -> list[ToolCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = [ToolCase.model_validate(c) for c in data["cases"]]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids")
    return cases


# -- the menu ----------------------------------------------------------------------------------


class _OfflineConnector:
    """Satisfies ``Connector`` for registry construction only; every data call refuses."""

    capabilities = ConnectorCapabilities(kind="other")

    def _no(self) -> ConnectorError:
        return ConnectorError(ErrorKind.UNSUPPORTED, "offline connector: for the tool menu only")

    def list_tables(self) -> list[str]:
        return []

    def describe_table(self, name: str) -> TableInfo:
        raise self._no()

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        raise self._no()

    def profile_data(self, name: str) -> TableProfile:
        raise self._no()

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        raise self._no()

    def explain_query(self, sql: str) -> ExplainResult:
        raise self._no()

    def cancel_query(self, query_id: str) -> bool:
        return False

    def close(self) -> None:
        return None


def build_menu_registry() -> ToolRegistry:
    """The full toolset with inert dependencies: right specs and allowlist, no data behind it."""
    conn = _OfflineConnector()
    executor = SafeExecutor(conn, SchemaCatalog({}), InMemoryArtifactStore())
    return build_registry(ToolsetDeps(executor, sandbox=FakeSandbox()))


@dataclass(frozen=True)
class Menu:
    role: str
    phase: Phase
    specs: tuple[ToolSpec, ...]

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]


def menu_for(registry: ToolRegistry, role: str, phase: Phase) -> Menu:
    names = set(menu(registry, role, phase))
    return Menu(role, phase, tuple(s for s in registry.list() if s.name in names))


def _signature(spec: ToolSpec) -> dict[str, str]:
    schema = spec.args_model.model_json_schema()
    required = set(schema.get("required", []))
    out = {}
    for name, p in schema.get("properties", {}).items():
        kind = p.get("type") or ("enum" if "enum" in p else "object")
        out[name] = f"{kind}{'*' if name in required else ''}"
    return out


def render_menu_prompt(menu_: Menu) -> str:
    """Function-calling-style tool list: one compact JSON definition per allowed tool."""
    lines = []
    for s in menu_.specs:
        lines.append(
            json.dumps(
                {"name": s.name, "description": s.description, "arguments": _signature(s)},
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)


SYSTEM = """You are the {role} agent of a data-analysis system, in the '{phase}' phase.
You can call ONLY the functions below (arguments marked * are required). Pick the function(s) that
best fit the situation. Reply with ONE JSON object and nothing else:
{{"calls": [{{"tool": "<function name>"}}, ...]}}
List up to {max_calls} calls in the order you would make them: the first is the call you make now,
the rest are your likely next steps. Do not invent functions.

FUNCTIONS
{tools}"""


def build_messages(case: ToolCase, menu_: Menu) -> list[Any]:
    system = SYSTEM.format(
        role=case.role,
        phase=case.phase.value,
        max_calls=MAX_CALLS,
        tools=render_menu_prompt(menu_),
    )
    return [SystemMessage(content=system), HumanMessage(content=f"SITUATION: {case.situation}")]


def prompt_tokens(case: ToolCase, menu_: Menu) -> int:
    return sum(DEFAULT_COUNTER.count(str(m.content)) for m in build_messages(case, menu_))


# -- policies ----------------------------------------------------------------------------------


@dataclass
class PolicyOutput:
    calls: list[str]
    raw: str = ""
    error: str | None = None


class Policy(Protocol):
    name: str

    def plan(self, case: ToolCase, menu: Menu) -> PolicyOutput: ...


class ScriptedPolicy:
    """Offline baseline. With ``script`` it replays a fixed trajectory per case id (an oracle for
    testing the scorer). Without, it is a lexical router: BM25 of the situation against each
    allowed tool's name and description, top tool first. It is deterministic, knows nothing
    about the gold answers and needs no model, so it is the floor an LLM policy must beat."""

    name = "scripted"

    def __init__(self, script: Mapping[str, Sequence[str]] | None = None, *, k: int = 1) -> None:
        self.script = {c: list(v) for c, v in script.items()} if script is not None else None
        self.k = k

    def plan(self, case: ToolCase, menu: Menu) -> PolicyOutput:
        if self.script is not None:
            return PolicyOutput(calls=list(self.script.get(case.id, [])))
        if not menu.specs:
            return PolicyOutput(calls=[])
        docs = [tokenize(f"{s.name.replace('_', ' ')} {s.description}") for s in menu.specs]
        weights: dict[str, float] = {}
        for t in tokenize(case.situation):
            weights[t] = weights.get(t, 0.0) + 1.0
        scores = BM25(docs).score(weights)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], menu.specs[i].name))
        return PolicyOutput(calls=[menu.specs[i].name for i in order[: self.k]])


def parse_calls(text: str) -> list[str]:
    """Tool names from a reply shaped ``{"calls": [{"tool": ...}]}`` (fenced or chatty is fine)."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start : end + 1])
    calls = data["calls"]
    if not isinstance(calls, list):
        raise ValueError("'calls' must be a list")
    out = []
    for c in calls[:MAX_CALLS]:
        name = c.get("tool") if isinstance(c, dict) else c
        if not isinstance(name, str):
            raise ValueError("each call needs a string 'tool'")
        out.append(name.strip())
    return out


class LlmPolicy:
    """One chat call per case. ``model`` is any LangChain chat model (``get_chat_model`` in the
    CLI, a scripted fake in tests)."""

    name = "llm"

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    def plan(self, case: ToolCase, menu: Menu) -> PolicyOutput:
        reply = self.model.invoke(build_messages(case, menu))
        raw = reply.content if isinstance(reply.content, str) else json.dumps(reply.content)
        try:
            return PolicyOutput(calls=parse_calls(raw), raw=raw[:500])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return PolicyOutput(calls=[], raw=raw[:500], error=f"unparseable reply: {exc}")


# -- scoring -----------------------------------------------------------------------------------


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class CaseScore(BaseModel):
    case_id: str
    role: str
    phase: str
    calls: list[str]
    first_ok: bool
    edit_distance: int
    similarity: float  # 1 - distance / max(len) against the nearest acceptable trajectory
    forbidden: list[str]
    outside_menu: list[str]
    menu_size: int
    prompt_tokens: int | None = None
    error: str | None = None


def score_case(
    case: ToolCase,
    out: PolicyOutput,
    menu_: Menu,
    *,
    tokens: int | None = None,
) -> CaseScore:
    calls = out.calls
    dist = min(edit_distance(calls, t) for t in case.trajectories())
    longest = max(
        max(len(calls), len(t)) for t in case.trajectories() if edit_distance(calls, t) == dist
    )
    allowed = set(menu_.names)
    return CaseScore(
        case_id=case.id,
        role=case.role,
        phase=case.phase.value,
        calls=calls,
        first_ok=bool(calls) and calls[0] in case.acceptable_first,
        edit_distance=dist,
        similarity=round(1 - dist / max(longest, 1), 4),
        forbidden=[c for c in calls if c in case.forbidden],
        outside_menu=[c for c in calls if c not in allowed],
        menu_size=len(menu_.names),
        prompt_tokens=tokens,
        error=out.error,
    )


class Summary(BaseModel):
    policy: str
    cases: int
    first_tool_accuracy: float
    mean_edit_distance: float
    mean_similarity: float
    exact_trajectory_rate: float
    forbidden_violation_rate: float  # cases with at least one forbidden call
    allowlist_violation_rate: float  # cases with at least one call outside the menu
    mean_menu_size: float
    max_menu_size: int
    mean_prompt_tokens: float | None = None
    max_prompt_tokens: int | None = None


def summarize(policy: str, scores: Sequence[CaseScore]) -> Summary:
    n = len(scores)
    if n == 0:
        raise ValueError("no scores")
    toks = [s.prompt_tokens for s in scores if s.prompt_tokens is not None]
    return Summary(
        policy=policy,
        cases=n,
        first_tool_accuracy=round(sum(s.first_ok for s in scores) / n, 4),
        mean_edit_distance=round(sum(s.edit_distance for s in scores) / n, 4),
        mean_similarity=round(sum(s.similarity for s in scores) / n, 4),
        exact_trajectory_rate=round(sum(s.edit_distance == 0 for s in scores) / n, 4),
        forbidden_violation_rate=round(sum(bool(s.forbidden) for s in scores) / n, 4),
        allowlist_violation_rate=round(sum(bool(s.outside_menu) for s in scores) / n, 4),
        mean_menu_size=round(sum(s.menu_size for s in scores) / n, 2),
        max_menu_size=max(s.menu_size for s in scores),
        mean_prompt_tokens=round(sum(toks) / len(toks), 1) if toks else None,
        max_prompt_tokens=max(toks) if toks else None,
    )


@dataclass
class EvalResult:
    summary: Summary
    scores: list[CaseScore] = field(default_factory=list)


def run_tool_selection(
    policy: Policy,
    cases: Sequence[ToolCase],
    registry: ToolRegistry | None = None,
) -> EvalResult:
    reg = registry or build_menu_registry()
    scores = []
    for case in cases:
        m = menu_for(reg, case.role, case.phase)
        try:
            out = policy.plan(case, m)
        except Exception as exc:  # a failing model call is a miss, not a crash of the eval
            out = PolicyOutput(calls=[], error=f"{type(exc).__name__}: {str(exc)[:200]}")
        scores.append(score_case(case, out, m, tokens=prompt_tokens(case, m)))
    return EvalResult(summarize(policy.name, scores), scores)


def check_cases(cases: Sequence[ToolCase], registry: ToolRegistry) -> list[str]:
    """Problems in the gold set itself (unknown tools, gold tools outside the menu)."""
    problems = []
    known = {s.name for s in registry.list()}
    for c in cases:
        allowed = set(menu(registry, c.role, c.phase))
        for t in {*c.acceptable_first, *(x for tr in c.trajectories() for x in tr)}:
            if t not in allowed:
                problems.append(f"{c.id}: gold tool '{t}' is not in the {c.role}/{c.phase} menu")
        if c.trajectory[0] not in c.acceptable_first:
            problems.append(f"{c.id}: trajectory does not start with an acceptable first tool")
        for t in c.forbidden:
            if t not in known:
                problems.append(f"{c.id}: forbidden tool '{t}' does not exist")
        if set(c.forbidden) & set(c.acceptable_first):
            problems.append(f"{c.id}: a tool is both acceptable and forbidden")
    return problems


# -- report ------------------------------------------------------------------------------------


def render_report(
    result: EvalResult, cases: Sequence[ToolCase], *, title: str | None = None
) -> str:
    s = result.summary
    by_id = {c.id: c for c in cases}
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = [
        f"# {title or 'Tool-selection eval'}: {s.policy} policy",
        "",
        f"Prompt version `{PROMPT_VERSION}`, {s.cases} cases. The policy sees only the tools "
        "allowed for the case's role and phase.",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| First-tool accuracy | {pct(s.first_tool_accuracy)} |",
        f"| Exact trajectory match | {pct(s.exact_trajectory_rate)} |",
        f"| Mean trajectory edit distance | {s.mean_edit_distance:.2f} |",
        f"| Mean trajectory similarity | {s.mean_similarity:.2f} |",
        f"| Forbidden-tool violations (cases) | {pct(s.forbidden_violation_rate)} |",
        f"| Allowlist violations (cases) | {pct(s.allowlist_violation_rate)} |",
        f"| Tools offered per case (mean / max) | {s.mean_menu_size:.1f} / {s.max_menu_size} |",
    ]
    if s.mean_prompt_tokens is not None:
        lines.append(
            f"| Prompt tokens, estimated (mean / max) | {s.mean_prompt_tokens:.0f} / "
            f"{s.max_prompt_tokens} |"
        )
    groups: dict[tuple[str, str], list[CaseScore]] = defaultdict(list)
    for sc in result.scores:
        groups[(sc.role, sc.phase)].append(sc)
    lines += [
        "",
        "## By role and phase",
        "",
        "| Role | Phase | Cases | First-tool | Similarity | Menu |",
        "|------|-------|-------|-----------|------------|------|",
    ]
    for (role, phase), grp in sorted(groups.items()):
        n = len(grp)
        lines.append(
            f"| {role} | {phase} | {n} | {pct(sum(g.first_ok for g in grp) / n)} | "
            f"{sum(g.similarity for g in grp) / n:.2f} | {grp[0].menu_size} |"
        )
    misses = [sc for sc in result.scores if not sc.first_ok or sc.forbidden or sc.outside_menu]
    lines += ["", "## Misses", ""]
    if not misses:
        lines.append("None.")
    else:
        lines += [
            "| Case | Got | Acceptable first | Notes |",
            "|------|-----|------------------|-------|",
        ]
        for sc in misses:
            c = by_id[sc.case_id]
            notes = []
            if sc.forbidden:
                notes.append("forbidden: " + ", ".join(sc.forbidden))
            if sc.outside_menu:
                notes.append("outside menu: " + ", ".join(sc.outside_menu))
            if sc.error:
                notes.append(sc.error)
            lines.append(
                f"| {sc.case_id} | {', '.join(sc.calls) or '(none)'} | "
                f"{', '.join(c.acceptable_first)} | {'; '.join(notes)} |"
            )
    return "\n".join(lines) + "\n"


# -- CLI ---------------------------------------------------------------------------------------


def build_llm_policy() -> LlmPolicy:  # pragma: no cover - needs a configured model
    from dataworker.config import Settings
    from dataworker.llm import InMemoryUsageRecorder, get_chat_model

    settings = Settings()
    if not settings.llm_model or settings.llm_api_key is None:
        raise SystemExit("--policy llm needs LLM_MODEL and LLM_API_KEY (see .env.example)")
    model = get_chat_model(
        settings, recorder=InMemoryUsageRecorder(), run_id="tool_selection", caller="tool_selection"
    )
    return LlmPolicy(model)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dataworker.eval.tool_selection")
    p.add_argument("--policy", choices=["scripted", "llm"], default="scripted")
    p.add_argument("--cases", type=Path, default=CASES_PATH)
    p.add_argument("--out", type=Path, help="write the markdown report here (default: stdout)")
    p.add_argument("--json", type=Path, dest="json_out", help="also write per-case scores as JSON")
    args = p.parse_args(argv)

    cases = load_cases(args.cases)
    registry = build_menu_registry()
    problems = check_cases(cases, registry)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    policy: Policy = ScriptedPolicy() if args.policy == "scripted" else build_llm_policy()
    result = run_tool_selection(policy, cases, registry)
    report = render_report(result, cases)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "summary": result.summary.model_dump(),
            "scores": [s.model_dump() for s in result.scores],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
