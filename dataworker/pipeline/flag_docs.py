"""Generated reference tables of `docs/core-agent.md`: pipeline flags, agent roles, event kinds.

    uv run python -m dataworker.pipeline.flag_docs            # print the tables
    uv run python -m dataworker.pipeline.flag_docs --write    # regenerate them in docs/core-agent.md
    uv run python -m dataworker.pipeline.flag_docs --check    # exit 1 when the doc is out of date

Where the text comes from:

* flags: the `PipelineConfig` fields (name, `PIPELINE_<NAME>` env var, default, `description`),
  plus `FLAG_NOTES` below, one hand-written line per field about what it changes and which doc
  covers it;
* agent roles: `ALLOWLIST` / `ORCHESTRATOR_ALLOWLIST` (tools), `ALLOWED_SECTIONS` (context
  whitelist) and `tier_for_caller` (model tier), all read from the code;
* event kinds: the string value of the code constants named in `EVENTS` (so a renamed kind
  changes the doc), plus hand-written emitter modules and payload keys.

`tests/pipeline/test_flag_docs.py` fails when the doc differs from this output, when a field has
no description or no note, or when a module-level event-kind constant is in neither `EVENTS` nor
`NOT_RUN_EVENTS`. A new flag therefore needs a `Field(description=...)` and a `FLAG_NOTES` line;
the doc itself is fixed by `--write`.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataworker.context.isolation import ALLOWED_SECTIONS, AgentType
from dataworker.llm.tiers import tier_for_caller
from dataworker.pipeline.config import PipelineConfig
from dataworker.tools.toolset import ALLOWLIST, ORCHESTRATOR_ALLOWLIST

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "core-agent.md"
PACKAGE = ROOT / "dataworker"
COMMAND = "uv run python -m dataworker.pipeline.flag_docs --write"

# -- flags ------------------------------------------------------------------------------------
# field -> what it changes / where it is documented (one line, hand-written)
FLAG_NOTES: dict[str, str] = {
    "fanout": "Execute runs investigators in parallel waves instead of the non-fan-out Execute node; orchestrator-fanout.md",
    "max_parallel_investigators": "Pool size of the fan-out; orchestrator-fanout.md",
    "orchestrator_tools": "A model-driven orchestrator with four dispatch tools schedules the fan-out; the wave scheduler is its fallback; orchestrator-fanout.md, tools.md",
    "orchestrator_max_turns": "Turn cap of the orchestrator loop per Execute pass; orchestrator-fanout.md",
    "investigator_resume": "Per-investigator checkpoints, so a resumed Execute continues an interrupted investigator; orchestrator-fanout.md",
    "stuck_detection": "Hint, then narrowed toolset, then stop for an investigator that repeats itself; investigator.md",
    "max_investigators_per_wave": "Investigators launched per wave; orchestrator-fanout.md",
    "investigator_timeout_s": "Wall-clock cap per investigator; orchestrator-fanout.md",
    "python_repair": "Failed execute_python and statistics calls get a repair loop and a static check; repair-loop.md, sandbox.md",
    "python_repair_max_attempts": "Attempt cap of that repair loop; repair-loop.md",
    "max_sql_calls": "Data queries per investigator (also its brief budget); agent-runs.md",
    "shared_cache": "Identical SQL of different investigators runs once per run; pipeline.md",
    "cache_max_entries": "Size of that cache; pipeline.md",
    "toolset": "Investigators get the 27-tool registry instead of 5 tools; tools.md",
    "tool_retrieval": "Each investigator sees only allowlist tools matching its task (`tool_narrowing` event); tools.md",
    "tool_retrieval_k": "How many tools tool_retrieval selects; tools.md",
    "scan_budget_bytes": "Run-wide cap on the estimated bytes scanned by investigator SQL; llm-queue-and-cost.md",
    "max_cost_usd": "Dollar budget: refuses model calls once spent, `cost_budget` event per phase; llm-queue-and-cost.md",
    "llm_max_concurrency": "Concurrency of the shared LLM call queue; llm-queue-and-cost.md",
    "llm_requests_per_minute": "Request rate limit of that queue; llm-queue-and-cost.md",
    "llm_tokens_per_minute": "Token rate limit of that queue; llm-queue-and-cost.md",
    "llm_queue_max_wait_s": "Longest wait in that queue; llm-queue-and-cost.md",
    "memory": "Approved workspace memory is retrieved into planner prompts (`memory_used` event); memory.md",
    "brief_memory": "Approved memories are added to investigator briefs; memory.md, agent-runs.md",
    "brief_memory_tokens": "Token budget of that brief section; memory.md",
    "reflect": "The Reflect phase proposes candidate memories for review; reflect.md",
    "retrieval_mode": "`hybrid` adds vector retrieval (RRF) to schema and memory retrieval; hybrid-retrieval.md",
    "verify_step": "Verify level 1: deterministic checks per finding; verification.md",
    "verify_finding": "Verify level 2: critic or verifier agent, when one is built; verification.md",
    "verify_report": "Verify level 3: audit of the report's figures against stored results; verification.md",
    "critic": "Builds the level 2 LLM critic; verification.md",
    "verifier_agent": "Builds the isolated verifier agent for level 2; verification.md",
    "plan_critique": "Checks and an LLM critique of the plan before Execute (`plan_critique` event); planning.md",
    "synthesis": "A grounded `## Answer` section (answer, key points, limits) on top of the final and partial reports; `synthesis_built` and `synthesis_fallback` events; synthesis.md",
    "plan_critique_rounds": "Revision cap of that critique; planning.md",
    "context_total_tokens": "Whole-prompt token budget of the Context Builder; context.md",
    "context_system_tokens": "Token budget of one prompt section; context.md",
    "context_objective_tokens": "Token budget of one prompt section; context.md",
    "context_metrics_tokens": "Token budget of one prompt section; context.md",
    "context_schema_tokens": "Token budget of one prompt section; context.md",
    "context_plan_tokens": "Token budget of one prompt section; context.md",
    "context_plan_node_tokens": "Token budget of one prompt section; context.md",
    "context_findings_tokens": "Token budget of one prompt section; context.md",
    "context_tool_results_tokens": "Token budget of one prompt section; context.md",
    "brief_schema_tokens": "Schema slice of an investigator brief; context.md, agent-runs.md",
    "context_memory_tokens": "Token budget of one prompt section; context.md",
    "context_reason_tokens": "Token budget of one prompt section; context.md",
    "context_scratchpad_tokens": "Token budget of the investigator's pinned scratchpad section; context.md, investigator.md",
    "scratchpad": "A `note` tool and a pinned, bounded scratchpad that compaction never digests; investigator.md, context.md",
    "context_last_k_tool_results": "Recent tool results a prompt may carry; context.md",
}


def _default(value: Any) -> str:
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def flag_rows(
    config: type[PipelineConfig] = PipelineConfig,
) -> list[tuple[str, str, str, str, str]]:
    prefix = str(config.model_config.get("env_prefix", ""))
    rows = []
    for name, field in config.model_fields.items():
        rows.append(
            (
                name,
                f"{prefix}{name}".upper(),
                _default(field.default),
                field.description or "",
                FLAG_NOTES.get(name, ""),
            )
        )
    return rows


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _link_docs(note: str) -> str:
    return re.sub(r"\b([a-z0-9-]+\.md)\b", r"[\1](\1)", note)


def render_flags() -> str:
    rows = [
        [f"`{n}`", f"`{env}`", f"`{d}`", desc, _link_docs(note)]
        for n, env, d, desc, note in flag_rows()
    ]
    return _table(
        ["Field", "Env var", "Default", "Description", "What it changes; where documented"], rows
    )


# -- agent roles ------------------------------------------------------------------------------
ROLES = ("orchestrator", "planner", "investigator", "verifier", "reporter", "synthesizer")
OTHER_CALLERS = ("clarifier", "plan_critic", "critic", "text2sql", "reflect", "synthesizer")


def role_tools(role: str) -> list[str]:
    table = {**ALLOWLIST, **ORCHESTRATOR_ALLOWLIST}
    return [name for name, allow in table.items() if role in allow.agents]


def render_roles() -> str:
    rows = []
    for role in ROLES:
        tools = role_tools(role)
        sections = sorted(ALLOWED_SECTIONS[AgentType(role)])
        rows.append(
            [
                f"`{role}`",
                ", ".join(f"`{t}`" for t in tools) or "none",
                ", ".join(f"`{s}`" for s in sections),
                f"`{tier_for_caller(role)}`",
            ]
        )
    return _table(["Role", "Tools (allowlist)", "Context sections (whitelist)", "Model tier"], rows)


def render_callers() -> str:
    rows = [[f"`{c}`", f"`{tier_for_caller(c)}`"] for c in OTHER_CALLERS]
    return _table(["Caller label", "Model tier"], rows)


# -- event kinds ------------------------------------------------------------------------------
@dataclass(frozen=True)
class EventDoc:
    refs: tuple[str, ...]  # "module:CONSTANT", the kind is the constant's value
    event_type: str
    emitted_by: tuple[str, ...]  # paths under dataworker/
    payload: str  # keys besides `kind`, hand-written


def _e(refs: str, event_type: str, emitted_by: str, payload: str) -> EventDoc:
    return EventDoc(tuple(refs.split()), event_type, tuple(emitted_by.split()), payload)


TR = "tool_result"
EVENTS: tuple[EventDoc, ...] = (
    _e(
        "dataworker.pipeline.events:EVENT_RUN_STARTED",
        TR,
        "pipeline/nodes.py pipeline/build.py",
        "objective",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_PIPELINE_CONFIGURED",
        TR,
        "pipeline/build.py",
        "every PipelineConfig field",
    ),
    _e("dataworker.pipeline.events:EVENT_SCHEMA_EXPLORED", TR, "pipeline/nodes.py", "tables"),
    _e("dataworker.pipeline.events:EVENT_ASSUMPTION", TR, "pipeline/nodes.py", "notes"),
    _e(
        "dataworker.pipeline.events:EVENT_VERIFIED",
        TR,
        "pipeline/nodes.py",
        "verdict, steps, rejected, empty_results, unreadable, critic, verifier, skipped_levels, "
        "repeated_sql (only when a retry re-ran a rejected query)",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_VERIFICATION_SKIPPED",
        TR,
        "pipeline/nodes.py",
        "level, reason",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_FINDING_DEDUPLICATED",
        TR,
        "pipeline/nodes.py",
        "dropped, kept, reason",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_FINAL_REPORT",
        TR,
        "pipeline/nodes.py",
        "report_kind, markdown, markdown_truncated",
    ),
    _e(
        "dataworker.pipeline.cost_wiring:EVENT_COST_BUDGET",
        TR,
        "pipeline/cost_wiring.py",
        "phase, spent_usd, max_usd, remaining_usd, status, by_tier, unpriced_models",
    ),
    _e(
        "dataworker.pipeline.cost_wiring:EVENT_COST_UNPRICED",
        TR,
        "pipeline/cost_wiring.py llm/cost.py",
        "model, caller, enforcement, max_usd",
    ),
    _e(
        "dataworker.context.events:EVENT_KIND_CONTEXT_BUILT",
        TR,
        "context/events.py investigator/graph.py",
        "agent, source, budget, total_tokens, truncated, compacted, dropped, excluded, sections (prompt) or original_tokens, kept_verbatim_messages, digested_* (history)",
    ),
    _e(
        "dataworker.planning.replan:EVENT_KIND_PLAN_SAVED",
        TR,
        "planning/node.py planning/critique.py",
        "rev, steps, replan",
    ),
    _e(
        "dataworker.planning.critique:EVENT_KIND_PLAN_CRITIQUE",
        TR,
        "planning/critique.py",
        "round, rounds, rev, verdict, critic, n_issues, by_kind, by_severity, issues, critic_error; error (verdict revise_failed)",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_SYNTHESIS_BUILT",
        TR,
        "pipeline/synthesis.py",
        "key_points, dropped_sentences, dropped, tokens, findings, confidence, model_confidence, confidence_ceiling, ceiling_rules, ceiling_inputs, fallback, partial",
    ),
    _e(
        "dataworker.pipeline.events:EVENT_SYNTHESIS_FALLBACK",
        TR,
        "pipeline/synthesis.py",
        "reason, findings, dropped_sentences",
    ),
    _e(
        "dataworker.planning.replan:EVENT_KIND_REPLAN",
        TR,
        "planning/replan.py",
        "trigger, reason, affected_step_ids, keep_findings, from_rev",
    ),
    _e(
        "dataworker.planning.replan:EVENT_KIND_REPLAN_BLOCKED",
        TR,
        "planning/replan.py",
        "trigger, blocked_by, rev",
    ),
    _e(
        "dataworker.agents.brief:EVENT_KIND_BRIEF",
        TR,
        "agents/brief.py",
        "prompt_version, agent_run_id, plan_step_ids, quality_score, quality_missing, schema_slice_ids, schema_tables, memory_ids, known_finding_ids, budget, counts",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_FAN_OUT_STARTED",
        TR,
        "orchestrator/fanout.py",
        "wave, step_ids, agent_run_ids, max_parallel, sub_budget, timeout_s, deferred",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_INVESTIGATOR_STARTED",
        TR,
        "orchestrator/fanout.py",
        "step_id, agent_run_id, invocation, budget",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_INVESTIGATOR_FINISHED",
        TR,
        "orchestrator/fanout.py",
        "step_id, agent_run_id, status, findings, tokens, error",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_INVESTIGATOR_CANCELLED",
        TR,
        "orchestrator/fanout.py",
        "step_id, agent_run_id, reason, status, started, interrupted, abandoned",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_COLLECTED",
        TR,
        "orchestrator/fanout.py",
        "steps, done, failed, findings, tokens",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_HYPOTHESIS_REFUTED",
        TR,
        "orchestrator/fanout.py",
        "hypothesis_id, steps",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_ORCH_STARTED",
        TR,
        "orchestrator/agent.py",
        "max_turns, tools, max_parallel, pool_tokens",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_ORCH_DECISION",
        TR,
        "orchestrator/agent.py",
        "turn, tool, args, reason, ok, code, message",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_ORCH_STOPPED",
        TR,
        "orchestrator/agent.py",
        "reason, turns, spawned, refusals, tokens, fallback, error",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_ORCH_CLARIFICATION",
        TR,
        "orchestrator/session.py",
        "question, status, phase",
    ),
    _e(
        "dataworker.orchestrator.fanout:EVENT_STEP_STOPPED_EARLY",
        TR,
        "orchestrator/fanout.py",
        "step_id, agent_run_id, stop_reason, findings, tokens, caveat",
    ),
    _e(
        "dataworker.investigator.stuck:EVENT_STUCK",
        TR,
        "investigator/graph.py investigator/stuck.py",
        "detector, rung, evidence, tool, pattern, narrowed_tools",
    ),
    _e(
        "dataworker.investigator.state:EVENT_FINALIZE_NUDGE",
        TR,
        "investigator/graph.py",
        "agent, step",
    ),
    _e(
        "dataworker.investigator.state:EVENT_WRAP_UP_HINT",
        TR,
        "investigator/graph.py",
        "agent, step, tokens_used, tokens_left",
    ),
    _e(
        "dataworker.investigator.scratchpad:EVENT_SCRATCHPAD_NOTE",
        TR,
        "investigator/scratchpad.py tools",
        "agent, note_kind, size, evicted, unverified, preview",
    ),
    _e(
        "dataworker.investigator.graph:EVENT_TOOL_NARROWING",
        TR,
        "investigator/graph.py tools/retrieval.py",
        "k, allowed, selected, retrieved, core, dropped, spec_tokens_before, spec_tokens_after",
    ),
    _e(
        "dataworker.execution.executor:EVENT_SQL_CACHE_HIT",
        TR,
        "execution/executor.py",
        "coalesced, artifact_id, normalized_sql",
    ),
    _e(
        "dataworker.repair.loop:EVENT_KIND_ATTEMPT dataworker.repair.python_repair:EVENT_KIND_ATTEMPT",
        TR,
        "repair/loop.py repair/python_repair.py",
        "index, class, error_code, outcome; sql_hash (SQL); tool, tokens, gate_class (Python)",
    ),
    _e(
        "dataworker.repair.loop:EVENT_KIND_ESCALATED",
        TR,
        "repair/loop.py",
        "reason, class, attempts",
    ),
    _e(
        "dataworker.verification.node:EVENT_KIND_VERIFICATION",
        TR,
        "verification/node.py",
        "finding_id, severity, l1, critic (verdict, reasons, caveats, guard, valid, prompt_version)",
    ),
    _e(
        "dataworker.verification.agent:EVENT_KIND_VERIFIER",
        TR,
        "verification/agent.py",
        "finding_id, severity, verdict, stop, reasons, differences, evidence_artifact_ids, agent_run_id, prompt_version, memory_veto, tokens_used, steps, sql_calls, call_tokens, tools_called, budget_tokens, budget_steps, wrapped_up, salvaged",
    ),
    _e(
        "dataworker.verification.memory_veto:EVENT_KIND_DEPRECATION",
        TR,
        "verification/memory_veto.py",
        "memory_id, finding_id, reason, workspace_id",
    ),
    _e(
        "dataworker.memory.manager:USED_KIND",
        TR,
        "memory/manager.py",
        "workspace_id, memories (id, kind, key, version)",
    ),
    _e(
        "dataworker.memory.manager:EVENT_KIND",
        TR,
        "memory/manager.py",
        "action, workspace_id, outcome, reason, memory_kind, key, content_sha256, memory_id, detail, actor",
    ),
    _e(
        "dataworker.memory.reflect:EVENT_KIND",
        TR,
        "memory/reflect.py pipeline/reflect.py",
        "prompt_version, workspace_id, llm_used, tokens, proposed, dropped_evidence_ids, dropped_llm_candidates, errors, decisions; failed, error",
    ),
    _e("dataworker.clarify.node:KIND_ASKED", "checkpoint", "clarify/node.py", "questions"),
    _e(
        "dataworker.clarify.node:KIND_RESOLVED",
        "checkpoint",
        "clarify/node.py",
        "clarified, interactive",
    ),
    _e(
        "dataworker.clarify.node:KIND_ASSUMED",
        "checkpoint",
        "clarify/node.py",
        "clarified, interactive",
    ),
    _e("dataworker.clarify.node:KIND_SKIPPED", "checkpoint", "clarify/node.py", "none"),
    _e(
        "dataworker.clarify.node:KIND_EXECUTE_ASKED",
        "checkpoint",
        "clarify/node.py",
        "round, question",
    ),
    _e(
        "dataworker.clarify.node:KIND_EXECUTE",
        "checkpoint",
        "clarify/node.py",
        "round, clarified, assumed",
    ),
)

# Module-level constants that look like event kinds but are not run events (or repeat a kind
# already listed under another module), so the completeness test does not ask for them.
NOT_RUN_EVENTS: frozenset[str] = frozenset(
    {
        "dataworker.agents.brief:EVENT_NODE_BRIEF",  # a node name, not a kind
        "dataworker.api.agent_tree:KIND_FAN_OUT_STARTED",  # the API reads these kinds
        "dataworker.api.agent_tree:KIND_COLLECTED",
        "dataworker.api.agent_tree:KIND_STARTED",
        "dataworker.api.agent_tree:KIND_FINISHED",
        "dataworker.eval.learning_curve:USED_KIND",  # the eval reads these kinds
        "dataworker.eval.learning_curve:ATTEMPT_KIND",
        "dataworker.pipeline.reflect:EVENT_VERIFICATION",  # the Reflect input reads these kinds
        "dataworker.pipeline.reflect:EVENT_REPAIR_ATTEMPT",
        "dataworker.pipeline.reflect:EVENT_REPAIR_ESCALATED",
        "dataworker.pipeline.memory:EVENT_COST_BUDGET",  # the Reflect signal collector reads these
        "dataworker.pipeline.memory:EVENT_DEPRECATION",
        "dataworker.pipeline.memory:EVENT_HYPOTHESIS_REFUTED",
        "dataworker.pipeline.memory:EVENT_INVESTIGATOR_FINISHED",
        "dataworker.pipeline.memory:EVENT_INVESTIGATOR_STARTED",
        "dataworker.pipeline.memory:EVENT_REPAIR_ATTEMPT",
        "dataworker.pipeline.memory:EVENT_STUCK",
    }
)


def event_kind(ref: str) -> str:
    module, attr = ref.split(":")
    value = getattr(importlib.import_module(module), attr)
    assert isinstance(value, str), f"{ref} is not a string"
    return value


def event_rows() -> list[tuple[str, str, str, str]]:
    rows = []
    for doc in EVENTS:
        kinds = {event_kind(r) for r in doc.refs}
        assert len(kinds) == 1, f"refs of one entry must agree: {doc.refs} -> {kinds}"
        rows.append((kinds.pop(), doc.event_type, ", ".join(doc.emitted_by), doc.payload))
    return rows


def render_events() -> str:
    rows = [
        [f"`{k}`", f"`{t}`", ", ".join(f"`{m}`" for m in by.split(", ")), payload]
        for k, t, by, payload in event_rows()
    ]
    return _table(
        ["Kind", "Event type", "Emitted by (under dataworker/)", "Payload keys besides `kind`"],
        rows,
    )


def kind_constants() -> dict[str, str]:
    """`module:NAME` -> value of every module-level string constant that names an event kind
    (`EVENT_*`, `KIND_*`, `*_KIND`, `USED_KIND`), found by reading the sources."""
    found: dict[str, str] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        module = module.removesuffix(".__init__")
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not (isinstance(target, ast.Name) and isinstance(node.value, ast.Constant)):
                continue
            name = target.id
            if not isinstance(node.value.value, str):
                continue
            if name.startswith(("EVENT_", "KIND_")) or name.endswith("_KIND"):
                found[f"{module}:{name}"] = node.value.value
    return found


# -- the document -----------------------------------------------------------------------------
BLOCKS = {
    "flags": render_flags,
    "roles": render_roles,
    "callers": render_callers,
    "events": render_events,
}


def _markers(name: str) -> tuple[str, str]:
    return f"<!-- BEGIN GENERATED: {name} -->", f"<!-- END GENERATED: {name} -->"


def splice(text: str, name: str, body: str) -> str:
    begin, end = _markers(name)
    if begin not in text or end not in text:
        raise SystemExit(f"{DOC}: markers for {name!r} are missing ({begin} ... {end})")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{begin}\n{body}\n{end}{tail}"


def extract(text: str, name: str) -> str:
    begin, end = _markers(name)
    return text.split(begin, 1)[1].split(end, 1)[0].strip("\n")


def render_doc(text: str) -> str:
    for name, render in BLOCKS.items():
        text = splice(text, name, render())
    return text


def stale_blocks(text: str) -> list[str]:
    return [name for name, render in BLOCKS.items() if extract(text, name) != render()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dataworker.pipeline.flag_docs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help=f"regenerate the tables in {DOC.name}")
    mode.add_argument("--check", action="store_true", help="exit 1 if the tables are out of date")
    args = parser.parse_args(argv)
    if args.write:
        DOC.write_text(render_doc(DOC.read_text()))
        return 0
    if args.check:
        stale = stale_blocks(DOC.read_text())
        if stale:
            print(f"{DOC} is out of date ({', '.join(stale)}); run: {COMMAND}", file=sys.stderr)
        return 1 if stale else 0
    for name, render in BLOCKS.items():
        print(f"## {name}\n\n{render()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
