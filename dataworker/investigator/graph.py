"""The investigator ReAct loop as a LangGraph subgraph. The only module of this package that
imports langgraph (tool/message glue stays in ``dataworker.tools.langgraph_adapter``).

    START -> model --tool calls--> tools --(stop condition?)--> END
               |  ^                  |
               |  +------ no -------+
               +--no tool calls--> END          (the reply is the final answer)

* ``model``: compacts old tool results if the history is over budget, calls the chat model that
  has only the tools visible to (agent, phase) bound, counts steps and tokens.
* ``tools``: the gateway-wrapped tool node. Every call goes through ``PolicyGateway``; results in
  the history are the gateway's capped summary + head + artifact id. Counts consecutive errors,
  collects findings recorded by ``record_finding``, then applies the stop condition.

The same compiled graph serves the multi-agent orchestrator (later, one invocation per ``Send``)
and single-agent mode (one invocation from the Execute node); see ``execute_node.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Sequence
from contextlib import nullcontext, suppress
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from dataworker.context.agent_contexts import build_scratchpad_context
from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.events import history_context_payload
from dataworker.db.models import EventType
from dataworker.events import (
    RUN_ID_KEY,
    EventCallbackHandler,
    EventSink,
    agent_scope,
    instrument_node,
    run_id_from_config,
)
from dataworker.events.tagging import current_agent_run_id
from dataworker.execution.cancel import checkpoint as cancel_checkpoint
from dataworker.execution.cancel import current_token
from dataworker.investigator import stuck as stuck_mod
from dataworker.investigator.compaction import (
    PINNED_KEY,
    TokenCounter,
    compact_messages_with_stats,
    estimate_tokens,
)
from dataworker.investigator.ledger import FindingsLedger
from dataworker.investigator.limits import SQL_CALL_TOOLS, SqlCallLimit
from dataworker.investigator.prompts import PROMPT_VERSION, render_system_prompt
from dataworker.investigator.scratchpad import (
    SCRATCHPAD_HINT,
    SCRATCHPAD_TITLE,
    Scratchpad,
    event_payload,
)
from dataworker.investigator.state import (
    EVENT_FINALIZE_NUDGE,
    EVENT_WRAP_UP_HINT,
    FINALIZE_NUDGE,
    WRAP_UP_HINT,
    InvestigatorConfig,
    InvestigatorResult,
    StopReason,
    decide_stop,
    wrap_up_due,
)
from dataworker.investigator.tools import NOTE, RECORD_FINDING, NoteArgs
from dataworker.orchestrator.state import FindingRef, merge_findings
from dataworker.tools.context import RunContext
from dataworker.tools.gateway import HookDenial, PolicyGateway
from dataworker.tools.langgraph_adapter import RunContextFor, make_tool_node, to_structured_tools
from dataworker.tools.results import ToolError, ToolErrorCode
from dataworker.tools.retrieval import DEFAULT_CORE, ToolRetriever, narrow_tools
from dataworker.tools.spec import Agent, Phase, ToolSpec

MODEL_NODE = "investigator.model"
TOOLS_NODE = "investigator.tools"
INVOCATION_KEY = "investigator_invocation"
TOOL_QUERY_KEY = "investigator_tool_query"


def checkpoint_thread(run_id: str, agent_run_id: str) -> str:
    """The checkpointer thread of one investigation: the run's own thread is `run_id`, this one
    is the investigator's alone, so resuming or discarding it never touches the run's."""
    return f"{run_id}:investigator:{agent_run_id}"


EVENT_TOOL_NARROWING = "tool_narrowing"
_STEP_STRIDE = 10_000
CANCELLED_CODE = "investigator_cancelled"


def cancel_hook(spec: ToolSpec, args: BaseModel, ctx: RunContext) -> HookDenial | None:
    """Gateway hook: once this investigator's cancel token is set, every further tool call is
    refused, so the calls of one model reply stop at the first cancelled one (checked between
    tool calls). The loop itself stops at the next checkpoint."""
    token = current_token()
    if token is None or not token.cancelled:
        return None
    return HookDenial(
        CANCELLED_CODE,
        "This investigation was cancelled.",
        repairable=False,
        hint="Stop now and give your final answer.",
    )


class InvestigatorState(TypedDict, total=False):
    """Small by design: the message list (tool results already capped) and a few counters."""

    messages: Annotated[list[AnyMessage], add_messages]
    findings: Annotated[list[FindingRef], merge_findings]
    steps: int
    tokens_used: int
    consecutive_errors: int
    tool_errors: int
    stop_reason: str | None
    final_answer: str | None
    # Stuck detection (only present with `InvestigatorConfig.stuck_detection`): the call log the
    # detectors read, the ladder rung reached, the hint (rung 1), the tools taken away for the
    # next turn (rung 2) and the caveat of the stop (rung 3).
    stuck_log: list[dict[str, Any]]
    stuck_rung: int
    stuck_hint: str | None
    stuck_narrow: list[str]
    stuck_caveat: str | None
    # Scratchpad (only with `InvestigatorConfig.scratchpad`): the notes as plain dicts (graph
    # state, so they are checkpointed with it and never part of the message list) and how many
    # notes this agent run wrote in all.
    scratchpad: list[dict[str, Any]]
    scratchpad_total: int
    # the finalize nudge was given (once per investigation)
    finalize_nudged: bool
    # the wrap-up hint was given (once per investigation) and the artifacts of the data-reading
    # calls that succeeded (capped, oldest first)
    wrapped_up: bool
    artifact_ids: list[str]


def _invocation(config: RunnableConfig) -> int:
    return int((config.get("configurable") or {}).get(INVOCATION_KEY, 0))


def _step(config: RunnableConfig) -> int:
    return int((config.get("metadata") or {}).get("langgraph_step", 0))


def _text(msg: AIMessage) -> str:
    return msg.content if isinstance(msg.content, str) else json.dumps(msg.content)


def _reply_tokens(reply: AIMessage, sent: list[Any], count: TokenCounter) -> int:
    usage = reply.usage_metadata
    if usage:
        return int(usage.get("total_tokens") or usage["input_tokens"] + usage["output_tokens"])
    return count([*sent, reply])  # provider reported nothing: fall back to the estimate


class Investigator:
    """A compiled investigator graph plus the way to run it.

    With a `checkpointer` (`PIPELINE_INVESTIGATOR_RESUME`) the graph checkpoints after every
    node on a thread of its own (`checkpoint_thread`), and `run` with the same agent run id
    continues from the last node instead of starting over (see `run`).
    Without one (the default) nothing is checkpointed and a re-run starts from the first message.
    """

    def __init__(
        self,
        graph: Any,
        config: InvestigatorConfig,
        phase: Phase,
        sql_limit: SqlCallLimit | None = None,
        *,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        scratch: FindingsLedger | None = None,
    ) -> None:
        self.graph = graph
        self.config = config
        self.phase = phase
        self._sql = sql_limit or SqlCallLimit(config.max_sql_calls)
        self._saver = checkpointer
        self._scratch = scratch

    def run(
        self,
        task: str,
        *,
        run_id: str,
        invocation: int = 0,
        agent_run_id: str | None = None,
        initial_messages: Sequence[AnyMessage] | None = None,
        tool_query: str | None = None,
    ) -> InvestigatorResult:
        """Run one investigation. ``invocation`` must differ between runs of the same run id
        (it scopes event idempotency keys) and be stable when the same one is replayed.

        ``agent_run_id`` tags every event of this investigation (see ``events.agent_scope``).
        ``initial_messages`` (off by default) replaces the single task message, e.g. with a
        context built from a brief (``dataworker.agents.brief``); ``task`` is then ignored.

        With a checkpointer, a run whose agent run id has a checkpoint is resumed: an
        interrupted one continues from its last node (the model calls and tool results before it
        are not repeated, and the step / token counters in the checkpoint keep counting, so a
        resume cannot spend its budget twice); one that had finished returns its stored result
        without a model call. A checkpoint whose findings are missing from the scratch ledger
        (it lived in the dead process) is dropped and the investigation starts again."""
        self._sql.reset()  # one instance serves one investigation at a time
        cfg: RunnableConfig = {
            "configurable": {
                "thread_id": run_id,
                INVOCATION_KEY: invocation,
                TOOL_QUERY_KEY: tool_query or "",
            },
            "recursion_limit": 2 * self.config.max_steps + 6,
        }
        first: list[AnyMessage] = (
            list(initial_messages)
            if initial_messages is not None
            else [HumanMessage(task[: self.config.max_task_chars])]
        )
        try:
            with agent_scope(agent_run_id) if agent_run_id is not None else nullcontext():
                if self._saver is None:
                    out = self.graph.invoke({"messages": first}, cfg)
                else:
                    thread = checkpoint_thread(run_id, agent_run_id or f"inv{invocation}")
                    cfg["configurable"]["thread_id"] = thread
                    cfg["configurable"][RUN_ID_KEY] = run_id  # events and cancel checks key on it
                    out = self._invoke_resumable(first, cfg, thread, run_id)
        finally:
            if self.config.stuck_detection:
                stuck_mod.STUCK.clear(run_id, agent_run_id or "")
        if self.config.scratchpad and self._saver is not None and out.get("scratchpad"):
            # the notes die with the agent run: do not leave them in the stored final state
            with suppress(Exception):
                self.graph.update_state(cfg, {"scratchpad": []})
        return InvestigatorResult(
            findings=out.get("findings", []),
            stop_reason=StopReason(out["stop_reason"]),
            steps=out.get("steps", 0),
            tokens_used=out.get("tokens_used", 0),
            tool_errors=out.get("tool_errors", 0),
            sql_calls=self._sql.used,
            final_answer=out.get("final_answer"),
            artifact_ids=list(out.get("artifact_ids") or []),
            prompt_version=PROMPT_VERSION,
            stuck_caveat=out.get("stuck_caveat"),
            scratchpad_notes=out.get("scratchpad_total", 0),
        )

    def _invoke_resumable(
        self, first: list[AnyMessage], cfg: RunnableConfig, thread: str, run_id: str
    ) -> dict[str, Any]:
        snap = self.graph.get_state(cfg)
        stored: dict[str, Any] = dict(snap.values or {})
        if stored and not self._recoverable(stored, run_id):
            self._forget(thread)  # findings that cannot be rebuilt: start again, cleanly
            stored = {}
        if stored and snap.next:  # interrupted: continue from the node that did not finish
            self._sql.restore(_sql_calls_made(stored.get("messages", [])))
            out: dict[str, Any] = self.graph.invoke(None, cfg)
            return out
        if stored and stored.get("stop_reason"):  # finished, the caller died before collecting
            self._sql.restore(_sql_calls_made(stored.get("messages", [])))
            return stored
        if stored:  # a checkpoint that is neither running nor finished: not trustworthy
            self._forget(thread)
        out = self.graph.invoke({"messages": first}, cfg)
        return out

    def _recoverable(self, stored: dict[str, Any], run_id: str) -> bool:
        refs: list[FindingRef] = stored.get("findings", [])
        if not refs:
            return True
        return self._scratch is not None and all(
            self._scratch.get(run_id, r.id) is not None for r in refs
        )

    def _forget(self, thread: str) -> None:
        assert self._saver is not None
        self._saver.delete_thread(thread)  # the thread is this investigation's alone


def _sql_calls_made(messages: Sequence[AnyMessage]) -> int:
    """Data-reading tool calls in a stored history (refused ones included: the cap stays tight)."""
    return sum(1 for m in messages if isinstance(m, ToolMessage) and m.name in SQL_CALL_TOOLS)


def build_investigator(
    model: BaseChatModel,
    gateway: PolicyGateway,
    ctx_for: RunContextFor,
    *,
    sink: EventSink,
    phase: Phase = Phase.EXECUTE,
    agent: str = Agent.INVESTIGATOR,
    config: InvestigatorConfig | None = None,
    cancel_check: Callable[[str], bool] | None = None,
    count_tokens: TokenCounter = estimate_tokens,
    tool_retrieval_k: int | None = None,
    tool_core: Collection[str] = DEFAULT_CORE,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    scratch_ledger: FindingsLedger | None = None,
    context_budgets: ContextBudgets = DEFAULT_BUDGETS,
) -> Investigator:
    """Compile the subgraph. ``model`` should be a ``ManagedChatModel`` (retry + usage); it only
    needs ``bind_tools``. The model is bound to the tools visible to (agent, phase) and nothing
    else; the gateway re-checks every call regardless.

    ``tool_retrieval_k`` (off when None, the default) narrows that set per investigation to the
    top-k tools for the task text (see ``dataworker.tools.retrieval``) plus ``tool_core``; the
    result is always a subset of the allowlist, and the narrowing is logged as an event.

    ``checkpointer`` (off when None, the default: ``checkpointer=False``, nothing is stored)
    makes the investigation resumable: it is compiled with the run's checkpointer and runs on a
    thread of its own, so ``Investigator.run`` continues an interrupted investigation of the same
    agent run from its last node. ``scratch_ledger`` is where its ``record_finding`` calls went:
    a checkpoint that holds findings missing from it (the process that wrote them is gone) is
    not resumed.

    ``cfg.scratchpad`` (off by default) renders the notes of the ``note`` tool as a pinned section
    of every model call, built by the Context Builder under ``context_budgets.scratchpad``."""
    cfg = config or InvestigatorConfig()
    # The SQL-call cap is per investigator: a private copy of the (possibly shared) gateway.
    sql_limit = SqlCallLimit(cfg.max_sql_calls)
    gateway = gateway.with_hooks(cancel_hook, sql_limit)
    system = SystemMessage(
        render_system_prompt(phase=phase.value, max_steps=cfg.max_steps, scratchpad=cfg.scratchpad)
    )
    all_tools = to_structured_tools(gateway, agent, phase, ctx_for)
    bound = model.bind_tools(all_tools)
    can_record = any(t.name == RECORD_FINDING for t in all_tools)  # else "no finding" is no defect
    retriever = ToolRetriever(gateway.visible_tools(agent, phase)) if tool_retrieval_k else None
    narrowed: dict[tuple[str, int, str], tuple[Any, set[str]]] = {}

    def current(state: InvestigatorState, config: RunnableConfig) -> tuple[Any, set[str] | None]:
        """The chat model bound to the allowlist, or to allowlist ∩ top-k for this task, and the
        names it is bound to (None: all of them)."""
        if not tool_retrieval_k or retriever is None:
            return bound, None
        first = next((m for m in state.get("messages", []) if isinstance(m, HumanMessage)), None)
        content = first.content if first is not None else ""
        query = content if isinstance(content, str) else json.dumps(content)
        # The step's question and hypothesis, when the caller gave them: the full first message
        # also carries the schema slice and standing rules, which drown out words like "model".
        override = str((config.get("configurable") or {}).get(TOOL_QUERY_KEY) or "").strip()
        query = override or query
        run_id = run_id_from_config(config)
        key = (run_id, _invocation(config), query)
        if key not in narrowed:
            allowed = gateway.visible_tools(agent, phase)
            result = narrow_tools(
                allowed, query, tool_retrieval_k, core=tool_core, retriever=retriever
            )
            keep = set(result.names)
            narrowed[key] = (model.bind_tools([t for t in all_tools if t.name in keep]), keep)
            with suppress(Exception):  # telemetry never breaks a run
                sink.emit(
                    run_id,
                    EventType.TOOL_RESULT,
                    node=agent,
                    payload=result.event_payload(),
                    idempotency_key=f"{run_id}:inv{_invocation(config)}:{EVENT_TOOL_NARROWING}",
                )
        return narrowed[key]

    def model_for(state: InvestigatorState, config: RunnableConfig) -> Any:
        base, names = current(state, config)
        away = set(state.get("stuck_narrow") or ())  # rung 2: one turn without these tools
        if not away:
            return base
        keep = [t for t in all_tools if (names is None or t.name in names) and t.name not in away]
        # record_finding is never taken away, so the investigator can always conclude
        return model.bind_tools(keep) if keep else base

    run_tools = make_tool_node(gateway, agent, phase, ctx_for)

    def pad_of(state: InvestigatorState) -> Scratchpad:
        return Scratchpad.from_state(
            state.get("scratchpad"),
            state.get("scratchpad_total"),
            max_entries=cfg.scratchpad_max_entries,
            max_tokens=cfg.scratchpad_max_tokens,
        )

    def pinned_notes(state: InvestigatorState) -> list[HumanMessage]:
        """The scratchpad as a pinned section (empty without notes or with the flag off). It is
        rendered here from the state, after compaction, so compaction never sees it."""
        if not cfg.scratchpad:
            return []
        items = pad_of(state).items()
        if not items:
            return []
        built = build_scratchpad_context(
            items, title=SCRATCHPAD_TITLE, hint=SCRATCHPAD_HINT, budgets=context_budgets
        )
        return [
            HumanMessage(m.content, additional_kwargs={PINNED_KEY: True}) for m in built.messages
        ]

    def scratch_round(
        state: InvestigatorState, last: AIMessage, out: list[ToolMessage], config: RunnableConfig
    ) -> dict[str, Any]:
        """Fold this round's successful `note` calls into the scratchpad of the state (a
        replayed call changes nothing) and log each one: kind, size, who was evicted."""
        calls = {tc["id"]: tc["args"] for tc in last.tool_calls}
        pad = pad_of(state)
        changed = False
        for m in out:
            if m.name != NOTE or m.status == "error" or m.tool_call_id not in calls:
                continue
            try:
                args = NoteArgs.model_validate(calls[m.tool_call_id])
                verdict = json.loads(str(m.content))["data"]
            except (ValueError, KeyError, TypeError):
                continue
            outcome = pad.add(
                args.kind, args.text, args.refs, unverified=bool(verdict.get("unverified"))
            )
            if outcome.note is None:
                continue
            changed = True
            with suppress(Exception):  # telemetry never breaks a run
                sink.emit(
                    run_id_from_config(config),
                    EventType.TOOL_RESULT,
                    node=TOOLS_NODE,
                    payload=event_payload(outcome, agent=agent),
                )
        if not changed:
            return {}
        return {"scratchpad": pad.to_state(), "scratchpad_total": pad.total}

    def model_node(state: InvestigatorState, config: RunnableConfig) -> dict[str, Any]:
        cancel_checkpoint()  # before building the prompt and before the LLM call
        history = state.get("messages", [])
        wrap: HumanMessage | None = None
        if (
            can_record
            and not state.get("findings")
            and not state.get("wrapped_up")
            and wrap_up_due(
                steps=state.get("steps", 0), tokens_used=state.get("tokens_used", 0), config=cfg
            )
        ):
            wrap = HumanMessage(WRAP_UP_HINT)
            history = [*history, wrap]
        pre: list[HumanMessage] = [wrap] if wrap is not None else []
        compacted, stats = compact_messages_with_stats(
            history,
            budget_tokens=cfg.compaction_budget_tokens,
            keep_last=cfg.keep_last_messages,
            keep_last_turns=cfg.keep_last_turns,
            count_tokens=count_tokens,
            enforce_budget=cfg.compaction_enforce_budget,
        )
        if stats.changed or stats.over_budget:
            with suppress(Exception):  # telemetry never breaks a run
                sink.emit(
                    run_id_from_config(config),
                    EventType.TOOL_RESULT,
                    node=MODEL_NODE,
                    payload=history_context_payload(stats, agent=agent),
                )
        # Same id => add_messages replaces the stored message, so state shrinks too.
        replaced = [new for old, new in zip(history, compacted, strict=True) if new is not old]
        hint = state.get("stuck_hint")
        sent: list[Any] = [
            SystemMessage(f"{system.content}\n\n{hint}") if hint else system,
            *pinned_notes(state),
            *compacted,
        ]
        handler = EventCallbackHandler(
            sink,
            run_id_from_config(config),
            MODEL_NODE,
            _invocation(config) * _STEP_STRIDE + _step(config),
        )
        reply = model_for(state, config).invoke(
            sent, merge_configs(config, {"callbacks": [handler]})
        )
        if not isinstance(reply, AIMessage):
            raise TypeError(f"chat model returned {type(reply).__name__}, expected AIMessage")
        update: dict[str, Any] = {
            "messages": [*replaced, *pre, reply],
            "steps": state.get("steps", 0) + 1,
            "tokens_used": state.get("tokens_used", 0) + _reply_tokens(reply, sent, count_tokens),
        }
        if wrap is not None:
            update["wrapped_up"] = True
            with suppress(Exception):  # telemetry never breaks a run
                run_id = run_id_from_config(config)
                sink.emit(
                    run_id,
                    EventType.TOOL_RESULT,
                    node=MODEL_NODE,
                    payload={
                        "kind": EVENT_WRAP_UP_HINT,
                        "agent": agent,
                        "step": state.get("steps", 0) + 1,
                        "tokens_used": state.get("tokens_used", 0),
                        "tokens_left": max(0, cfg.max_tokens - state.get("tokens_used", 0)),
                    },
                    idempotency_key=f"{run_id}:{current_agent_run_id() or ''}:"
                    f"inv{_invocation(config)}:{EVENT_WRAP_UP_HINT}",
                )
        if state.get("stuck_narrow"):
            update["stuck_narrow"] = []  # the tools come back after this one turn
        if not (reply.tool_calls or reply.invalid_tool_calls):
            if can_record and not state.get("findings"):
                if (
                    cfg.finalize_nudge
                    and not state.get("finalize_nudged")
                    and decide_stop(
                        steps=update["steps"],
                        tokens_used=update["tokens_used"],
                        consecutive_errors=0,
                        config=cfg,
                    )
                    is None
                ):
                    # no finding yet: one more turn to record one before the stop is accepted
                    update["messages"] = [*replaced, *pre, reply, HumanMessage(FINALIZE_NUDGE)]
                    update["finalize_nudged"] = True
                    with suppress(Exception):  # telemetry never breaks a run
                        run_id = run_id_from_config(config)
                        sink.emit(
                            run_id,
                            EventType.TOOL_RESULT,
                            node=MODEL_NODE,
                            payload={
                                "kind": EVENT_FINALIZE_NUDGE,
                                "agent": agent,
                                "step": update["steps"],
                            },
                            idempotency_key=f"{run_id}:{current_agent_run_id() or ''}:"
                            f"inv{_invocation(config)}:{EVENT_FINALIZE_NUDGE}",
                        )
                    return update
                update["stop_reason"] = StopReason.NO_FINDING.value
            else:
                update["stop_reason"] = StopReason.FINAL_ANSWER.value
            update["final_answer"] = _text(reply)
        return update

    def tools_node(state: InvestigatorState, config: RunnableConfig) -> dict[str, Any]:
        cancel_checkpoint()  # before any tool of this reply runs
        last = state.get("messages", [None])[-1]
        assert isinstance(last, AIMessage)
        out: list[ToolMessage] = list(run_tools(dict(state), config)["messages"])
        cancel_checkpoint()  # a call that was interrupted must not look like a normal result
        # A malformed call still needs an answer or the provider rejects the next request.
        for bad in last.invalid_tool_calls:
            err = ToolError(
                tool=str(bad.get("name") or "unknown")[:64],
                call_id=bad.get("id") or "invalid",
                code=ToolErrorCode.INVALID_ARGUMENTS.value,
                message="The tool call arguments were not valid JSON.",
                repairable=True,
                hint="Send a JSON object matching the tool's parameter schema.",
            )
            out.append(
                ToolMessage(
                    content=err.render(gateway.max_result_bytes),
                    tool_call_id=bad.get("id") or "invalid",
                    name=str(bad.get("name") or "unknown"),
                    status="error",
                )
            )
        consecutive = state.get("consecutive_errors", 0)
        errors = 0
        findings: list[FindingRef] = []
        artifacts = list(state.get("artifact_ids") or [])
        for m in out:
            if m.status == "error":
                consecutive += 1
                errors += 1
            else:
                consecutive = 0
                if m.name in SQL_CALL_TOOLS:
                    artifacts += [a for a in _artifact_ids(m) if a not in artifacts]
                if m.name == RECORD_FINDING and (ref := _finding_ref(m)) is not None:
                    findings.append(ref)
        reason = decide_stop(
            steps=state.get("steps", 0),
            tokens_used=state.get("tokens_used", 0),
            consecutive_errors=consecutive,
            config=cfg,
        )
        extra: dict[str, Any] = {}
        if cfg.stuck_detection:
            extra = stuck_round(state, last, out, config, hard_stop=reason is not None)
            if extra.get("stuck_rung") == stuck_mod.MAX_RUNG and reason is None:
                reason = decide_stop(
                    steps=state.get("steps", 0),
                    tokens_used=state.get("tokens_used", 0),
                    consecutive_errors=consecutive,
                    config=cfg,
                    stuck=True,
                )
        if cfg.scratchpad:
            extra = {**extra, **scratch_round(state, last, out, config)}
        return {
            "messages": out,
            "findings": findings,
            "consecutive_errors": consecutive,
            "tool_errors": state.get("tool_errors", 0) + errors,
            "artifact_ids": artifacts[-MAX_ARTIFACT_IDS:],
            "stop_reason": reason.value if reason else None,
            **extra,
        }

    def stuck_round(
        state: InvestigatorState,
        last: AIMessage,
        out: list[ToolMessage],
        config: RunnableConfig,
        *,
        hard_stop: bool,
    ) -> dict[str, Any]:
        """Log this round's calls, run the detectors and climb one rung of the ladder if one
        fires (a hard cap that stops the loop anyway is left to report itself)."""
        prior = list(state.get("stuck_log") or [])
        log = (prior + stuck_mod.records_from_round(last, out, prior))[-stuck_mod.MAX_LOG :]
        update: dict[str, Any] = {"stuck_log": log}
        run_id = run_id_from_config(config)
        who = current_agent_run_id() or ""
        det = (
            None
            if hard_stop
            else stuck_mod.detect(
                log,
                repeat_n=cfg.stuck_repeat_n,
                error_n=cfg.stuck_error_n,
                no_progress_k=cfg.stuck_no_progress_k,
                oscillation_len=cfg.stuck_oscillation_len,
            )
        )
        if det is None:
            stuck_mod.STUCK.clear(run_id, who)
            return update
        rung = min(state.get("stuck_rung", 0) + 1, stuck_mod.MAX_RUNG)
        update["stuck_rung"] = rung
        narrowed_away: list[str] = []
        if rung == 1:
            update["stuck_hint"] = stuck_mod.corrective_hint(log, det)
        elif rung == 2:
            narrowed_away = [det.tool] if det.tool != RECORD_FINDING else []
            update["stuck_narrow"] = narrowed_away
        else:
            update["stuck_caveat"] = stuck_mod.stuck_caveat(log, det)
        stuck_mod.STUCK.mark(run_id, who, det.detector, rung)
        with suppress(Exception):  # telemetry never breaks a run
            sink.emit(
                run_id,
                EventType.TOOL_RESULT,
                node=TOOLS_NODE,
                payload=stuck_mod.event_payload(det, rung, narrowed=narrowed_away),
                idempotency_key=f"{run_id}:{who}:inv{_invocation(config)}:"
                f"{stuck_mod.EVENT_STUCK}:{rung}",
            )
        return update

    def after_model(state: InvestigatorState) -> str:
        if state.get("stop_reason"):
            return END
        # a reply with no tool calls that was not accepted as the end: the nudge is next
        return (
            MODEL_NODE
            if isinstance(state.get("messages", [None])[-1], HumanMessage)
            else TOOLS_NODE
        )

    def after_tools(state: InvestigatorState) -> str:
        return END if state.get("stop_reason") else MODEL_NODE

    def wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        return instrument_node(
            name,
            fn,
            sink,
            cancel_check=cancel_check,
            key_scope=lambda c: f"inv{_invocation(c)}",
        )

    g = StateGraph(InvestigatorState)
    g.add_node(MODEL_NODE, wrap(MODEL_NODE, model_node))
    g.add_node(TOOLS_NODE, wrap(TOOLS_NODE, tools_node))
    g.add_edge(START, MODEL_NODE)
    g.add_conditional_edges(MODEL_NODE, after_model, [TOOLS_NODE, MODEL_NODE, END])
    g.add_conditional_edges(TOOLS_NODE, after_tools, [MODEL_NODE, END])
    # checkpointer=False: never inherit the orchestrator's checkpointer when invoked from a node.
    # By default an investigation is short and is re-run from its start after a crash; its
    # durable outputs are the ledger and the event log. With `checkpointer` (the resume flag) it
    # is compiled with the run's saver instead.
    compiled = g.compile(checkpointer=checkpointer if checkpointer is not None else False)
    return Investigator(
        compiled, cfg, phase, sql_limit, checkpointer=checkpointer, scratch=scratch_ledger
    )


_ARTIFACT_IDS = re.compile(r'"artifact_ids"\s*:\s*\[([^\]]*)\]')
MAX_ARTIFACT_IDS = 20


def _artifact_ids(msg: ToolMessage) -> list[str]:
    """Artifact ids of a successful tool result (also from a result the gateway cut short)."""
    text = str(msg.content)
    try:
        ids = json.loads(text).get("artifact_ids")
        if isinstance(ids, list):
            return [str(i) for i in ids if i]
    except (ValueError, AttributeError):
        pass
    m = _ARTIFACT_IDS.search(text)
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def _finding_ref(msg: ToolMessage) -> FindingRef | None:
    try:
        data = json.loads(str(msg.content))["data"]
        claim = data.get("claim")
        if not isinstance(claim, str) or not claim:
            return None
        return FindingRef(id=data["finding_id"], claim=claim)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
