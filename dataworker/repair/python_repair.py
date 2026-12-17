"""Repair loop for ``execute_python`` and the statistics tools (flag ``PIPELINE_PYTHON_REPAIR``).

WHY at the gateway: every repair attempt must be a real tool call. Wrapping ``PolicyGateway.call``
means each attempt passes the allowlist, the argument schema, the call budgets and hooks (cancel,
per-tool limits), is charged to the run, and leaves its own ``tool_call``/``tool_result`` events;
the investigator never sees the intermediate failures, only the final outcome (success after
repair, or the last error). The model that writes the fix is built by the pipeline's model
factory, so its calls go through the LLM queue and the cost meter's admission like any other.

What the repair model sees, and nothing else: the code (or the tool arguments), the classified
error with a trimmed, redacted traceback (no host paths, secrets masked, quoted values hidden),
and the input artifact schema (column names and dtypes, never rows).

What it can never do: skip the AST gate (``sandbox/classify.py:check_code``, re-run on every
candidate, then again by the tool handler), repeat code it already tried, or retry a policy
violation, timeout or memory failure. See ``docs/sandbox.md``.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import re
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any

import polars as pl
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from dataworker.db.models import EventType
from dataworker.events.payload import default_redact
from dataworker.events.sink import EventSink
from dataworker.execution.artifacts import ArtifactStore, LocalArtifactStore
from dataworker.llm.errors import CostBudgetExceeded
from dataworker.repair.loop import RepairBudget, _message_text, _tokens
from dataworker.sandbox.base import ErrorKind
from dataworker.sandbox.classify import (
    FailureClassification,
    PythonFailure,
    check_code,
    classification,
    classify_python_failure,
    gate_class,
)
from dataworker.tools.gateway import PolicyGateway
from dataworker.tools.masking import DEFAULT_MASKER, Masker
from dataworker.tools.results import ToolError, ToolOutcome, ToolResult
from dataworker.tools.stats_tools import TOOL_NAMES as STATS_TOOLS

PYTHON_TOOL = "execute_python"
REPAIR_NODE = "python_repair"
EVENT_KIND_ATTEMPT = "repair_attempt"
PYTHON_REPAIR_CALLER = "investigator.python_repair"  # investigator tier, own usage label
DEFAULT_MAX_ATTEMPTS = 2
MAX_CODE_CHARS = 8_000  # the execute_python argument limit
MAX_TRACE_CHARS = 1_500
MAX_COLUMNS_PER_INPUT = 60

# Attempt outcomes (the ``outcome`` field of the ``repair_attempt`` event).
SUCCESS = "success"
FAILED = "failed"
NOT_REPAIRABLE = "not_repairable"
GATE_REJECTED = "gate_rejected"
REPEATED = "repeated"
NO_CANDIDATE = "no_candidate"
BUDGET = "budget"
MODEL_ERROR = "model_error"
REFUSED = "refused"

_SANDBOX_CODES: dict[str, ErrorKind] = {
    "python_error": ErrorKind.RUNTIME_ERROR,
    "python_timeout": ErrorKind.TIMEOUT,
    "python_oom": ErrorKind.OOM,
    "python_output_too_large": ErrorKind.OUTPUT_TOO_LARGE,
    "python_policy_violation": ErrorKind.POLICY_VIOLATION,
    "python_cancelled": ErrorKind.CANCELLED,
    "sandbox_unavailable": ErrorKind.BACKEND_UNAVAILABLE,
}
_STATS_CODES = {"unknown_column", "invalid_column_type", "invalid_data", "invalid_arguments"}
_GATEWAY_SCHEMA_PREFIXES = ("Invalid arguments", "Arguments ")
_REFUSALS_OF_THE_CANDIDATE = {"invalid_arguments", "args_too_large"}

_UNIX_PATH = re.compile(r"(?<![\w.])/(?:[\w.@+~-]+/)+[\w.@+~-]*")
_WIN_PATH = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s'\"]+\\)*[^\\\s'\"]*")
_VALUE_LIST = re.compile(r"(\bvalues?:?\s*)\[[^\]]*\]", re.IGNORECASE)
_VALUE_QUOTED = re.compile(r"(\b(?:value|values|input|string|literal)\b[: ]+)([\"'])[^\"']*\2")
_FENCE_PY = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_JSON = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT_PYTHON = (
    "You repair Python (polars) code for a read-only data analysis sandbox. Reply with the "
    "complete corrected program in one ```python fenced block and nothing else. `inputs['name']` "
    "is a polars DataFrame, `pl` is already imported, results go through save_table(name, df), "
    "save_json(name, obj) or outputs/name.png. Use only polars and the standard library. Never "
    "use files, network, subprocesses, eval/exec, or introspection. Keep the program's purpose "
    "and change as little as possible."
)
SYSTEM_PROMPT_STATS = (
    "You repair the arguments of a statistics tool call. Reply with one JSON object in a ```json "
    "fenced block and nothing else: the corrected arguments, same keys as the failed call. Keep "
    "artifact_id unchanged. Use only column names that exist in the schema, with a suitable "
    "dtype, and change as little as possible."
)


# -- sanitising what the model sees -------------------------------------------------------------


_QUOTED = re.compile(r"""(?P<q>['"`])(?P<body>(?:(?!(?P=q))[^\n]){0,200})(?P=q)""")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,63}")
# A quoted token is a name (kept: a fix needs it) after these words, or when it is a column of
# the input schema; any other quoted text may be a cell value and is hidden.
_NAME_CONTEXT = re.compile(
    r"(?:\b(?:name|attribute|named|columns?|dtype|type|from|to|field|object)|"
    r"(?:Attribute|Type|Name|Import|ModuleNotFound)Error:)\s+$|(?:Error:)\s*$",
    re.IGNORECASE,
)
_VALUE_ERRORS = re.compile(r"(?:Value|Key|Index|Decimal|InvalidOperation)\w*Error:\s*$|decimal")


def _hide_quoted_values(text: str, columns: Collection[str]) -> str:
    def sub(m: re.Match[str]) -> str:
        body, before = m.group("body"), m.string[max(0, m.start() - 40) : m.start()]
        keep = body in columns or (
            _IDENTIFIER.fullmatch(body) is not None
            and _NAME_CONTEXT.search(before) is not None
            and _VALUE_ERRORS.search(before) is None
        )
        return m.group() if keep else f"{m.group('q')}hidden{m.group('q')}"

    return _QUOTED.sub(sub, text)


def clean_traceback(
    text: str,
    masker: Masker = DEFAULT_MASKER,
    limit: int = MAX_TRACE_CHARS,
    columns: Collection[str] = (),
) -> str:
    """Trim an error to what a fix needs: no host paths, no secrets, no quoted data values
    (quoted text stays only when it is a column of the input schema or a name after words like
    "attribute", "name" or "column")."""
    out = _WIN_PATH.sub("<path>", _UNIX_PATH.sub("<path>", text))
    out = _VALUE_LIST.sub(r"\1[hidden]", out)
    out = _VALUE_QUOTED.sub(r"\1\2hidden\2", out)
    out = _hide_quoted_values(out, columns)
    out = masker.mask_text(str(default_redact(out))).strip()
    if len(out) <= limit:
        return out
    head = limit // 3
    return out[:head] + "\n...[trimmed]...\n" + out[-(limit - head) :]


def _name_text(name: str, limit: int = 64) -> str:
    """A column name as inert prompt text: one line, no markup, bounded (it is data)."""
    one = " ".join(str(name).split())
    one = one.replace("`", "'").replace("<", "&lt;").replace(">", "&gt;")
    return one if len(one) <= limit else one[: limit - 1] + "…"


def _schema_text(schemas: Mapping[str, list[tuple[str, str]]]) -> str:
    if not schemas:
        return "(no input artifacts)"
    lines = []
    for name, cols in schemas.items():
        shown = ", ".join(f"{_name_text(c)}: {t}" for c, t in cols[:MAX_COLUMNS_PER_INPUT])
        more = (
            f", ... (+{len(cols) - MAX_COLUMNS_PER_INPUT} more)"
            if len(cols) > MAX_COLUMNS_PER_INPUT
            else ""
        )
        lines.append(f"- {name}: {shown}{more}")
    return "\n".join(lines)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


# -- classification of a tool outcome -----------------------------------------------------------


def classify_tool_error(
    tool: str, error: ToolError, input_rows: list[int] | None = None
) -> FailureClassification | None:
    """Class of a failed ``execute_python`` / statistics call, or ``None`` when the outcome is not
    a failure of the code or its data (a gateway refusal, a budget, a missing artifact)."""
    rows = input_rows or []
    if tool == PYTHON_TOOL:
        if error.code == "python_import_not_allowed":
            return classification(PythonFailure.IMPORT_NOT_ALLOWED)
        kind = _SANDBOX_CODES.get(error.code)
        if kind is None:
            return None
        return classify_python_failure(kind, error.message, input_rows=rows)
    if tool in STATS_TOOLS and error.code in _STATS_CODES:
        if error.code == "invalid_arguments" and error.message.startswith(_GATEWAY_SCHEMA_PREFIXES):
            return None  # rejected before the handler ran: not about the data
        if any(n == 0 for n in rows):
            return classification(PythonFailure.EMPTY_INPUT)
        return classification(
            {
                "unknown_column": PythonFailure.REFERENCE_ERROR,
                "invalid_arguments": PythonFailure.REFERENCE_ERROR,
                "invalid_column_type": PythonFailure.DTYPE_SHAPE,
                "invalid_data": PythonFailure.INVALID_DATA,
            }[error.code]
        )
    return None


# -- the repairer -------------------------------------------------------------------------------


@dataclass(slots=True)
class _Candidate:
    args: dict[str, Any]
    fingerprint: str
    rejection: str | None = None  # why the AST gate refused it
    rejection_class: PythonFailure | None = None


GatewayCall = Callable[..., ToolOutcome]


class PythonRepairer:
    """Bounded repair of a failed ``execute_python`` / statistics call (see module docstring)."""

    def __init__(
        self,
        model: BaseChatModel,
        store: ArtifactStore,
        *,
        sink: EventSink | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        budget: RepairBudget | None = None,
        masker: Masker = DEFAULT_MASKER,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.model = model
        self.store = store
        self.sink = sink
        self.max_attempts = max_attempts
        self.budget = budget or RepairBudget()
        self.masker = masker
        self.clock = clock

    @staticmethod
    def handles(tool: str) -> bool:
        return tool == PYTHON_TOOL or tool in STATS_TOOLS

    # -- the loop ---------------------------------------------------------------------------
    def repair(
        self,
        call: GatewayCall,
        agent: str,
        phase: Any,
        tool: str,
        raw_args: Any,
        run_ctx: Any,
        outcome: ToolOutcome,
        *,
        call_id: str | None = None,
    ) -> ToolOutcome:
        """Return ``outcome`` itself when nothing can be done, else the final outcome of the last
        attempt. ``call`` is the gateway's own ``call`` (each attempt goes through it)."""
        if not isinstance(outcome, ToolError):
            return outcome
        args = self._args(raw_args)
        if args is None:
            return outcome
        run_id = str(getattr(run_ctx, "run_id", ""))
        schemas, rows = self._input_info(tool, args, run_id)
        started = self.clock()
        tokens = 0
        seen = {self._fingerprint(tool, args)}
        last_error: ToolError = outcome
        made = 0
        history: list[str] = []
        while True:
            cls = classify_tool_error(tool, last_error, rows)
            if cls is None:
                return last_error if made == 0 else self._exhausted(last_error, made)
            if not cls.repairable:
                self._emit(run_id, tool, made, cls, last_error, NOT_REPAIRABLE)
                return self._with_note(last_error, cls, made)
            if made >= self.max_attempts:
                return self._exhausted(last_error, made)
            made += 1
            over = self._over_budget(started, tokens)
            if over:
                self._emit(run_id, tool, made, cls, last_error, BUDGET)
                return self._exhausted(last_error, made - 1)

            messages = self._messages(tool, args, cls, last_error, schemas, history)
            try:
                reply = self.model.invoke(messages)
            except CostBudgetExceeded:
                self._emit(run_id, tool, made, cls, last_error, BUDGET)
                return self._exhausted(last_error, made - 1)
            except Exception:  # a failing repair model must never fail the tool call
                self._emit(run_id, tool, made, cls, last_error, MODEL_ERROR)
                return self._exhausted(last_error, made - 1)
            tokens += _tokens(reply, messages)

            cand = self._candidate(tool, args, _message_text(reply))
            if cand is None:
                self._emit(run_id, tool, made, cls, last_error, NO_CANDIDATE, tokens=tokens)
                return self._exhausted(last_error, made)
            if cand.fingerprint in seen:
                self._emit(run_id, tool, made, cls, last_error, REPEATED, tokens=tokens)
                return self._exhausted(last_error, made)
            if cand.rejection is not None:
                self._emit(
                    run_id, tool, made, cls, last_error, GATE_REJECTED,
                    tokens=tokens, gate=cand.rejection_class,
                )  # fmt: skip
                return self._exhausted(last_error, made)
            seen.add(cand.fingerprint)

            attempt_id = f"{call_id}.r{made}" if call_id else None
            result = call(agent, phase, tool, cand.args, run_ctx, call_id=attempt_id)
            if isinstance(result, ToolResult):
                self._emit(run_id, tool, made, cls, last_error, SUCCESS, tokens=tokens)
                note = f"corrected automatically after {made} repair attempt(s)"
                return result.model_copy(update={"data": {**result.data, "repair_note": note}})
            new_cls = classify_tool_error(tool, result, rows)
            if new_cls is None:
                self._emit(run_id, tool, made, cls, last_error, REFUSED, tokens=tokens)
                if result.code in _REFUSALS_OF_THE_CANDIDATE:
                    return self._exhausted(last_error, made)
                return result  # budget, cancel, policy hook: the investigator should see it
            self._emit(run_id, tool, made, cls, last_error, FAILED, tokens=tokens)
            history.append(f"attempt {made}: {cls.failure.value} -> {new_cls.failure.value}")
            last_error = result

    # -- candidates -------------------------------------------------------------------------
    def _candidate(self, tool: str, args: dict[str, Any], text: str) -> _Candidate | None:
        if tool == PYTHON_TOOL:
            match = _FENCE_PY.search(text)
            code = (match.group(1) if match else "").strip()
            if not code:
                return None
            new = {**args, "code": code}
            cand = _Candidate(new, self._fingerprint(tool, new))
            if len(code) > MAX_CODE_CHARS:
                cand.rejection, cand.rejection_class = "code too long", PythonFailure.RUNTIME_OTHER
                return cand
            violations = check_code(code)  # the same gate the handler runs, before any call
            worst = gate_class(violations)
            if worst is not None:
                cand.rejection = "; ".join(v.detail for v in violations)[:200]
                cand.rejection_class = worst
            return cand
        match = _FENCE_JSON.search(text)
        body = (match.group(1) if match else text).strip()
        try:
            fixed = json.loads(body)
        except ValueError:
            return None
        if not isinstance(fixed, dict) or not set(fixed) <= set(args):
            return None
        new = {**args, **{k: v for k, v in fixed.items() if k != "artifact_id"}}
        return _Candidate(new, self._fingerprint(tool, new))

    @staticmethod
    def _fingerprint(tool: str, args: Mapping[str, Any]) -> str:
        if tool == PYTHON_TOOL:
            return _digest(
                "\n".join(line.rstrip() for line in str(args.get("code", "")).strip().splitlines())
            )
        return _digest(json.dumps(args, sort_keys=True, default=str))

    # -- prompt -----------------------------------------------------------------------------
    def _messages(
        self,
        tool: str,
        args: dict[str, Any],
        cls: FailureClassification,
        error: ToolError,
        schemas: Mapping[str, list[tuple[str, str]]],
        history: list[str],
    ) -> list[BaseMessage]:
        known = {c for cols in schemas.values() for c, _ in cols}
        trace = clean_traceback(
            f"{error.message}\n{error.hint or ''}".strip(), self.masker, columns=known
        )
        parts = [
            f"Error class: {cls.failure.value} (tool error code: {error.code})",
            f"What to do: {cls.strategy}",
            f"Error (trimmed):\n{trace}",
            "Input schema (names and dtypes only):\n" + _schema_text(schemas),
        ]
        if history:
            parts.append("Earlier repair attempts failed: " + "; ".join(history[-3:]))
        if tool == PYTHON_TOOL:
            code = str(default_redact(str(args.get("code", ""))))[:MAX_CODE_CHARS]
            parts.insert(0, f"Failed code:\n```python\n{code}\n```")
            system = SYSTEM_PROMPT_PYTHON
        else:
            shown = {k: v for k, v in args.items() if k != "code"}
            shown_json = json.dumps(default_redact(shown), default=str)
            parts.insert(0, f"Tool: {tool}\nFailed arguments:\n```json\n{shown_json}\n```")
            system = SYSTEM_PROMPT_STATS
        return [SystemMessage(content=system), HumanMessage(content="\n\n".join(parts))]

    # -- inputs and results -----------------------------------------------------------------
    @staticmethod
    def _args(raw_args: Any) -> dict[str, Any] | None:
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                return None
        return dict(raw_args) if isinstance(raw_args, dict) else None

    def _input_info(
        self, tool: str, args: dict[str, Any], run_id: str
    ) -> tuple[dict[str, list[tuple[str, str]]], list[int]]:
        """Schema (names, dtypes) and row count of each input artifact of this run. An artifact
        of another run, or one that cannot be read, contributes nothing."""
        if tool == PYTHON_TOOL:
            raw = args.get("inputs")
            ids = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        else:
            aid = args.get("artifact_id")
            ids = {"artifact": aid} if isinstance(aid, str) else {}
        schemas: dict[str, list[tuple[str, str]]] = {}
        rows: list[int] = []
        for name, aid in ids.items():
            with contextlib.suppress(Exception):
                prov = self.store.read_provenance(aid)
                if not prov.query_id.startswith(f"{run_id}-"):
                    continue
                rows.append(prov.row_count)
                if isinstance(self.store, LocalArtifactStore):
                    schema = pl.read_parquet_schema(self.store.root / f"{aid}.parquet")
                else:
                    schema = dict(self.store.read_table(aid).schema)
                schemas[name] = [(c, str(t)) for c, t in schema.items()]
        return schemas, rows

    @staticmethod
    def _with_note(error: ToolError, cls: FailureClassification, made: int) -> ToolError:
        if made:
            return PythonRepairer._exhausted(error, made)
        hint = error.hint or ""
        if cls.strategy not in hint:
            hint = f"{hint} {cls.strategy}".strip()
        return error.model_copy(update={"hint": hint})

    @staticmethod
    def _exhausted(error: ToolError, made: int) -> ToolError:
        if not made:
            return error
        hint = (
            f"{error.hint or ''} Automatic repair made {made} attempt(s) without success.".strip()
        )
        return error.model_copy(update={"hint": hint})

    def _over_budget(self, started: float, tokens: int) -> str | None:
        b = self.budget
        if b.max_tokens is not None and tokens >= b.max_tokens:
            return f"tokens {tokens}/{b.max_tokens}"
        if b.max_seconds is not None and self.clock() - started >= b.max_seconds:
            return f"time limit {b.max_seconds:g}s"
        return None

    def _emit(
        self,
        run_id: str,
        tool: str,
        index: int,
        cls: FailureClassification,
        error: ToolError,
        outcome: str,
        *,
        tokens: int = 0,
        gate: PythonFailure | None = None,
    ) -> None:
        # Telemetry never breaks repair; the payload carries classes and counts, no text.
        if self.sink is None or not run_id:
            return
        payload: dict[str, Any] = {
            "kind": EVENT_KIND_ATTEMPT,
            "tool": tool,
            "index": index,
            "class": cls.failure.value,
            "error_code": error.code,
            "outcome": outcome,
            "tokens": tokens,
        }
        if gate is not None:
            payload["gate_class"] = gate.value
        with contextlib.suppress(Exception):
            self.sink.emit(run_id, EventType.TOOL_RESULT, node=REPAIR_NODE, payload=payload)


# -- gateway hook -------------------------------------------------------------------------------


class _RepairingMixin:
    _python_repairer: PythonRepairer | None = None

    def call(  # type: ignore[override]
        self,
        agent: str,
        phase: Any,
        tool_name: str,
        raw_args: Any,
        run_ctx: Any,
        *,
        call_id: str | None = None,
    ) -> ToolOutcome:
        parent: GatewayCall = super().call  # type: ignore[misc]
        outcome = parent(agent, phase, tool_name, raw_args, run_ctx, call_id=call_id)
        repairer = self._python_repairer
        if (
            repairer is None
            or isinstance(outcome, ToolResult)
            or not isinstance(tool_name, str)
            or not repairer.handles(tool_name)
        ):
            return outcome
        return repairer.repair(
            parent, agent, phase, tool_name, raw_args, run_ctx, outcome, call_id=call_id
        )


_DERIVED: dict[type, type] = {}


def enable_python_repair[G: PolicyGateway](gateway: G, repairer: PythonRepairer) -> G:
    """A copy of ``gateway`` (any subclass, hooks and observers kept; ``with_hooks`` copies keep the
    repair) whose ``execute_python`` and statistics failures go through ``repairer``."""
    base = type(gateway)
    if not issubclass(base, _RepairingMixin):
        derived = _DERIVED.setdefault(
            base, type(f"Repairing{base.__name__}", (_RepairingMixin, base), {})
        )
    else:
        derived = base
    clone = copy.copy(gateway)
    clone.__class__ = derived
    clone._python_repairer = repairer  # type: ignore[attr-defined]
    return clone


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "PYTHON_REPAIR_CALLER",
    "PythonRepairer",
    "classify_tool_error",
    "clean_traceback",
    "enable_python_repair",
]
