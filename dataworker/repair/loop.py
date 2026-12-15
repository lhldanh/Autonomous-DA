"""The bounded repair loop (ADA-65) and its escalation outcome (ADA-66).

WHY a loop that never raises: a model writing bad SQL is the normal case, not an exception. The
loop turns every failure into data (an :class:`Attempt` record) and ends in exactly one of two
states -- ``ok`` with a result, or ``escalate`` with a reason and replan suggestions the
orchestrator can turn into a Verify -> Plan retry. It stops early when more attempts cannot
help: policy walls, an unavailable source, the model repeating itself, or a spent budget.

Validation: ``SafeExecutor.execute`` validates before touching the connector, so a repaired
statement that is invalid costs one parse and no query; the loop relies on that instead of
duplicating the check.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

import sqlglot
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field
from sqlglot.errors import SqlglotError

from dataworker.db.models import EventType
from dataworker.events.sink import EventSink
from dataworker.execution import ExecutionError, ExecutionResult
from dataworker.repair.classify import (
    Classification,
    Classifier,
    FailureClass,
    FailureClassifier,
    TaskContext,
)
from dataworker.repair.prompts import (
    DefaultRepairPromptBuilder,
    RepairPromptBuilder,
    RepairPromptInput,
    history_line,
)

REPAIR_NODE = "repair"
EVENT_KIND_ATTEMPT = "repair_attempt"
EVENT_KIND_ESCALATED = "repair_escalated"
MAX_REASON_CHARS = 300

_FENCE = re.compile(r"```(?:sql|spark|sparksql)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


class SqlExecutor(Protocol):
    def execute(self, sql: str) -> ExecutionResult: ...


class AttemptOutcome(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    REPEATED = "repeated"  # the model resubmitted SQL it already tried; never executed
    NO_SQL = "no_sql"  # the model reply contained no statement


class Attempt(BaseModel):
    """Small, data-free record of one try (no SQL text, no rows: the hash is enough to dedupe)."""

    index: int
    sql_hash: str
    failure_class: FailureClass
    error_code: str | None = None
    outcome: AttemptOutcome
    tokens: int = 0


class RepairOutcome(BaseModel):
    status: Literal["ok", "escalate"]
    sql: str | None = None
    result: ExecutionResult | None = None  # on escalate: the last result, if the SQL did run
    reason: str = ""
    failure_class: FailureClass = FailureClass.OK
    attempts: list[Attempt] = Field(default_factory=list)
    suggestions_for_replan: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)  # e.g. accepted a legitimately empty result
    tokens_used: int = 0


@dataclass(frozen=True)
class RepairBudget:
    """Guard on the loop's own spend; ``None`` disables a dimension."""

    max_tokens: int | None = 20_000
    max_seconds: float | None = 120.0


def normalize_sql(sql: str) -> str:
    """Canonical text for duplicate detection: formatting/case/alias-spacing differences vanish."""
    try:
        return sqlglot.parse_one(sql, dialect="spark").sql(dialect="spark")
    except SqlglotError:
        return " ".join(sql.lower().split()).rstrip("; ")


def sql_hash(sql: str) -> str:
    return hashlib.sha256(normalize_sql(sql).encode()).hexdigest()[:12]


def extract_sql(text: str) -> str | None:
    """Take the first fenced block if there is one, else the whole reply; ``None`` if empty."""
    match = _FENCE.search(text)
    body = (match.group(1) if match else text).strip()
    return body or None


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        p if isinstance(p, str) else str(p.get("text", "")) for p in content if p is not None
    )


def _tokens(response: BaseMessage, prompt: list[BaseMessage]) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    chars = sum(len(_message_text(m)) for m in prompt) + len(_message_text(response))
    return chars // 4 + 1  # rough, but keeps the guard working with models that omit usage


class RepairLoop:
    def __init__(
        self,
        generate_fn: Callable[[], str],
        executor: SqlExecutor,
        classifier: Classifier | None = None,
        max_attempts: int = 3,
        *,
        model: BaseChatModel,
        prompt_builder: RepairPromptBuilder | None = None,
        budget: RepairBudget | None = None,
        event_sink: EventSink | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.generate_fn = generate_fn
        self.executor = executor
        self.classifier = classifier or FailureClassifier()
        self.max_attempts = max_attempts
        self.model = model
        self.prompt_builder = prompt_builder or DefaultRepairPromptBuilder()
        self.budget = budget or RepairBudget()
        self.sink = event_sink
        self.clock = clock

    # ------------------------------------------------------------------------------------
    def run(
        self,
        task: TaskContext,
        schema_slice: str,
        *,
        run_id: str | None = None,
        initial_sql: str | None = None,
    ) -> RepairOutcome:
        started = self.clock()
        attempts: list[Attempt] = []
        history: list[str] = []
        seen: set[str] = set()
        tokens = 0
        gen_tokens = 0

        def escalate(
            reason: str,
            cls: Classification,
            result: ExecutionResult | None = None,
            error_msg: str = "",
        ) -> RepairOutcome:
            out = RepairOutcome(
                status="escalate",
                reason=reason[:MAX_REASON_CHARS],
                failure_class=cls.failure_class,
                result=result,
                attempts=attempts,
                tokens_used=tokens + gen_tokens,
                suggestions_for_replan=_replan_suggestions(cls, history, error_msg),
            )
            self._emit(
                run_id,
                EVENT_KIND_ESCALATED,
                {"reason": out.reason, "class": cls.failure_class.value, "attempts": len(attempts)},
            )
            return out

        try:
            sql = initial_sql if initial_sql is not None else self.generate_fn()
        except Exception as exc:  # generation is a model call too: never propagate
            return escalate(
                f"initial SQL generation failed: {type(exc).__name__}",
                Classification(FailureClass.SYNTAX, False, "no SQL was generated"),
            )
        cls = Classification(FailureClass.SYNTAX, True, "no SQL statement was produced")
        for i in range(1, self.max_attempts + 1):
            h = sql_hash(sql)
            seen.add(normalize_sql(sql))
            result: ExecutionResult | None = None
            error_msg = ""
            try:
                result = self.executor.execute(sql)
                cls = self.classifier.classify(sql, result, task)
            except ExecutionError as exc:
                error_msg = exc.info.message
                cls = self.classifier.classify(sql, exc, task)

            if cls.ok:
                attempts.append(self._attempt(i, h, cls, AttemptOutcome.SUCCESS))
                self._emit_attempt(run_id, attempts[-1])
                return RepairOutcome(
                    status="ok",
                    sql=sql,
                    result=result,
                    attempts=attempts,
                    tokens_used=tokens + gen_tokens,
                    failure_class=FailureClass.OK,
                )

            attempts.append(self._attempt(i, h, cls, AttemptOutcome.FAILED))
            self._emit_attempt(run_id, attempts[-1])
            history.append(history_line(i, h, cls.failure_class.value, cls.error_code))

            if not cls.repairable:
                if result is not None and cls.failure_class in (
                    FailureClass.EMPTY_RESULT,
                    FailureClass.SUSPICIOUS_RESULT,
                ):
                    # Valid SQL, nothing indicates a mistake: accept, flagged for the verifier.
                    return RepairOutcome(
                        status="ok",
                        sql=sql,
                        result=result,
                        attempts=attempts,
                        failure_class=cls.failure_class,
                        warnings=[cls.evidence],
                        tokens_used=tokens + gen_tokens,
                    )
                return escalate(
                    f"{cls.failure_class.value} is not repairable by rewriting SQL: {cls.evidence}",
                    cls,
                    result,
                    error_msg,
                )
            if i == self.max_attempts:
                return escalate(
                    f"still failing after {i} attempts ({cls.failure_class.value})",
                    cls,
                    result,
                    error_msg,
                )
            over = self._over_budget(started, tokens)
            if over:
                return escalate(f"repair budget exhausted: {over}", cls, result, error_msg)

            prompt = self.prompt_builder.build(
                RepairPromptInput(
                    question=task.question,
                    previous_sql=sql,
                    classification=cls,
                    schema_slice=schema_slice,
                    attempt=i,
                    max_attempts=self.max_attempts,
                    history=tuple(history[:-1]),
                    error_message=error_msg,
                )
            )
            try:
                response = self.model.invoke(prompt)
            except Exception as exc:
                return escalate(
                    f"repair model call failed: {type(exc).__name__}", cls, result, error_msg
                )
            used = _tokens(response, prompt)
            tokens += used
            attempts[-1] = attempts[-1].model_copy(update={"tokens": used})

            new_sql = extract_sql(_message_text(response))
            if new_sql is None:
                attempts.append(self._attempt(i, h, cls, AttemptOutcome.NO_SQL))
                self._emit_attempt(run_id, attempts[-1])
                return escalate("the model returned no SQL", cls, result, error_msg)
            if normalize_sql(new_sql) in seen:
                attempts.append(self._attempt(i, sql_hash(new_sql), cls, AttemptOutcome.REPEATED))
                self._emit_attempt(run_id, attempts[-1])
                return escalate(
                    "the model repeated SQL it had already tried", cls, result, error_msg
                )
            sql = new_sql

        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------------------------
    def _over_budget(self, started: float, tokens: int) -> str | None:
        b = self.budget
        if b.max_tokens is not None and tokens >= b.max_tokens:
            return f"tokens {tokens}/{b.max_tokens}"
        if b.max_seconds is not None and self.clock() - started >= b.max_seconds:
            return f"time limit {b.max_seconds:g}s"
        return None

    @staticmethod
    def _attempt(i: int, h: str, cls: Classification, outcome: AttemptOutcome) -> Attempt:
        return Attempt(
            index=i,
            sql_hash=h,
            failure_class=cls.failure_class,
            error_code=cls.error_code,
            outcome=outcome,
        )

    def _emit_attempt(self, run_id: str | None, a: Attempt) -> None:
        self._emit(
            run_id,
            EVENT_KIND_ATTEMPT,
            {
                "index": a.index,
                "sql_hash": a.sql_hash,
                "class": a.failure_class.value,
                "error_code": a.error_code,
                "outcome": a.outcome.value,
            },
        )

    def _emit(self, run_id: str | None, kind: str, payload: dict[str, object]) -> None:
        # Telemetry must never break repair: a sink failure is swallowed.
        if self.sink is None or run_id is None:
            return
        with contextlib.suppress(Exception):
            self.sink.emit(
                run_id, EventType.TOOL_RESULT, node=REPAIR_NODE, payload={"kind": kind, **payload}
            )


_REPLAN_ADVICE = {
    FailureClass.POLICY: "The request needs an operation the read-only policy forbids; replan "
    "with plain SELECT aggregations only.",
    FailureClass.TIMEOUT_OR_COST: "Plan a cheaper approach: pre-filter by date, aggregate "
    "before joining, or sample.",
    FailureClass.SOURCE_UNAVAILABLE: "The data source failed; retry execution later or report "
    "the outage.",
    FailureClass.UNKNOWN_REFERENCE: "Re-explore the schema; the planned tables/columns do not "
    "exist as assumed.",
    FailureClass.EMPTY_RESULT: "Check filter values and date ranges against profiled data "
    "before planning the filter.",
    FailureClass.SUSPICIOUS_RESULT: "Revisit join keys and grain; verify row counts per step.",
    FailureClass.SEMANTIC: "Simplify the step: split it into smaller queries with explicit casts.",
    FailureClass.SYNTAX: "Split the step into simpler queries.",
}


def _replan_suggestions(cls: Classification, history: list[str], error_msg: str) -> list[str]:
    out = [_REPLAN_ADVICE.get(cls.failure_class, "Replan this step.")]
    out += list(cls.suggestions)
    if history:
        out.append(f"{len(history)} repair attempt(s) already failed: " + "; ".join(history[-3:]))
    return out
