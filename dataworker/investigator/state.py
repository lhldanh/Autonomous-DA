"""Investigator configuration, stop logic and result. Pure Python: no LangGraph here.

The LangGraph state schema itself lives in ``graph.py`` (it needs LangGraph reducers); this module
holds everything that can be tested as plain functions.
"""

from __future__ import annotations

import enum

from pydantic import BaseModel, ConfigDict, Field

from dataworker.events.tagging import current_agent_run_id
from dataworker.llm.cost import current_cost_meter
from dataworker.orchestrator.state import FindingRef


class StopReason(enum.StrEnum):
    FINAL_ANSWER = "final_answer"  # the model replied without a tool call
    STEP_CAP = "step_cap"
    TOKEN_BUDGET = "token_budget"
    COST_BUDGET = "cost_budget"  # the run's dollars, or this investigator's share, are used up
    TOOL_ERRORS = "tool_errors"  # N consecutive failed tool calls
    STUCK = "stuck"  # the loop-breaker ladder ran out (`stuck_detection`): same moves, no progress
    # the model stopped calling tools without ever recording a finding (not even an
    # `inconclusive` one), also after the finalize nudge: no outcome, so not a success
    NO_FINDING = "no_finding"

    @property
    def completed(self) -> bool:
        return self is StopReason.FINAL_ANSWER


EVENT_FINALIZE_NUDGE = "finalize_nudge"
NO_FINDING_CAVEAT = "investigator ended without recording a finding"
FINALIZE_NUDGE = (
    "You stopped without recording a finding. Record your finding now with record_finding: "
    "status supported, refuted or inconclusive, with its caveats. If you could not reach one, "
    "say in one sentence why."
)


EVENT_WRAP_UP_HINT = "wrap_up_hint"
WRAP_UP_HINT = (
    "You are almost out of budget. Record your best finding NOW with record_finding, citing the "
    "artifacts you already have: status supported or refuted if the results settle it, else "
    "inconclusive with what the partial results show and the caveats. Do not start new queries."
)


class InvestigatorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=12, gt=0, description="Model calls per investigation.")
    max_tokens: int = Field(
        default=60_000, gt=0, description="Tokens (in + out) per investigation."
    )
    max_consecutive_tool_errors: int = Field(default=3, gt=0)
    # Compaction: once the message list is over the budget, older tool results become digests.
    compaction_budget_tokens: int = Field(default=6_000, gt=0)
    # The budget bounds the whole history: when digesting what is older than the verbatim tail
    # is not enough, the tail is digested too (the latest turn last). False: the tail is always
    # kept verbatim and the history may exceed the budget.
    compaction_enforce_budget: bool = True
    keep_last_messages: int = Field(default=6, ge=1)
    keep_last_turns: int | None = Field(
        default=None, ge=1, description="Verbatim tail in assistant turns; None uses messages."
    )
    max_task_chars: int = Field(default=4_000, gt=0)
    # When the model stops calling tools with no finding recorded, give it one more turn (a
    # user-role instruction, `FINALIZE_NUDGE`) to record one before the stop is accepted. Whatever
    # it does, a stop with no finding ends as `StopReason.NO_FINDING`, never as a success.
    finalize_nudge: bool = True
    # Before the hard stop: when the tokens left fall below a reserve (the largest of
    # `wrap_up_min_tokens`, `wrap_up_reserve_fraction` of `max_tokens` and one average model call
    # measured so far in this investigation, at most half of `max_tokens`), or at most two model
    # calls are left, and no finding is recorded, the next model call gets a user-role hint
    # (`WRAP_UP_HINT`) to record its best finding. Once per investigation. The hint and the hard
    # stop (`decide_stop`) count the same thing: the model-call tokens in `tokens_used`.
    wrap_up_hint: bool = True
    wrap_up_reserve_fraction: float = Field(default=0.25, gt=0.0, le=0.5)
    wrap_up_min_tokens: int = Field(default=6_000, ge=0)
    # Data-reading tool calls (execute_sql, sample_table, count_rows_where, distinct_values) per
    # investigation; the gateway refuses the next one (`sql_call_limit`). None: no cap.
    max_sql_calls: int | None = Field(default=None, gt=0)
    # Stuck detection (`PIPELINE_STUCK_DETECTION`, off: the loop only stops on the caps above).
    # Detectors and the hint / narrow / stop ladder: `dataworker.investigator.stuck`.
    stuck_detection: bool = False
    # Scratchpad (`PIPELINE_SCRATCHPAD`, off): the `note` tool and a bounded, pinned list of
    # working notes (`dataworker.investigator.scratchpad`). Over a limit the lowest retention tier
    # goes first, oldest first.
    scratchpad: bool = False
    scratchpad_max_entries: int = Field(default=12, ge=1, le=50)
    scratchpad_max_tokens: int = Field(default=600, ge=100)
    stuck_repeat_n: int = Field(
        default=3, ge=2, description="Same tool, same normalized arguments, same result N times."
    )
    stuck_error_n: int = Field(
        default=2, ge=2, description="N failures of one error class with no success between."
    )
    stuck_no_progress_k: int = Field(
        default=4, ge=2, description="K results in a row that add nothing and no finding."
    )
    stuck_oscillation_len: int = Field(
        default=4, ge=4, description="Calls that alternate between two unchanged states (A,B,A,B)."
    )


class InvestigatorResult(BaseModel):
    """What one investigation hands back to its caller (small: ids and short text only)."""

    model_config = ConfigDict(extra="forbid")

    findings: list[FindingRef] = Field(default_factory=list)
    stop_reason: StopReason
    steps: int
    tokens_used: int
    tool_errors: int = 0
    sql_calls: int = 0  # data-reading tool calls the gateway let through
    final_answer: str | None = None
    # Artifacts of the data-reading calls that succeeded (ids only, oldest first, capped): what an
    # investigator that ran out of budget before recording a finding had in hand.
    artifact_ids: list[str] = Field(default_factory=list)
    prompt_version: str
    # Set with `StopReason.STUCK`: the stuck pattern and what was tried (the inconclusive caveat).
    stuck_caveat: str | None = None
    # Notes written to the scratchpad (a count only: the notes die with the agent run).
    scratchpad_notes: int = 0


def wrap_up_reserve(*, steps: int, tokens_used: int, config: InvestigatorConfig) -> int:
    """Tokens that must stay free for the wrap-up call: the largest of the floor, the fraction of
    the budget and one average model call so far (a call costs the whole prompt, which grows),
    never more than half the budget."""
    average_call = -(-tokens_used // steps) if steps > 0 else 0
    return min(
        max(
            config.wrap_up_min_tokens,
            int(config.wrap_up_reserve_fraction * config.max_tokens),
            average_call,
        ),
        config.max_tokens // 2,
    )


def wrap_up_due(*, steps: int, tokens_used: int, config: InvestigatorConfig) -> bool:
    """Is the investigation close enough to a hard cap that it should record a finding now?
    `steps` and `tokens_used` are what was spent before the model call about to be made (the
    same `tokens_used` that `decide_stop` compares with `max_tokens`)."""
    if not config.wrap_up_hint:
        return False
    reserve = wrap_up_reserve(steps=steps, tokens_used=tokens_used, config=config)
    return config.max_tokens - tokens_used <= reserve or config.max_steps - steps <= 2


def decide_stop(
    *,
    steps: int,
    tokens_used: int,
    consecutive_errors: int,
    config: InvestigatorConfig,
    stuck: bool = False,
) -> StopReason | None:
    """Stop condition checked after every tool round (the no-tool-call case is handled by the
    model node). Order matters only for the reported reason: errors first, they explain most."""
    if consecutive_errors >= config.max_consecutive_tool_errors:
        return StopReason.TOOL_ERRORS
    if tokens_used >= config.max_tokens:
        return StopReason.TOKEN_BUDGET
    # Dollars: the ambient cost meter (set by the fan-out around each investigator) knows what the
    # run and this agent have spent; with no meter in scope this never fires.
    meter = current_cost_meter()
    if meter is not None and meter.agent_over(current_agent_run_id()):
        return StopReason.COST_BUDGET
    if steps >= config.max_steps:
        return StopReason.STEP_CAP
    if stuck:  # the last rung of the ladder; a hard cap that is hit too is the better reason
        return StopReason.STUCK
    return None
