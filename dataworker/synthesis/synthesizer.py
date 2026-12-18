"""The Synthesizer: the verified findings in, a short grounded answer out.

One model call (plus one repair turn for an invalid reply) writes the answer; a deterministic
check then keeps only what the findings back (`grounding`). Whatever happens, `synthesize` returns
a `Synthesis`: on a model error, an unparseable reply or an answer with nothing left, the answer is
a template over the findings' own claims (`fallback_reason` says why). It never raises.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from dataworker.context.agent_contexts import build_synthesizer_context
from dataworker.context.budgets import DEFAULT_BUDGETS, ContextBudgets
from dataworker.context.builder import BuiltContext
from dataworker.context.tokens import DEFAULT_COUNTER, TokenCounter
from dataworker.synthesis.confidence import Ceiling, confidence_ceiling, final_confidence
from dataworker.synthesis.grounding import (
    Known,
    check_key_point,
    count_facts,
    ground_text,
)
from dataworker.synthesis.models import (
    Confidence,
    FindingFacts,
    KeyPoint,
    Synthesis,
    SynthesisInput,
    SynthesisReply,
    lowest,
)
from dataworker.synthesis.prompts import (
    SYSTEM,
    finding_item,
    render_hypotheses,
    render_instruction,
    repair_messages,
)

SYNTHESIZER_CALLER = "synthesizer"
MAX_FALLBACK_CLAIMS = 3
MAX_FALLBACK_POINTS = 5
MAX_LIMITS = 8

OnContext = Callable[[BuiltContext], None]
_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_json(text: str) -> Any:
    for cand in [*(m.group(1) for m in _FENCE.finditer(text)), text]:
        start = cand.find("{")
        if start < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand[start:])
        except json.JSONDecodeError:
            continue
        return obj
    raise ValueError("no JSON object found in the reply")


def _text(message: BaseMessage) -> str:
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in c)


def _tokens(response: BaseMessage, prompt: Sequence[BaseMessage]) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    return (sum(len(_text(m)) for m in prompt) + len(_text(response))) // 4 + 1


def _parse(reply: str) -> tuple[SynthesisReply | None, list[str]]:
    try:
        data = _extract_json(reply)
    except ValueError as exc:
        return None, [str(exc)]
    try:
        return SynthesisReply.model_validate(data), []
    except ValidationError as exc:
        errs = [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors(include_url=False, include_input=False)
        ]
        return None, errs[:8]


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def cap_confidence(level: Confidence, inp: SynthesisInput) -> Confidence:
    """The model's confidence, never above the ceiling the verified facts allow."""
    return final_confidence(level, confidence_ceiling(inp))


def _conf_fields(ceiling: Ceiling, model: Confidence | None) -> dict[str, Any]:
    return {
        "model_confidence": model,
        "confidence_ceiling": ceiling.level,
        "ceiling_inputs": ceiling.inputs,
        "ceiling_rules": ceiling.rules,
    }


def deterministic_limits(inp: SynthesisInput) -> list[str]:
    out: list[str] = []
    out += [_clip(g, 200) for g in inp.gaps[:4]]
    for f in inp.findings:
        if f.caveat:
            out.append(f"{f.id}: {_clip(f.caveat, 160)}")
    return out


def fallback_synthesis(inp: SynthesisInput, reason: str, *, tokens: int = 0) -> Synthesis:
    """The answer section built from the findings' own claims, with no model text."""
    findings = inp.findings
    limits = deterministic_limits(inp)
    if not findings:
        answer = "No finding was verified, so the question could not be answered."
        ceiling = confidence_ceiling(inp)
        return Synthesis(
            answer,
            (),
            tuple(limits[:MAX_LIMITS]),
            "low",
            inp.partial,
            reason,
            tokens=tokens,
            **_conf_fields(ceiling, None),
        )
    claims = " ".join(_sentence(f.claim) for f in findings[:MAX_FALLBACK_CLAIMS])
    more = len(findings) - MAX_FALLBACK_CLAIMS
    tail = f" {more} more finding(s) are listed below." if more > 0 else ""
    answer = f"The verified findings state: {claims}{tail}"
    points = tuple(KeyPoint(f.claim, (f.id,)) for f in findings[:MAX_FALLBACK_POINTS])
    refuted = [f"Hypothesis not supported: {h}" for h in _refuted(inp)]
    limits = [
        "No written conclusion is available: this summary only repeats the findings' claims.",
        *refuted,
        *limits,
    ]
    levels: list[Confidence] = [f.confidence for f in findings]
    ceiling = confidence_ceiling(inp)
    conf = final_confidence(lowest(*levels), ceiling)
    return Synthesis(
        answer,
        points,
        tuple(limits[:MAX_LIMITS]),
        conf,
        inp.partial,
        reason,
        tokens=tokens,
        findings=len(findings),
        **_conf_fields(ceiling, None),
    )


def _refuted(inp: SynthesisInput) -> list[str]:
    return [_clip(h.statement, 160) for h in inp.hypotheses if h.status == "refuted"]


def _sentence(text: str) -> str:
    t = text.strip()
    return t if t.endswith((".", "!", "?")) else t + "."


class Synthesizer:
    def __init__(
        self,
        model: BaseChatModel,
        *,
        budgets: ContextBudgets = DEFAULT_BUDGETS,
        counter: TokenCounter = DEFAULT_COUNTER,
        on_context: OnContext | None = None,
    ) -> None:
        self.model = model
        self.budgets = budgets
        self.counter = counter
        self.on_context = on_context

    def messages(self, inp: SynthesisInput) -> list[BaseMessage]:
        """The prompt, built through the isolated synthesizer context (objective, hypotheses and
        findings only)."""
        built = build_synthesizer_context(
            system_rules=SYSTEM,
            objective=inp.objective,
            instruction=render_instruction(inp),
            findings=[finding_item(f, float(i)) for i, f in enumerate(inp.findings)],
            hypotheses=render_hypotheses(inp.hypotheses, inp.gaps),
            budgets=self.budgets,
            counter=self.counter,
        )
        if self.on_context is not None:
            with contextlib.suppress(Exception):  # telemetry never breaks the answer
                self.on_context(built)
        return built.as_langchain_messages()

    def synthesize(self, inp: SynthesisInput) -> Synthesis:
        """Never raises."""
        if not inp.findings:
            return fallback_synthesis(inp, "no_findings")
        tokens = 0
        try:
            messages = self.messages(inp)
            response = self.model.invoke(messages)
            tokens = _tokens(response, messages)
            reply, errors = _parse(_text(response))
            if reply is None:
                repair = repair_messages(messages, _text(response), errors)
                response2 = self.model.invoke(repair)
                tokens += _tokens(response2, repair)
                reply, errors = _parse(_text(response2))
        except Exception as exc:
            return fallback_synthesis(
                inp, f"model_error: {type(exc).__name__}: {str(exc)[:160]}", tokens=tokens
            )
        if reply is None:
            return fallback_synthesis(
                inp, f"invalid_reply: {'; '.join(errors)[:200]}", tokens=tokens
            )
        return self._ground(inp, reply, tokens)

    def _ground(self, inp: SynthesisInput, reply: SynthesisReply, tokens: int) -> Synthesis:
        counts = count_facts(inp.findings, inp.hypotheses)
        by_id: dict[str, FindingFacts] = {f.id: f for f in inp.findings}
        known = Known.of(inp.findings, counts)
        answer = ground_text(reply.answer, known)
        dropped = list(answer.dropped)
        if not answer.kept:
            return fallback_synthesis(
                inp, "ungrounded: no sentence of the answer survived", tokens=tokens
            )
        points: list[KeyPoint] = []
        for kp in reply.key_points:
            cited, why = check_key_point(
                kp.text, kp.finding_ids, by_id, counts, rejected=inp.rejected_ids
            )
            if why:
                dropped.append(f"key point {_clip(kp.text, 100)} ({why})")
            else:
                points.append(KeyPoint(kp.text.strip(), cited))
        limits: list[str] = []
        for lim in reply.limits:
            g = ground_text(lim, known)
            dropped.extend(g.dropped)
            if g.kept:
                limits.append(" ".join(g.kept))
        for extra in deterministic_limits(inp):
            if extra not in limits:
                limits.append(extra)
        if dropped:
            limits.append(
                f"{len(dropped)} statement(s) written for this summary were removed because they "
                "quoted figures or findings that the verified results do not contain."
            )
        ceiling = confidence_ceiling(inp)
        return Synthesis(
            " ".join(answer.kept),
            tuple(points),
            tuple(limits[:MAX_LIMITS]),
            final_confidence(reply.confidence, ceiling),
            inp.partial,
            dropped=tuple(dropped),
            tokens=tokens,
            findings=len(inp.findings),
            **_conf_fields(ceiling, reply.confidence),
        )
