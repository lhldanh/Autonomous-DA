"""Turn the user's reply into resolved answers and a `ClarifiedObjective`.

Accepted replies, for N questions: a single option id / number / metric name ("b", "2",
"revenue_incl_freight"); one segment per question separated by newline, ";" or "," in question
order ("b, a"); labelled segments ("q2: a; q1=b"); or free text ("revenue including freight").
A question without an answer falls back to its default and is recorded as an assumption.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dataworker.clarify.models import (
    ClarifiedObjective,
    ClarifyingQuestion,
    ResolvedAnswer,
)
from dataworker.text2sql.semantic import MetricDef, SemanticLayer, default_layer

_LABELLED = re.compile(r"^\s*(q\d+)\s*[:=\-]\s*(.+?)\s*$", re.IGNORECASE)


def _match_option(question: ClarifyingQuestion, segment: str) -> str | None:
    s = segment.strip().strip(".)").lower()
    if not s:
        return None
    ids = {o.id.lower(): o.id for o in question.options}
    if s in ids:
        return ids[s]
    if s.isdigit() and 1 <= int(s) <= len(question.options):
        return question.options[int(s) - 1].id
    for o in question.options:
        if o.metric and s == o.metric.lower():
            return o.id
    named = [o.id for o in question.options if o.metric and o.metric.lower() in s.split()]
    return named[0] if len(named) == 1 else None


def _segments(text: str, n_questions: int) -> list[str]:
    parts = [p for p in re.split(r"[\n;]+", text) if p.strip()]
    if len(parts) == 1 and n_questions > 1:
        parts = [p for p in parts[0].split(",") if p.strip()]
    return parts


def parse_answer(
    text: str,
    questions: Sequence[ClarifyingQuestion],
    layer: SemanticLayer | None = None,
) -> list[ResolvedAnswer]:
    layer = layer or default_layer()
    by_q: dict[str, str] = {}
    unlabelled: list[str] = []
    for seg in _segments(text or "", len(questions)):
        m = _LABELLED.match(seg)
        if m and m.group(1).lower() in {q.id for q in questions}:
            by_q[m.group(1).lower()] = m.group(2)
        else:
            unlabelled.append(seg.strip())
    free = [q for q in questions if q.id not in by_q]
    for q, seg in zip(free, unlabelled, strict=False):
        by_q[q.id] = seg
    if len(questions) == 1 and questions[0].id not in by_q and (text or "").strip():
        by_q[questions[0].id] = text.strip()  # one question: the whole reply is the answer
    return [_resolve_one(q, by_q.get(q.id), layer) for q in questions]


def _resolve_one(
    question: ClarifyingQuestion, raw: str | None, layer: SemanticLayer
) -> ResolvedAnswer:
    if raw is not None:
        option_id = _match_option(question, raw)
        if option_id is not None:
            opt = question.option(option_id)
            return ResolvedAnswer(
                question_id=question.id,
                term=question.term,
                option_id=option_id,
                summary=f"{question.term} = {opt.metric or opt.label}",
            )
        return ResolvedAnswer(
            question_id=question.id,
            term=question.term,
            free_text=raw[:300],
            summary=f"{question.term}: {raw[:300]} (user's words)",
        )
    opt = question.default_option
    return ResolvedAnswer(
        question_id=question.id,
        term=question.term,
        option_id=opt.id,
        assumed=True,
        summary=f"{question.term} = {opt.metric or opt.label} (assumed default)",
    )


def build_clarified(
    objective: str,
    questions: Sequence[ClarifyingQuestion],
    answers: Sequence[ResolvedAnswer],
    layer: SemanticLayer | None = None,
) -> ClarifiedObjective:
    layer = layer or default_layer()
    qmap = {q.id: q for q in questions}
    defs: dict[str, MetricDef] = {}
    assumptions: list[str] = []
    for a in answers:
        q = qmap[a.question_id]
        if a.free_text is not None:
            # Pin governed definitions when the user's own words name one ("incl. freight").
            for m in layer.resolve_metrics(a.free_text):
                defs.setdefault(m.name, m)
        elif a.option_id is not None and (metric := q.option(a.option_id).metric):
            defs.setdefault(metric, layer.get(metric))
        if a.assumed:
            assumptions.append(
                f"Assumed {a.summary.removesuffix(' (assumed default)')} "
                f"because the question was not answered."
            )
    text = objective
    if answers:
        text += "\n\nClarifications:\n" + "\n".join(f"- {a.summary}" for a in answers)
    return ClarifiedObjective(
        original_objective=objective,
        objective=text,
        metric_definitions=[m.render() for m in defs.values()],
        metrics=list(defs),
        answers=list(answers),
        assumptions=assumptions,
    )
