"""Ambiguity detection: semantic-layer terms first, then an optional LLM check.

The semantic layer is deterministic and free, so it always runs. The LLM check only fills the
remaining question budget (never more than MAX_QUESTIONS in total) and can never block a run:
any model error or unparseable reply simply yields no extra questions.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from dataworker.clarify.models import (
    MAX_LABEL,
    MAX_OPTIONS,
    MAX_QUESTION_TEXT,
    MAX_QUESTIONS,
    MIN_OPTIONS,
    ClarifyingQuestion,
    ClarifyOption,
)
from dataworker.text2sql.semantic import Ambiguity, SemanticLayer, default_layer

log = logging.getLogger(__name__)

MAX_OBJECTIVE_IN_PROMPT = 2_000
_LETTERS = "abcd"

SYSTEM_PROMPT = """\
You check whether a data analysis objective is ambiguous in a way that would change the answer \
(which metric definition, which time period, which population or filter).
Reply with ONLY a JSON object: {"questions": [{"term": "<word>", "question": "<one short \
question>", "options": ["<option>", "<option>"], "default": <0-based index of the most \
common choice>}]}.
Rules: at most %(max)d questions; 2 to 4 concrete options each; ask only what the user must \
decide, never what could be found by looking at the data; skip terms already covered. If the \
objective is clear reply {"questions": []}."""


@dataclass(frozen=True)
class Detection:
    questions: list[ClarifyingQuestion]
    tokens_used: int = 0


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class AmbiguityDetector:
    def __init__(
        self,
        layer: SemanticLayer | None = None,
        model: BaseChatModel | None = None,
        *,
        max_questions: int = MAX_QUESTIONS,
        defaults: Mapping[str, str] | None = None,
    ) -> None:
        """`defaults` maps an ambiguous term to the metric used when nobody answers. It overrides
        the term's `default` in the semantic layer, which falls back to the first candidate."""
        self._layer = layer
        self._model = model
        self._max = max(0, min(max_questions, MAX_QUESTIONS))
        self._defaults = dict(defaults or {})

    @property
    def layer(self) -> SemanticLayer:
        return self._layer or default_layer()

    def detect(self, objective: str) -> Detection:
        questions = [self._semantic_question(a) for a in self.layer.ambiguity(objective)]
        questions = questions[: self._max]
        tokens = 0
        if self._model is not None and len(questions) < self._max:
            extra, tokens = self._llm_questions(objective, questions)
            questions.extend(extra[: self._max - len(questions)])
        numbered = [q.model_copy(update={"id": f"q{i}"}) for i, q in enumerate(questions, 1)]
        return Detection(numbered, tokens)

    # --- semantic layer ---
    def _semantic_question(self, amb: Ambiguity) -> ClarifyingQuestion:
        cands = amb.candidates[:MAX_OPTIONS]
        options = [
            ClarifyOption(
                id=_LETTERS[i],
                label=_clip(f"{m.name}: {m.description}", MAX_LABEL),
                metric=m.name,
            )
            for i, m in enumerate(cands)
        ]
        wanted = self._defaults.get(amb.term) or amb.default  # explicit override, then the layer
        default = next((o.id for o in options if o.metric == wanted), options[0].id)
        return ClarifyingQuestion(
            id="q?",
            term=amb.term,
            text=_clip(amb.clarification, MAX_QUESTION_TEXT),
            options=options,
            default=default,
            source="semantic",
        )

    # --- LLM check ---
    def _llm_questions(
        self, objective: str, have: Sequence[ClarifyingQuestion]
    ) -> tuple[list[ClarifyingQuestion], int]:
        assert self._model is not None
        covered = ", ".join(q.term for q in have) or "(none)"
        messages: list[BaseMessage] = [
            SystemMessage(SYSTEM_PROMPT % {"max": self._max - len(have)}),
            HumanMessage(
                f"Objective: {objective[:MAX_OBJECTIVE_IN_PROMPT]}\n"
                f"Already covered terms: {covered}"
            ),
        ]
        try:
            reply = self._model.invoke(messages)
        except Exception as exc:  # a failing check must never block the run
            log.warning("clarification LLM check failed: %s: %s", type(exc).__name__, exc)
            return [], 0
        usage = getattr(reply, "usage_metadata", None) or {}
        tokens = int(usage.get("total_tokens", 0) or 0)
        content = reply.content if isinstance(reply.content, str) else json.dumps(reply.content)
        covered_terms = {q.term.lower() for q in have}
        out: list[ClarifyingQuestion] = []
        for raw in _parse_items(content):
            q = _llm_question(raw)
            if q is not None and q.term.lower() not in covered_terms:
                covered_terms.add(q.term.lower())
                out.append(q)
        return out, tokens


def _parse_items(content: str) -> list[Any]:
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    items = data.get("questions") if isinstance(data, dict) else None
    return items if isinstance(items, list) else []


def _llm_question(raw: Any) -> ClarifyingQuestion | None:
    if not isinstance(raw, dict):
        return None
    labels = [str(o).strip() for o in raw.get("options") or [] if str(o).strip()]
    labels = list(dict.fromkeys(labels))[:MAX_OPTIONS]
    text, term = str(raw.get("question") or "").strip(), str(raw.get("term") or "").strip()
    if len(labels) < MIN_OPTIONS or not text:
        return None
    default = raw.get("default")
    index = default if isinstance(default, int) and 0 <= default < len(labels) else 0
    try:
        return ClarifyingQuestion(
            id="q?",
            term=_clip(term or "objective", 80),
            text=_clip(text, MAX_QUESTION_TEXT),
            options=[
                ClarifyOption(id=_LETTERS[i], label=_clip(lbl, MAX_LABEL))
                for i, lbl in enumerate(labels)
            ],
            default=_LETTERS[index],
            source="llm",
        )
    except ValidationError:
        return None
