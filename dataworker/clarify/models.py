"""Clarification data model: questions with concrete options, and the resolved objective."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_QUESTIONS = 2
MIN_OPTIONS = 2
MAX_OPTIONS = 4
MAX_QUESTION_TEXT = 200
MAX_LABEL = 100

OptionId = Annotated[str, Field(min_length=1, max_length=16)]


class ClarifyOption(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: OptionId
    label: str = Field(min_length=1, max_length=MAX_LABEL)
    metric: str | None = None  # semantic-layer metric name this option selects, if any


class ClarifyingQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, max_length=16)
    term: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=MAX_QUESTION_TEXT)
    options: list[ClarifyOption] = Field(min_length=MIN_OPTIONS, max_length=MAX_OPTIONS)
    default: OptionId
    source: Literal["semantic", "llm"] = "semantic"

    @model_validator(mode="after")
    def _check(self) -> ClarifyingQuestion:
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError("option ids must be unique")
        if self.default not in ids:
            raise ValueError("default must be one of the option ids")
        return self

    def option(self, option_id: str) -> ClarifyOption:
        return next(o for o in self.options if o.id == option_id)

    @property
    def default_option(self) -> ClarifyOption:
        return self.option(self.default)


class ResolvedAnswer(BaseModel):
    """How one question was settled: a chosen option, free text, or an assumed default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str
    term: str
    option_id: str | None = None
    free_text: str | None = None
    assumed: bool = False  # True when nobody answered and the default was used
    summary: str  # one human-readable line, e.g. "revenue = revenue_incl_freight"


class ClarifiedObjective(BaseModel):
    """The objective after clarification, as plain text for downstream prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_objective: str
    objective: str  # original objective plus a "Clarifications" block
    metric_definitions: list[str] = Field(default_factory=list)  # MetricDef.render() texts
    metrics: list[str] = Field(default_factory=list)  # names of the pinned semantic-layer metrics
    answers: list[ResolvedAnswer] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
