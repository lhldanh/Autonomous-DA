"""Gold task schema and loader (ADA-17).

A gold task pairs a natural-language question with reference SQL, an expected answer and the
evidence (tables/columns/filters) a correct answer must be based on. Reference SQL stays in the
subset common to PostgreSQL and Spark SQL and uses unqualified table names (``orders``, not
``olist.orders``): the connector registers every table as a view with its bare name, and
PostgreSQL runs it with ``search_path=olist``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
OLIST_DIR = REPO_ROOT / "benchmarks" / "olist"
TASKS_DIR = OLIST_DIR / "tasks"
SCHEMA_PATH = OLIST_DIR / "task.schema.json"
EXPECTED_COUNTS_PATH = REPO_ROOT / "infra" / "olist_expected_counts.json"

Scalar = int | float | str | bool | None
Difficulty = Literal["easy", "medium", "hard"]
Category = Literal[
    "aggregate",
    "join",
    "time_window",
    "top_n",
    "ratio",
    "payments",
    "reviews",
    "geography",
    "ambiguous_metric",
    "duplicate_join_trap",
    # added with gold suite v1 (ADA-233)
    "multi_hop_join",
    "window_function",
    "cohort",
    "conditional_aggregate",
    "percentile",
    "date_arithmetic",
    "set_logic",
    "data_quality_trap",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScalarAnswer(_Strict):
    type: Literal["scalar"] = "scalar"
    value: Scalar


class TableAnswer(_Strict):
    type: Literal["table"] = "table"
    columns: list[str] = Field(min_length=1)
    rows: list[list[Scalar]]

    @model_validator(mode="after")
    def _rectangular(self) -> TableAnswer:
        for row in self.rows:
            if len(row) != len(self.columns):
                raise ValueError("every row must have one value per column")
        return self


Answer = Annotated[ScalarAnswer | TableAnswer, Field(discriminator="type")]


class ComparisonRules(_Strict):
    """How a produced result is compared with the expected answer.

    Numbers compare equal when ``|a-b| <= max(abs_tol, rel_tol*|b|)``. Strings are compared
    after trimming (and lower-casing unless ``case_sensitive``). Column *names* never matter:
    columns are matched by position, or, unless ``column_order_sensitive``, by finding the
    column permutation that matches. Extra or missing columns and rows fail.
    """

    order_sensitive: bool = False  # rows must come in the expected order (top-N, time series)
    column_order_sensitive: bool = False
    case_sensitive: bool = False
    abs_tol: float = Field(default=0.0, ge=0)
    rel_tol: float = Field(default=0.0, ge=0)


class Evidence(_Strict):
    """What a correct answer must be based on (used by later verifier/evidence evals)."""

    tables: list[str] = Field(min_length=1)
    columns: list[str] = Field(min_length=1)  # "table.column"
    filters: list[str] = Field(default_factory=list)  # human-readable predicates
    joins: list[str] = Field(default_factory=list)  # e.g. "order_items.order_id = orders.order_id"


class Alternative(_Strict):
    """Another accepted interpretation of an ambiguous question."""

    label: str
    description: str
    reference_sql: str
    expected_answer: Answer | None = None  # filled by `python -m dataworker.eval.gold fill`


class DatasetRef(_Strict):
    name: Literal["olist", "nyc_taxi"] = "olist"
    counts_sha256: str  # sha256 of the canonical expected-counts JSON


class GoldTask(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    question: str
    categories: list[Category] = Field(min_length=1)
    difficulty: Difficulty
    dataset: DatasetRef
    reference_sql: str
    expected_answer: Answer | None = None  # filled by `python -m dataworker.eval.gold fill`
    comparison: ComparisonRules = Field(default_factory=ComparisonRules)
    expected_evidence: Evidence
    ambiguous_metric: bool = False
    trap: bool = False
    # Ambiguous tasks: other accepted interpretations and the behaviour we want (ask, or state
    # the assumption). A result matching any interpretation counts as correct in execution
    # accuracy; which one matched is reported.
    alternatives: list[Alternative] = Field(default_factory=list)
    expected_clarification: str | None = None
    trap_description: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _flags_are_documented(self) -> GoldTask:
        if self.ambiguous_metric and not (self.alternatives and self.expected_clarification):
            raise ValueError("ambiguous_metric tasks need alternatives and expected_clarification")
        if not self.ambiguous_metric and (self.alternatives or self.expected_clarification):
            raise ValueError("alternatives/expected_clarification only apply to ambiguous tasks")
        if self.trap and not self.trap_description:
            raise ValueError("trap tasks need trap_description")
        return self

    @property
    def accepted_answers(self) -> list[tuple[str, Answer]]:
        """(label, answer) for the canonical answer and every alternative."""
        if self.expected_answer is None:
            raise ValueError(f"task {self.id} has no expected_answer yet")
        out: list[tuple[str, Answer]] = [("primary", self.expected_answer)]
        for alt in self.alternatives:
            if alt.expected_answer is None:
                raise ValueError(f"task {self.id} alternative {alt.label} has no expected_answer")
            out.append((alt.label, alt.expected_answer))
        return out


def dataset_counts_sha256(path: Path = EXPECTED_COUNTS_PATH) -> str:
    """Dataset version: hash of the pinned row counts (canonical JSON, sorted keys)."""
    counts: dict[str, Any] = json.loads(path.read_text())
    canonical = json.dumps(counts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def task_json_schema() -> dict[str, Any]:
    return GoldTask.model_json_schema()


def load_task(path: Path) -> GoldTask:
    return GoldTask.model_validate_json(path.read_text())


def load_tasks(
    tasks_dir: Path = TASKS_DIR, ids: list[str] | None = None, *, require_answers: bool = True
) -> list[GoldTask]:
    tasks = [load_task(p) for p in sorted(tasks_dir.glob("*.json"))]
    if ids:
        wanted = set(ids)
        unknown = wanted - {t.id for t in tasks}
        if unknown:
            raise ValueError(f"unknown task ids: {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in wanted]
    if require_answers:
        for t in tasks:
            _ = t.accepted_answers  # raises if unfilled
    return tasks


def task_set_sha256(tasks: list[GoldTask]) -> str:
    """Version of the task set itself (questions, SQL, answers, rules)."""
    payload = json.dumps(
        [t.model_dump(mode="json") for t in sorted(tasks, key=lambda t: t.id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


answer_adapter: TypeAdapter[ScalarAnswer | TableAnswer] = TypeAdapter(Answer)
