"""``PipelineSolver``: the full DataWorker pipeline (understand -> plan -> execute -> verify ->
report) as an eval solver.

The comparator needs a structured answer, so the solver extracts one:

* ``answer_source="artifact"`` (default, deterministic): the result table the last executed plan
  step stored in the artifact store, cell types restored from the connector's column types
  (DECIMAL arrives as text). No LLM is involved and the report text cannot change the answer.
* ``answer_source="report"``: the last markdown table of the final report (heuristic; the report
  only shows the first rows of each result, so tables longer than that fail by design).

Clarification is non-interactive: with ``clarification="assume"`` the pipeline never pauses, it
applies each ambiguous term's default and records it. The run is then ``clarified`` (the system
would have asked) and its answer is scored against the accepted interpretations as usual, so
"asked" and "correct" are reported separately. ``clarification="ask"`` lets the run pause and
stops there (clarified, not answered, not correct); ``"off"`` disables the flow.

Models and connector are injected, so the whole thing runs offline with fakes.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel

from dataworker.clarify.node import KIND_ASKED, KIND_ASSUMED, KIND_RESOLVED
from dataworker.connectors import ColumnInfo, Connector, QueryResult
from dataworker.db.models import EventType
from dataworker.eval.compare import comparable_rows
from dataworker.eval.solvers import DirectAnswer, SolverOutput
from dataworker.eval.tasks import GoldTask
from dataworker.execution import ArtifactStore, LocalArtifactStore
from dataworker.llm import InMemoryUsageRecorder
from dataworker.pipeline import Pipeline, build_pipeline
from dataworker.pipeline.report import markdown_table
from dataworker.planning import PlanTree, StepStatus

AnswerSource = Literal["artifact", "report"]
ClarificationMode = Literal["assume", "ask", "off"]
ModelFactoryBuilder = Callable[[str], Callable[[str], BaseChatModel]]  # run_id -> caller -> model
EVIDENCE_ROWS = 20


class TypeRecordingConnector:
    """Delegating connector that remembers the column types of every query it ran, by SQL text."""

    def __init__(self, inner: Connector) -> None:
        self._inner = inner
        self.column_types: dict[str, list[str]] = {}

    @property
    def capabilities(self) -> Any:
        return self._inner.capabilities

    def list_tables(self) -> list[str]:
        return self._inner.list_tables()

    def describe_table(self, name: str) -> Any:
        return self._inner.describe_table(name)

    def sample_data(self, name: str, limit: int = 20) -> QueryResult:
        return self._inner.sample_data(name, limit)

    def profile_data(self, name: str) -> Any:
        return self._inner.profile_data(name)

    def execute_query(
        self,
        sql: str,
        *,
        max_rows: int = 1000,
        timeout_s: float = 60.0,
        query_id: str | None = None,
    ) -> QueryResult:
        res = self._inner.execute_query(
            sql, max_rows=max_rows, timeout_s=timeout_s, query_id=query_id
        )
        self.column_types[sql.strip()] = [c.data_type for c in res.columns]
        return res

    def explain_query(self, sql: str) -> Any:
        return self._inner.explain_query(sql)

    def cancel_query(self, query_id: str) -> bool:
        return self._inner.cancel_query(query_id)

    def close(self) -> None:
        """The wrapped connector is shared across runs and owned by the caller."""


_NUMBER = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _cell_value(text: str) -> Any:
    s = text.strip().replace("\\|", "|")
    if s.lower() in {"", "none", "null", "nan"}:
        return None
    if _NUMBER.match(s):
        num = s.rstrip("%").replace(",", "")
        return float(num) if "." in num else int(num)
    return s


def _split_row(line: str) -> list[str]:
    body = line.strip()
    body = body[1:] if body.startswith("|") else body
    body = body[:-1] if body.endswith("|") and not body.endswith("\\|") else body
    return re.split(r"(?<!\\)\|", body)


def extract_report_table(markdown: str) -> tuple[list[str], list[list[Any]]] | None:
    """The last markdown pipe table in ``markdown`` (header, separator, rows), values typed."""
    lines = markdown.splitlines()
    found: tuple[list[str], list[list[Any]]] | None = None
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _SEPARATOR.match(lines[i + 1]) and "-" in lines[i + 1]:
            header = [c.strip() for c in _split_row(lines[i])]
            rows: list[list[Any]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                cells = _split_row(lines[j])
                if len(cells) == len(header):
                    rows.append([_cell_value(c) for c in cells])
                j += 1
            found = (header, rows)
            i = j
        else:
            i += 1
    return found


def last_result_artifact(tree: PlanTree) -> tuple[str, str] | None:
    """(step id, artifact id) of the last executed step that stored a result."""
    for step in reversed(tree.steps):
        if step.status is StepStatus.DONE and step.artifact_ids:
            return step.id, step.artifact_ids[0]
    return None


def artifact_answer(
    tree: PlanTree,
    store: ArtifactStore,
    column_types: Mapping[str, Sequence[str]] | None = None,
) -> DirectAnswer | None:
    """The primary (last executed) step's stored result as a typed ``DirectAnswer``."""
    picked = last_result_artifact(tree)
    if picked is None:
        return None
    _, aid = picked
    frame = store.read_table(aid)
    prov = store.read_provenance(aid)
    types = (column_types or {}).get(prov.normalized_sql.strip())
    columns = [
        ColumnInfo(name=c, data_type=(types[i] if types else ""))
        for i, c in enumerate(frame.columns)
    ]
    rows = comparable_rows(columns, [list(r) for r in frame.rows()])
    return DirectAnswer(columns=list(frame.columns), rows=rows, truncated=prov.truncated)


def render_evidence(answer: DirectAnswer | None) -> str:
    if answer is None:
        return "(no result table)"
    text = markdown_table(answer.columns, answer.rows[:EVIDENCE_ROWS])
    if len(answer.rows) > EVIDENCE_ROWS:
        text += f"\n({len(answer.rows) - EVIDENCE_ROWS} more rows not shown)"
    return text


class PipelineSolver:
    """Runs the real pipeline once per ``solve`` and extracts a structured answer."""

    name = "pipeline"

    def __init__(
        self,
        connector: Connector,
        model_factory: ModelFactoryBuilder,
        *,
        artifacts_dir: Path | None = None,
        answer_source: AnswerSource = "artifact",
        clarification: ClarificationMode = "assume",
        clarify_defaults: Mapping[str, str] | None = None,
        usage_recorder: InMemoryUsageRecorder | None = None,
        pipeline_kwargs: Mapping[str, Any] | None = None,
        pipeline_factory: Callable[..., Pipeline] = build_pipeline,
    ) -> None:
        self._connector = connector
        self._model_factory = model_factory  # called once per run with the run id
        self._store: ArtifactStore = LocalArtifactStore(
            artifacts_dir or Path(tempfile.mkdtemp(prefix="dataworker-eval-"))
        )
        self._source = answer_source
        self._clarification = clarification
        self._defaults = dict(clarify_defaults or {})
        self._recorder = usage_recorder  # if the models report to it, it supplies exact usage
        self._kwargs = dict(pipeline_kwargs or {})
        self._factory = pipeline_factory

    def solve(self, task: GoldTask, *, run_id: str) -> SolverOutput:
        out = SolverOutput(answer_source=self._source)
        proxy = TypeRecordingConnector(self._connector)
        kwargs: dict[str, Any] = dict(self._kwargs)
        if self._clarification != "off":
            kwargs.update(
                clarification=True,
                interactive=self._clarification == "ask",
                clarify_defaults=self._defaults or None,
            )
        try:
            pipe = self._factory(
                run_id=run_id,
                connector=proxy,
                chat_model_factory=self._model_factory(run_id),
                artifact_store=self._store,
                **kwargs,
            )
            result = pipe.run(task.question)
        except Exception as exc:
            out.error = f"pipeline_error: {type(exc).__name__}: {exc}"[:500]
            out.pipeline_status = "error"
            return out
        out.pipeline_status = result.status
        out.report = result.report
        self._fill_usage(out, pipe, run_id)
        self._fill_clarification(out, pipe, run_id, paused=result.status == "paused")
        tree = pipe.plan_repo.get_current(run_id)
        if tree is not None:
            out.steps = sum(1 for s in tree.steps if s.status is StepStatus.DONE)
        if result.status == "paused":
            out.error = "clarification_pending: the run paused for a question and was not answered"
            return out
        answer: DirectAnswer | None = None
        try:
            if self._source == "report":
                table = extract_report_table(result.report or "")
                answer = DirectAnswer(*table) if table else None
            elif tree is not None:
                answer = artifact_answer(tree, self._store, proxy.column_types)
        except Exception as exc:
            out.error = f"answer_extraction: {type(exc).__name__}: {exc}"[:500]
            return out
        out.answer = answer
        out.evidence = render_evidence(answer)
        if tree is not None:
            picked = last_result_artifact(tree)
            if picked is not None:
                out.sql = self._store.read_provenance(picked[1]).normalized_sql
        if answer is None:
            detail = "; ".join(result.errors)[:300]
            out.error = "no_result_table" + (f": {detail}" if detail else "")
        return out

    def _fill_usage(self, out: SolverOutput, pipe: Pipeline, run_id: str) -> None:
        events = pipe.sink.list_events(run_id)
        llm = [e for e in events if e.event_type is EventType.LLM_CALL]
        out.llm_calls = len(llm)
        out.input_tokens = sum(e.input_tokens or 0 for e in llm)
        out.output_tokens = sum(e.output_tokens or 0 for e in llm)
        if self._recorder is not None and self._recorder.totals(run_id).calls:
            totals = self._recorder.totals(run_id)  # includes retried attempts
            out.llm_calls = totals.calls
            out.input_tokens = totals.input_tokens
            out.output_tokens = totals.output_tokens
        out.model_versions = sorted(
            {str(e.payload["model"]) for e in llm if e.payload.get("model")}
        )

    def _fill_clarification(
        self, out: SolverOutput, pipe: Pipeline, run_id: str, *, paused: bool
    ) -> None:
        kinds: set[str] = set()
        assumed: list[str] = []
        for e in pipe.sink.list_events(run_id):
            kind = e.payload.get("kind")
            if kind in (KIND_ASKED, KIND_ASSUMED, KIND_RESOLVED):
                kinds.add(str(kind))
            if kind == KIND_ASSUMED:
                clarified = e.payload.get("clarified") or {}
                assumed += [a["summary"] for a in clarified.get("answers", []) if a.get("assumed")]
        out.clarified = paused or bool(kinds)
        out.assumptions = assumed
