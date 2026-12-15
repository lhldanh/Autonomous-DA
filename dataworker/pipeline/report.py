"""The markdown report. A pure function of the plan tree and the stored artifacts, so it works
without an LLM, after a resume, and after a partial run: findings, the SQL that produced them,
and every caveat the pipeline knows about.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dataworker.execution import ArtifactStore
from dataworker.planning import PlanStep, PlanTree, StepStatus

HEAD_ROWS = 5
MAX_CELL = 40
SUMMARY_COLS = 6


@dataclass(frozen=True)
class StepEvidence:
    step: PlanStep
    artifact_id: str
    sql: str  # the normalized statement that actually ran
    row_count: int
    truncated: bool
    elapsed_ms: int
    columns: list[str]
    head: list[list[Any]]

    @property
    def empty(self) -> bool:
        return self.row_count == 0


def load_evidence(
    tree: PlanTree, store: ArtifactStore, *, head_rows: int = HEAD_ROWS
) -> tuple[list[StepEvidence], list[str]]:
    """Evidence of every done step, plus the ids of steps whose artifact could not be read."""
    out: list[StepEvidence] = []
    missing: list[str] = []
    for step in tree.steps:
        if step.status is not StepStatus.DONE:
            continue
        aid = step.artifact_ids[0] if step.artifact_ids else None
        try:
            if aid is None:
                raise LookupError("no artifact")
            prov = store.read_provenance(aid)
            frame = store.read_table(aid).head(head_rows)
        except Exception:
            missing.append(step.id)
            continue
        out.append(
            StepEvidence(
                step=step,
                artifact_id=aid,
                sql=prov.normalized_sql,
                row_count=prov.row_count,
                truncated=prov.truncated,
                elapsed_ms=prov.elapsed_ms,
                columns=list(frame.columns),
                head=[list(r) for r in frame.rows()],
            )
        )
    return out, missing


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= MAX_CELL else text[: MAX_CELL - 3] + "..."


def markdown_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not columns:
        return ""
    lines = [
        "| " + " | ".join(_cell(c) for c in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def summarize_result(columns: Sequence[str], head: Sequence[Sequence[Any]], row_count: int) -> str:
    """One line for the findings ledger: the answer itself when it is a single row."""
    if row_count == 0 or not head:
        return "no rows"
    if row_count == 1:
        pairs = [f"{c}={_cell(v)}" for c, v in zip(columns, head[0], strict=False)]
        return ", ".join(pairs[:SUMMARY_COLS])
    first = ", ".join(
        f"{c}={_cell(v)}" for c, v in list(zip(columns, head[0], strict=False))[:SUMMARY_COLS]
    )
    return f"{row_count} rows; first: {first}"


def step_caveats(
    tree: PlanTree, evidence: Sequence[StepEvidence], missing: Sequence[str]
) -> list[str]:
    notes: list[str] = []
    for step in tree.steps:
        if step.status is StepStatus.FAILED:
            why = f": {step.caveat}" if step.caveat else ""
            notes.append(f"Step {step.id} ({step.description}) could not be answered{why}")
        elif step.status is StepStatus.PENDING:
            notes.append(f"Step {step.id} ({step.description}) was not executed.")
        elif step.status is StepStatus.REJECTED:
            notes.append(f"Step {step.id} ({step.description}) was rejected by the verifier.")
    for e in evidence:
        if e.step.caveat:
            notes.append(f"Step {e.step.id}: {e.step.caveat}")
        if e.empty:
            notes.append(f"Step {e.step.id} returned no rows; the claim it supports is weak.")
        if e.truncated:
            notes.append(f"Step {e.step.id} result was truncated at the row cap.")
    notes += [f"Step {sid}: its stored result could not be read." for sid in missing]
    return notes


def build_sql_section(evidence: Sequence[StepEvidence]) -> list[str]:
    lines = ["## SQL used", ""]
    if not evidence:
        return [*lines, "No SQL was executed successfully.", ""]
    for e in evidence:
        lines += [
            f"### {e.step.id}: {e.step.description}",
            "",
            "```sql",
            e.sql,
            "```",
            f"_{e.row_count} row(s), {e.elapsed_ms} ms, artifact `{e.artifact_id}`_",
            "",
        ]
    return lines


def build_markdown_report(
    objective: str,
    tree: PlanTree | None,
    evidence: Sequence[StepEvidence],
    *,
    missing: Sequence[str] = (),
    assumptions: Sequence[str] = (),
    footer: Sequence[str] = (),
) -> str:
    lines = [f"# Report: {objective}", ""]
    if tree is None:
        return "\n".join([*lines, "No plan was produced, so no analysis was run.", ""])

    lines += ["## Findings", ""]
    if not evidence:
        lines += ["No step produced a result.", ""]
    for n, e in enumerate(evidence, 1):
        lines += [
            f"{n}. **{e.step.description}** - "
            f"{summarize_result(e.columns, e.head, e.row_count)} (`{e.step.id}`)",
            "",
        ]
        if e.row_count > 1:
            lines += [markdown_table(e.columns, e.head), ""]
            if e.row_count > len(e.head):
                lines += [f"_showing the first {len(e.head)} of {e.row_count} rows_", ""]

    lines += ["## Hypotheses investigated", ""]
    for h in tree.hypotheses:
        steps = ", ".join(f"{s.id} ({s.status.value})" for s in tree.steps_for(h.id))
        lines.append(f"- {h.statement} [{steps}]")
    lines.append("")

    lines += build_sql_section(evidence)

    caveats = [
        *step_caveats(tree, evidence, missing),
        *assumptions,
        "The SQL was written by a language model. The check applied was that each query ran and "
        "returned data; the results were not independently re-derived.",
    ]
    lines += ["## Caveats", "", *(f"- {c}" for c in caveats), ""]
    if footer:
        lines += ["## Run", "", *(f"- {f}" for f in footer), ""]
    return "\n".join(lines)


def safe_evidence(
    tree: PlanTree | None, store: ArtifactStore
) -> tuple[list[StepEvidence], list[str]]:
    if tree is None:
        return [], []
    with contextlib.suppress(Exception):
        return load_evidence(tree, store)
    return [], []
