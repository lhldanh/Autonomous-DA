"""The markdown report. A pure function of the plan tree and the stored artifacts, so it works
without an LLM, after a resume, and after a partial run: findings, the SQL that produced them,
and every caveat the pipeline knows about.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from dataworker.execution import ArtifactStore
from dataworker.planning import Hypothesis, HypothesisStatus, PlanStep, PlanTree, StepStatus
from dataworker.verification import FindingEvidence, audit_report

HEAD_ROWS = 5
FULL_TABLE_ROWS = 15  # a table of up to this many rows is shown whole
MAX_CELL = 40
SUMMARY_COLS = 8
SUMMARY_ROWS = 5
MAX_SUMMARY = 300  # the orchestrator's FindingRef.claim cap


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
            table = store.read_table(aid)
            frame = table.head(FULL_TABLE_ROWS if table.height <= FULL_TABLE_ROWS else head_rows)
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


def format_value(value: Any) -> str:
    """A cell as the report prints it: thousands separators, 2 decimals (4 below 1), so that a
    sentence quoting it can be traced back to the artifact (verification matches within half a
    unit of the last printed digit)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value.is_integer() and abs(value) < 1e15:
            return f"{int(value):,}"
        return f"{value:,.2f}" if abs(value) >= 1 else f"{value:.4f}"
    return str(value)


def _cell(value: Any, limit: int = MAX_CELL) -> str:
    text = " ".join(format_value(value).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def markdown_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not columns:
        return ""
    lines = [
        "| " + " | ".join(_cell(c) for c in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def summarize_result(
    columns: Sequence[str],
    head: Sequence[Sequence[Any]],
    row_count: int,
    *,
    max_rows: int = SUMMARY_ROWS,
    max_chars: int = MAX_SUMMARY,
) -> str:
    """Compact summary that carries the values: the answer itself for a single row, else the row
    count, the column names and up to `max_rows` rows (fewer if `max_chars` would be exceeded;
    rows are dropped whole, never cut in the middle of a number)."""
    if row_count == 0 or not head:
        return "no rows"
    cols = list(columns)
    if row_count == 1:
        pairs = [f"{c}={_cell(v, 24)}" for c, v in zip(cols, head[0], strict=False)]
        return _clip_whole(", ".join(pairs[:SUMMARY_COLS]), max_chars)
    prefix = f"{row_count} rows [{', '.join(cols[:SUMMARY_COLS])}]: "
    rows = ["(" + ", ".join(_cell(v, 24) for v in r[:SUMMARY_COLS]) + ")" for r in head[:max_rows]]
    text, shown = prefix + rows[0], 1
    for r in rows[1:]:
        if len(text) + 2 + len(r) > max_chars - 4:  # keep room for the trailing " ..."
            break
        text += "; " + r
        shown += 1
    if shown < row_count:
        text += " ..."
    return _clip_whole(text, max_chars)


def _clip_whole(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 4].rstrip(", ;") + " ..."


def step_caveats(
    tree: PlanTree, evidence: Sequence[StepEvidence], missing: Sequence[str]
) -> list[str]:
    notes: list[str] = []
    for step in tree.steps:
        if step.status is StepStatus.FAILED:
            why = f": {step.caveat}" if step.caveat else ""
            notes.append(f"Step {step.id} ({step.description}) could not be answered{why}")
        elif step.status is StepStatus.PENDING and step.attempts > 0 and step.caveat:
            # run, rejected by verification and put back for a retry that never happened
            notes.append(
                f"Step {step.id} ({step.description}) ran {step.attempts} time(s) but its result "
                f"was rejected by verification and it could not be re-run: {step.caveat}"
            )
        elif step.status is StepStatus.PENDING:
            blocked = [d for d in step.depends_on if tree.step(d).status is not StepStatus.DONE]
            why = f" because step {', '.join(blocked)} has no accepted result" if blocked else ""
            notes.append(f"Step {step.id} ({step.description}) was not executed{why}.")
        elif step.status is StepStatus.REJECTED:
            notes.append(f"Step {step.id} ({step.description}) was rejected by the verifier.")
        elif step.status is StepStatus.CANCELLED:
            notes.append(f"Step {step.id} ({step.description}) was cancelled before it started.")
    for e in evidence:
        if e.step.caveat:
            notes.append(f"Step {e.step.id}: {e.step.caveat}")
        if e.empty:
            notes.append(f"Step {e.step.id} returned no rows; the claim it supports is weak.")
        if e.truncated:
            notes.append(f"Step {e.step.id} result was truncated at the row cap.")
    notes += [f"Step {sid}: its stored result could not be read." for sid in missing]
    return notes


@dataclass(frozen=True)
class SqlCall:
    """A successful data-reading tool call that is not a plan step's own evidence."""

    tool: str
    artifact_id: str
    sql: str
    row_count: int
    elapsed_ms: int


DATA_READING_TOOLS = frozenset({"execute_sql", "materialize_rollup"})


def load_sql_calls(
    events: Sequence[Any], store: ArtifactStore, *, skip: Collection[str] = ()
) -> list[SqlCall]:
    """Every successful data-reading call recorded in the run's events (execute_sql,
    materialize_rollup), one per artifact and in call order, whether or not a plan step finished."""
    seen = set(skip)
    out: list[SqlCall] = []
    for ev in events:
        payload = getattr(ev, "payload", None) or {}
        if payload.get("tool") not in DATA_READING_TOOLS:
            continue
        if str(getattr(ev.event_type, "value", ev.event_type)) != "tool_result":
            continue
        for aid in payload.get("artifact_ids") or []:
            if aid in seen:
                continue
            seen.add(aid)
            with contextlib.suppress(Exception):
                prov = store.read_provenance(aid)
                out.append(
                    SqlCall(
                        str(payload["tool"]),
                        aid,
                        prov.normalized_sql,
                        prov.row_count,
                        prov.elapsed_ms,
                    )
                )
    return out


def build_sql_section(evidence: Sequence[StepEvidence], calls: Sequence[SqlCall] = ()) -> list[str]:
    lines = ["## SQL used", ""]
    if not evidence and not calls:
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
    for c in calls:
        lines += [
            f"### {c.tool}",
            "",
            "```sql",
            c.sql,
            "```",
            f"_{c.row_count} row(s), {c.elapsed_ms} ms, artifact `{c.artifact_id}`_",
            "",
        ]
    return lines


def refuted_line(tree: PlanTree, h: Hypothesis) -> str:
    """`Refuted: <hypothesis> (evidence f-...)`: the finding ids of the hypothesis' steps."""
    ids = [s.result_summary_id for s in tree.steps_for(h.id) if s.result_summary_id]
    evidence = f" (evidence {', '.join(ids[:3])})" if ids else ""
    return f"Refuted: {h.statement}{evidence}"


def refuted_lines(tree: PlanTree | None) -> list[str]:
    """One `Refuted: ...` line per refuted hypothesis (for the partial report)."""
    if tree is None:
        return []
    return [refuted_line(tree, h) for h in tree.hypotheses if h.status is HypothesisStatus.REFUTED]


def build_markdown_report(
    objective: str,
    tree: PlanTree | None,
    evidence: Sequence[StepEvidence],
    *,
    missing: Sequence[str] = (),
    assumptions: Sequence[str] = (),
    extra_caveats: Sequence[str] = (),
    footer: Sequence[str] = (),
    answer: Sequence[str] = (),
) -> str:
    lines = [f"# Report: {objective}", ""]
    if tree is None:
        return "\n".join([*lines, "No plan was produced, so no analysis was run.", ""])

    lines += [*answer, "## Findings", ""]
    if not evidence:
        lines += ["No step produced a result.", ""]
    for n, e in enumerate(evidence, 1):
        lines += [
            f"{n}. **{e.step.description}** - "
            f"{summarize_result(e.columns, e.head, e.row_count)} (`{e.step.id}`)",
            "",
        ]
        if e.head:
            lines += ["Key results:", "", markdown_table(e.columns, e.head), ""]
            if e.row_count > len(e.head):
                lines += [f"_(showing {len(e.head)} of {e.row_count} rows)_", ""]

    lines += ["## Hypotheses investigated", ""]
    for h in tree.hypotheses:
        steps = ", ".join(f"{s.id} ({s.status.value})" for s in tree.steps_for(h.id))
        if h.status is HypothesisStatus.REFUTED:  # an answer the data gave, not a failure
            lines.append(f"- {refuted_line(tree, h)} [{steps}]")
        else:
            lines.append(f"- {h.statement} [{steps}]")
    lines.append("")

    lines += build_sql_section(evidence)

    caveats = [
        *step_caveats(tree, evidence, missing),
        *assumptions,
        *extra_caveats,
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


# -- audit helpers ------------------------------------------------------------------------

# Sections that restate plan text, SQL or run metadata rather than claim anything about the data.
_NOT_CLAIMS = frozenset({"Answer", "Hypotheses investigated", "SQL used", "Caveats", "Run"})
_BOLD = re.compile(r"\*\*.*?\*\*")


def claims_text(markdown: str) -> str:
    """The part of the report that states results (findings and their key-results tables), for
    `audit_report`. Plan wording (bold step descriptions, hypotheses), SQL, caveats and run
    metadata are left out: their numbers are not claims about the data."""
    keep: list[str] = []
    skip = False
    for line in markdown.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            skip = line[3:].strip() in _NOT_CLAIMS
        if not skip:
            keep.append(_BOLD.sub("", line))
    return "\n".join(keep)


def llm_latency_lines(calls: Sequence[tuple[str, int]]) -> list[str]:
    """`(caller, duration_ms)` per LLM call -> one line per caller for the Run section."""
    by_caller: dict[str, list[int]] = {}
    for caller, ms in calls:
        by_caller.setdefault(caller, []).append(ms)
    return [
        f"LLM latency, {caller}: {len(ms)} call(s), " + ", ".join(f"{m / 1000:.1f} s" for m in ms)
        for caller, ms in by_caller.items()
    ]


MAX_CLAIM_CAVEATS = 5


def audit_claims(
    markdown: str, evidence: Sequence[FindingEvidence], *, clip: int = 120
) -> tuple[list[str], str | None]:
    """L3 over the report's findings: a caveat per figure that traces to no stored result, and a
    one-line coverage summary (None when the report quotes no figure)."""
    audit = audit_report(claims_text(markdown), evidence)
    caveats = [
        f"Not traced to any stored result: {', '.join(m.unmatched_numbers)} in "
        f'"{" ".join(m.claim.text.split())[:clip]}"'
        for m in audit.unsupported[:MAX_CLAIM_CAVEATS]
    ]
    if len(audit.unsupported) > MAX_CLAIM_CAVEATS:
        caveats.append(f"{len(audit.unsupported) - MAX_CLAIM_CAVEATS} more unsupported figures.")
    if not audit.mappings:
        return caveats, None
    supported = len(audit.mappings) - len(audit.unsupported) - len(audit.labeled_unverified)
    return caveats, (
        f"claim coverage: {supported}/{len(audit.mappings)} quantitative statements trace to a "
        f"stored result ({audit.coverage:.0%})"
    )
