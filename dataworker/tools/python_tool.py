"""``execute_python``: run model-written Python in the sandbox over run artifacts.

Trust split (details in ``docs/sandbox.md``):

* The model supplies code and, per input name, an *artifact id*. Trusted code here resolves each
  id in the run's artifact store (it must belong to this run), checks size, and hands the
  sandbox an ``ArtifactRef``. The model never supplies a path.
* The sandbox returns files. Trusted code here validates and converts them: Parquet is re-read
  with polars and stored as a new artifact (id, schema, row count, preview); JSON is returned
  inline when small; PNG is validated and stored as a file blob. The agent only sees summaries.
* Code and program output are redacted in events; the model sees a compact, capped result.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import struct
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from dataworker.context.compaction import Observation, compact_table, compact_text, elide_middle
from dataworker.execution.artifacts import (
    ArtifactRef,
    ArtifactStore,
    LocalArtifactStore,
    Provenance,
)
from dataworker.sandbox.base import ErrorKind, Sandbox, SandboxLimits, SandboxResult
from dataworker.sandbox.classify import PythonFailure, check_code, gate_class
from dataworker.tools.common import fit_text, free_text
from dataworker.tools.context import RunContext
from dataworker.tools.gateway import CallHook
from dataworker.tools.registry import ToolRegistry
from dataworker.tools.results import ToolHandlerError
from dataworker.tools.spec import (
    Agent,
    CostClass,
    Phase,
    SideEffect,
    ToolCallContext,
    ToolSpec,
)

TOOL_NAME = "execute_python"
TOOLBOX = "python"
# Computing on data is for the execute phase and for the verifier's independent recomputation.
PHASES = frozenset({Phase.EXECUTE, Phase.VERIFY})
AGENTS = frozenset({Agent.INVESTIGATOR, Agent.VERIFIER})

MAX_CODE_CHARS = 8_000
MAX_INPUTS = 8
DEFAULT_MAX_CALLS = 10
PYTHON_EXECUTOR_VERSION = "python-tool-1"

MAX_INPUT_ROWS = 500_000
MAX_INPUT_BYTES = 200 * 1024 * 1024
MAX_OUTPUT_ROWS = 100_000
MAX_OUTPUT_COLUMNS = 200
MAX_JSON_BYTES = 256 * 1024
MAX_PNG_BYTES = 5 * 1024 * 1024
INLINE_JSON_CHARS = 1_500
PREVIEW_ROWS = 5
PREVIEW_COLUMNS = 30
MODEL_STDOUT_CHARS = 2_000
MODEL_STDERR_CHARS = 1_200
OUTPUT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(parquet|json|png)$")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

InputName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
ArtifactId = Annotated[str, StringConstraints(pattern=r"^art-[a-f0-9]{20}$")]

DESCRIPTION = (
    "Run Python (polars) on artifacts from earlier queries, for statistics and transformations "
    "SQL cannot do. In your code: `inputs['name']` is a polars DataFrame of the artifact mapped "
    "to that name; `pl` is polars. Write results with save_table('name', df) (new artifact), "
    "save_json('name', obj) or a PNG at outputs/name.png. Use print() for small findings. No "
    "network, no files except these, limited time and memory; each call starts fresh. Inputs "
    "must be bounded (aggregated or sampled) artifacts. You get stdout, errors and a summary "
    "of each output, never the full data."
)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecutePythonArgs(_Args):
    code: str = Field(
        min_length=1,
        max_length=MAX_CODE_CHARS,
        description="Python source. Use inputs['name'] for data, save_table/save_json to output.",
    )
    inputs: dict[InputName, ArtifactId] = Field(
        default_factory=dict,
        max_length=MAX_INPUTS,
        description="Map of input name to artifact_id (from execute_sql, sample_table or an "
        "earlier execute_python in this run). The name is how your code reads it.",
    )
    purpose: str = free_text(
        300, "One sentence: what this computation answers (kept in the audit log)", min_length=5
    )


class ColumnType(BaseModel):
    name: str
    dtype: str


class PythonOutput(BaseModel):
    name: str
    kind: Literal["table", "json", "image"]
    artifact_id: str | None = None
    row_count: int | None = None
    columns: list[ColumnType] = Field(default_factory=list)
    head: list[list[Any]] = Field(default_factory=list)
    size_bytes: int = 0
    truncated: bool = False
    value: Any = None  # small JSON outputs inline
    note: str | None = None


class ExecutePythonResult(BaseModel):
    stdout: str
    stderr: str
    stdout_truncated: bool
    duration_s: float
    outputs: list[PythonOutput]
    artifact_ids: list[str]
    skipped: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# -- events ----------------------------------------------------------------------------------

_SYSTEM_AUTHORED = {
    "python_timeout",
    "python_oom",
    "python_output_too_large",
    "python_policy_violation",
    "python_cancelled",
    "python_import_not_allowed",
    "sandbox_unavailable",
    "input_too_large",
    "not_found",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def redact_python_event(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Event-log view: code and program output become length + digest; everything else is
    whitelisted, so unexpected fields (a cut preview that contains stdout) never get through."""
    out: dict[str, Any] = {}
    if kind == "args":
        code = payload.get("code")
        if isinstance(code, str):
            out.update(code_chars=len(code), code_sha256=_sha(code))
        purpose = payload.get("purpose")
        if isinstance(purpose, str):
            out["purpose"] = purpose[:300]
        inputs = payload.get("inputs")
        if isinstance(inputs, dict) and len(inputs) <= MAX_INPUTS:
            out["inputs"] = {str(k)[:40]: str(v)[:40] for k, v in inputs.items()}
        return out
    if kind == "data":
        for key in ("duration_s", "artifact_ids", "skipped", "truncated", "note"):
            if key in payload:
                out[key] = payload[key]
        for stream in ("stdout", "stderr"):
            text = payload.get(stream)
            if isinstance(text, str):
                out[f"{stream}_chars"] = len(text)
                out[f"{stream}_sha256"] = _sha(text)
        outputs = payload.get("outputs")
        if isinstance(outputs, list):
            out["outputs"] = [
                {
                    k: o.get(k)
                    for k in ("name", "kind", "artifact_id", "row_count", "size_bytes", "truncated")
                }
                | {"columns": [c.get("name") for c in o.get("columns", []) if isinstance(c, dict)]}
                for o in outputs
                if isinstance(o, dict)
            ]
        return out
    # error
    for key in ("tool", "call_id", "code", "retryable", "repairable", "ok"):
        if key in payload:
            out[key] = payload[key]
    for key in ("message", "hint"):
        text = payload.get(key)
        if not isinstance(text, str):
            continue
        if payload.get("code") == "python_error":  # stderr: may quote the model's code
            out[f"{key}_chars"] = len(text)
            out[f"{key}_sha256"] = _sha(text)
        else:
            out[key] = text[:300]
    return out


def python_call_budget(max_calls: int = DEFAULT_MAX_CALLS) -> CallHook:
    """Gateway hook: refuse more than ``max_calls`` ``execute_python`` calls per run."""

    def hook(spec: ToolSpec, args: BaseModel, ctx: RunContext) -> str | None:
        if spec.name == TOOL_NAME and ctx.calls_by_tool[TOOL_NAME] >= max_calls:
            return f"the budget of {max_calls} execute_python calls for this run is used up"
        return None

    return hook


def python_observation(data: Mapping[str, Any]) -> Observation:
    """Compact stand-in for an ``execute_python`` result, for the context builder's history."""
    ids = tuple(data.get("artifact_ids") or ())
    stdout = elide_middle(str(data.get("stdout") or "").strip(), 300)
    tables = [o for o in data.get("outputs", []) if o.get("kind") == "table"]
    if not tables:
        text = stdout or "(no output)"
        return compact_text(text, tool=TOOL_NAME, artifact_ids=ids, max_chars=300)
    first = tables[0]
    obs = compact_table(
        [c["name"] for c in first.get("columns", [])],
        first.get("head", []),
        tool=TOOL_NAME,
        artifact_ids=ids,
        total_rows=first.get("row_count"),
    )
    return dataclasses.replace(obs, text=stdout or None)


# -- registration ----------------------------------------------------------------------------


class _Converter:
    """Trusted conversion of sandbox output files into artifacts and summaries."""

    def __init__(
        self,
        store: ArtifactStore,
        blob_dir: Path | None,
        max_output_rows: int,
    ) -> None:
        self.store, self.blob_dir, self.max_output_rows = store, blob_dir, max_output_rows

    def convert(
        self, files: Mapping[str, Path], *, code: str, input_ids: list[str], ctx: ToolCallContext
    ) -> tuple[list[PythonOutput], list[str]]:
        outputs: list[PythonOutput] = []
        skipped: list[str] = []
        for name, path in sorted(files.items()):
            if not OUTPUT_NAME.fullmatch(name):
                skipped.append(f"{name[:70]}: unsupported file, use .parquet, .json or .png")
                continue
            stem, ext = name.rsplit(".", 1)
            try:
                if ext == "parquet":
                    outputs.append(self._table(stem, path, code, input_ids, ctx))
                elif ext == "json":
                    outputs.append(self._json(stem, path))
                else:
                    outputs.append(self._png(stem, path))
            except _Skip as why:
                skipped.append(f"{name}: {why}")
        return outputs, skipped

    def _table(
        self, stem: str, path: Path, code: str, input_ids: list[str], ctx: ToolCallContext
    ) -> PythonOutput:
        try:
            df = pl.read_parquet(path)
        except Exception:
            raise _Skip("not a readable Parquet file") from None
        if df.width == 0 or df.width > MAX_OUTPUT_COLUMNS:
            raise _Skip(f"needs 1-{MAX_OUTPUT_COLUMNS} columns")
        truncated = df.height > self.max_output_rows
        if truncated:
            df = df.head(self.max_output_rows)
        prov = Provenance(
            normalized_sql=f"-- execute_python output '{stem}' (code sha256 {_sha(code)[:16]})",
            original_sql_sha256=_sha(code),
            connector_kind="sandbox",
            dialect="python",
            tables=input_ids,
            columns=df.columns,
            started_at=datetime.now(UTC).isoformat(),
            elapsed_ms=0,
            row_count=df.height,
            row_cap=self.max_output_rows,
            truncated=truncated,
            limit_enforced=None,
            executor_version=PYTHON_EXECUTOR_VERSION,
            query_id=f"{ctx.run_id}-{ctx.call_id}-{stem}",
        )
        ref = self.store.put(df, prov)
        return PythonOutput(
            name=stem,
            kind="table",
            artifact_id=ref.artifact_id,
            row_count=df.height,
            columns=[ColumnType(name=n, dtype=str(t)) for n, t in df.schema.items()][
                :PREVIEW_COLUMNS
            ],
            head=[
                [_clip(v) for v in row[:PREVIEW_COLUMNS]] for row in df.head(PREVIEW_ROWS).rows()
            ],
            size_bytes=ref.size_bytes,
            truncated=truncated,
            note=(
                f"cut to the first {self.max_output_rows} rows; aggregate to get everything"
                if truncated
                else None
            ),
        )

    def _json(self, stem: str, path: Path) -> PythonOutput:
        raw = path.read_bytes()
        if len(raw) > MAX_JSON_BYTES:
            raise _Skip(f"JSON larger than {MAX_JSON_BYTES} bytes")
        try:
            value = json.loads(raw)
        except ValueError:
            raise _Skip("not valid JSON") from None
        blob = self._blob(raw, "json")
        text = json.dumps(value, default=str)
        inline = len(text) <= INLINE_JSON_CHARS
        return PythonOutput(
            name=stem,
            kind="json",
            artifact_id=blob,
            size_bytes=len(raw),
            value=value if inline else None,
            note=None if inline else f"{len(text)} characters, too large to show inline",
        )

    def _png(self, stem: str, path: Path) -> PythonOutput:
        raw = path.read_bytes()
        if len(raw) > MAX_PNG_BYTES:
            raise _Skip(f"image larger than {MAX_PNG_BYTES} bytes")
        if len(raw) < 33 or not raw.startswith(PNG_MAGIC) or raw[12:16] != b"IHDR":
            raise _Skip("not a PNG image")
        if self.blob_dir is None:
            raise _Skip("images cannot be stored: no blob directory is configured")
        width, height = struct.unpack(">II", raw[16:24])
        return PythonOutput(
            name=stem,
            kind="image",
            artifact_id=self._blob(raw, "png"),
            size_bytes=len(raw),
            note=f"PNG {width}x{height}",
        )

    def _blob(self, raw: bytes, ext: str) -> str | None:
        if self.blob_dir is None:
            return None
        blob_id = "file-" + hashlib.sha256(raw).hexdigest()[:20]
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        target = self.blob_dir / f"{blob_id}.{ext}"
        if not target.exists():
            fd, tmp = tempfile.mkstemp(dir=self.blob_dir, suffix=".tmp")
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, target)
        return blob_id


class _Skip(Exception):
    pass


def _clip(v: Any, n: int = 60) -> Any:
    if v is None or isinstance(v, bool | int | float):
        return v
    text = str(v)
    return text if len(text) <= n else text[: n - 1] + "…"


_ERROR_CODES: dict[ErrorKind, tuple[str, bool, bool, str]] = {
    # kind -> (code, retryable, repairable, hint)
    ErrorKind.TIMEOUT: (
        "python_timeout",
        False,
        True,
        "Do less work: aggregate or sample first, avoid row-by-row Python, use polars expressions.",
    ),
    ErrorKind.OOM: (
        "python_oom",
        False,
        True,
        "Use fewer rows or columns: aggregate in SQL first, select needed columns, avoid copies.",
    ),
    ErrorKind.OUTPUT_TOO_LARGE: (
        "python_output_too_large",
        False,
        True,
        "Print less and write fewer or smaller files; aggregate before saving.",
    ),
    ErrorKind.POLICY_VIOLATION: (
        "python_policy_violation",
        False,
        True,
        "Only use polars and the standard library on the provided inputs. No network, shell, "
        "subprocesses or files outside save_table/save_json/outputs/.",
    ),
    ErrorKind.CANCELLED: (
        "python_cancelled",
        False,
        False,
        "This investigation was cancelled. Stop and give your final answer.",
    ),
    ErrorKind.BACKEND_UNAVAILABLE: (
        "sandbox_unavailable",
        True,
        False,
        "The code sandbox is not available right now.",
    ),
}


def _failure_reason(result: SandboxResult) -> str:
    """Why a run failed, never empty: the traceback, else what the sandbox said, else stdout."""
    stderr = elide_middle(result.stderr.strip(), MODEL_STDERR_CHARS)
    if stderr:
        return stderr
    reason = "sandbox returned no error output"
    detail = (result.error_message or "").strip()[:200]
    if detail:
        reason += f" ({detail})"
    stdout = elide_middle(result.stdout.strip(), 300)
    if stdout:
        reason += f"; last stdout: {stdout}"
    return reason + ". Print intermediate values and simplify the code."


def _gate(code: str) -> None:
    """Raise the tool error for code the AST gate refuses (see ``sandbox/classify.py``)."""
    violations = check_code(code)
    worst = gate_class(violations)
    if worst is None:
        return
    detail = "; ".join(v.detail for v in violations if v.failure is worst)[:300]
    if worst is PythonFailure.SYNTAX_ERROR:
        raise ToolHandlerError(
            "python_error",
            f"Your code failed. {detail}",
            repairable=True,
            hint="Fix the error and call again; each call starts from scratch.",
        )
    code_name, _, repairable, hint = _ERROR_CODES[ErrorKind.POLICY_VIOLATION]
    if worst is PythonFailure.IMPORT_NOT_ALLOWED:
        raise ToolHandlerError(
            "python_import_not_allowed",
            f"The code was not run: {detail} (module not available).",
            repairable=True,
            hint="Use polars (`pl`) and the standard library only.",
        )
    raise ToolHandlerError(
        code_name, f"The code was not run: {detail}.", repairable=repairable, hint=hint
    )


def register_python_tools(
    registry: ToolRegistry,
    store: ArtifactStore,
    sandbox: Sandbox,
    *,
    blob_dir: str | Path | None = None,
    limits: SandboxLimits | None = None,
    max_input_rows: int = MAX_INPUT_ROWS,
    max_output_rows: int = MAX_OUTPUT_ROWS,
    ast_gate: bool = False,
) -> None:
    """Register ``execute_python``. ``store`` is the run's artifact store (the one the SQL tools
    write to). Pass a ``blob_dir`` to keep JSON and PNG outputs; without it they are summarised
    but not persisted (PNGs are then skipped). Add ``python_call_budget`` to the gateway hooks.
    ``ast_gate`` (``PIPELINE_PYTHON_REPAIR``) statically checks the code before any run and
    refuses a forbidden module, call or introspection without starting the sandbox."""
    run_limits = limits or SandboxLimits()
    converter = _Converter(store, Path(blob_dir) if blob_dir else None, max_output_rows)

    def not_found(artifact_id: str) -> ToolHandlerError:
        return ToolHandlerError(
            "not_found",
            f"Artifact '{artifact_id}' does not exist in this run.",
            repairable=True,
            hint="Use an artifact_id returned by execute_sql, sample_table or execute_python "
            "in this run.",
        )

    def resolve(run_id: str, artifact_id: str) -> tuple[ArtifactRef, Provenance]:
        try:
            prov = store.read_provenance(artifact_id)
        except (FileNotFoundError, ValueError):
            raise not_found(artifact_id) from None
        if not prov.query_id.startswith(f"{run_id}-") or prov.parquet_sha256 is None:
            raise not_found(artifact_id)  # another run's data is not visible, same message
        if prov.row_count > max_input_rows:
            raise ToolHandlerError(
                "input_too_large",
                f"Artifact '{artifact_id}' has {prov.row_count} rows; the limit is "
                f"{max_input_rows}.",
                repairable=True,
                hint="Aggregate or sample it with SQL first, then pass the smaller artifact.",
            )
        size = 0
        if isinstance(store, LocalArtifactStore):
            try:
                size = (store.root / f"{artifact_id}.parquet").stat().st_size
            except OSError:
                raise not_found(artifact_id) from None
        if size > MAX_INPUT_BYTES:
            raise ToolHandlerError(
                "input_too_large",
                f"Artifact '{artifact_id}' is {size} bytes; the limit is {MAX_INPUT_BYTES}.",
                repairable=True,
                hint="Aggregate or sample it with SQL first, then pass the smaller artifact.",
            )
        return ArtifactRef(
            artifact_id=artifact_id, parquet_sha256=prov.parquet_sha256, size_bytes=size
        ), prov

    def handler(args: ExecutePythonArgs, ctx: ToolCallContext) -> ExecutePythonResult:
        notes: list[str] = []
        fit_text(args.purpose, 300, "purpose", notes)
        if ast_gate:
            _gate(args.code)
        refs = {name: resolve(ctx.run_id, aid)[0] for name, aid in args.inputs.items()}
        limits_now = run_limits.model_copy(
            update={"timeout_s": min(run_limits.timeout_s, ctx.timeout_s)}
        )
        try:
            result = sandbox.run(args.code, refs, limits_now)
        except FileNotFoundError as exc:
            raise ToolHandlerError("not_found", "An input artifact is missing.") from exc
        except ValueError as exc:
            raise ToolHandlerError(
                "invalid_arguments",
                f"The sandbox rejected the request: {exc}"[:300],
                repairable=True,
            ) from exc
        with result:
            if not result.ok:
                kind = result.error_kind or ErrorKind.RUNTIME_ERROR
                if kind is ErrorKind.RUNTIME_ERROR:
                    raise ToolHandlerError(
                        "python_error",
                        f"Your code failed (runtime_error). {_failure_reason(result)}",
                        repairable=True,
                        hint="Fix the error and call again; each call starts from scratch.",
                    )
                code, retryable, repairable, hint = _ERROR_CODES[kind]
                detail = result.error_message[:200]
                raise ToolHandlerError(
                    code,
                    f"The code was stopped ({kind.value}){': ' + detail if detail else ''}.",
                    retryable=retryable,
                    repairable=repairable,
                    hint=hint,
                )
            outputs, skipped = converter.convert(
                result.outputs, code=args.code, input_ids=sorted(args.inputs.values()), ctx=ctx
            )
            stdout = elide_middle(result.stdout.strip(), MODEL_STDOUT_CHARS)
            stderr = elide_middle(result.stderr.strip(), MODEL_STDERR_CHARS)
            return ExecutePythonResult(
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=result.stdout_truncated
                or len(stdout) < len(result.stdout.strip()),
                duration_s=round(result.duration_s, 3),
                outputs=outputs,
                artifact_ids=[o.artifact_id for o in outputs if o.artifact_id],
                skipped=skipped,
                notes=notes,
            )

    def rows(result: ExecutePythonResult) -> int:
        return sum(o.row_count or 0 for o in result.outputs if o.kind == "table")

    registry.register(
        ToolSpec(
            name=TOOL_NAME,
            description=DESCRIPTION,
            args_model=ExecutePythonArgs,
            result_model=ExecutePythonResult,
            handler=handler,
            side_effect=SideEffect.STATE_WRITE,  # writes new artifacts
            phases=PHASES,
            agents=AGENTS,
            cost=CostClass.EXPENSIVE,
            timeout_s=run_limits.timeout_s + 5,
            idempotent=False,
            toolbox=TOOLBOX,
            rows_of=rows,
            redact_event=redact_python_event,
        )
    )
