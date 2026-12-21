# Code execution sandbox

The agent can run Python (`execute_python`) for statistics and transformations SQL cannot do.
Model-written code is untrusted. This page is the contract, the threat model, and what each
backend does and does not protect against. Code: `dataworker/sandbox/`,
`dataworker/tools/python_tool.py`; contract tests: `tests/sandbox/contract.py`.

## Backends

| Backend | Status | Boundary? |
|---------|--------|-----------|
| `FakeSandbox` | unit tests; runs no code, replays scripted responses | n/a |
| `LocalSubprocessSandbox` | development only | **No.** Best-effort guard rails in a same-user subprocess. |
| `DockerSandbox` (ADA-102) | implemented | The real boundary: one container per run, non-root, no network, read-only root FS, all capabilities dropped, `no-new-privileges`, only staged input, metadata and output mounts, no Docker socket, PID/RAM/CPU/time limits, empty environment. |

## Docker backend

```bash
docker build -t dataworker-sandbox:latest -f infra/sandbox/Dockerfile .
uv run pytest tests/sandbox/test_docker.py     # skipped when the daemon or image is missing
```

`dataworker/sandbox/docker.py` starts one container per run with `--network none --read-only
--cap-drop ALL --security-opt no-new-privileges --pids-limit 64 --memory N --memory-swap N`, the
caller's non-root uid, `env -i` as the entrypoint and exactly three bind mounts: `meta` (code and
config) and `inputs` (staged Parquet), both read-only, and `outputs`. The container is killed on
timeout, stdout/stderr flooding or oversize outputs; `OOMKilled` maps to `oom`; it is removed in
every case. A missing daemon or image is `backend_unavailable` with the build command in the
message. It passes the shared contract suite and `tests/sandbox/test_docker.py` adds checks that
run plain Python in the container without the runner's in-process hooks: no network, read-only
root, no Docker socket or host paths, no capabilities, fork bomb stopped by the PID cap, memory
bomb killed by the cgroup. Set `SANDBOX_BACKEND=docker` to enable the backend for `execute_python` in the CLI or API.

## The `Sandbox` interface

```python
class Sandbox(Protocol):
    def run(self, code: str, inputs: Mapping[str, ArtifactRef], limits: SandboxLimits) -> SandboxResult
```

* `inputs`: input name (`[a-z][a-z0-9_]{0,39}`) to an `ArtifactRef`. Backends stage the artifact's
  Parquet read-only. Callers are trusted application code; the model never supplies a path.
* `SandboxLimits`: `timeout_s` (wall clock), `cpu_s`, `memory_mb`, `max_output_bytes`,
  `max_output_files`, `max_stdout_bytes`, `max_stderr_bytes`, `max_open_files`. `network` is always
  `False` and `env` always empty; the model rejects anything else.
* `SandboxResult`: `status` (`ok`/`error`), `stdout`/`stderr` (capped, with a truncation note),
  `outputs` (`name -> Path`, only on success), `duration_s`, `resource_usage`, `error_kind`,
  `error_message`. Use it as a context manager: `close()` deletes the output files.
* `error_kind`: `timeout`, `oom`, `output_too_large`, `policy_violation`, `runtime_error`,
  `backend_unavailable`. Failures of the code or the limits are results, not exceptions. A bad
  input name or oversize code raises `ValueError`, an unknown artifact `FileNotFoundError` (bugs in
  the trusted caller).
* Stateless: every run starts from a fresh directory and process.

### Contract test suite

`tests/sandbox/contract.py` defines `SandboxContract`. A backend passes by subclassing it in a
`test_*.py` (see `tests/sandbox/test_local.py`) and implementing `make_sandbox(store)`. It checks:
the happy path and cleanup, read-only inputs, runtime errors, timeout (busy loop and sleep), memory
limit, output file count and byte caps, stdout/stderr caps, stdout flooding, no network (a socket
connect to a listening host socket and DNS both fail), no environment secrets, no reads outside the
input/output dirs (open, pathlib, polars, `/etc/passwd`, traversal, `listdir`), no writes outside
the output dir (absolute, traversal, polars, cwd, mkdir, symlink), process-tree kill (a forked
child must not survive), and isolation between repeated runs. A check a platform cannot perform is
listed in `skip_reasons` with a reason and shows up as a skipped test. On macOS the local backend
runs all of them.

## The `execute_python` data contract

Inside the code (the prelude):

| Name | Meaning |
|------|---------|
| `inputs['name']` | polars `DataFrame` read from the input artifact's Parquet; read-only (the file is not writable). `inputs.keys()` lists names. |
| `pl` | polars, already imported |
| `save_table(name, df)` | writes `outputs/<name>.parquet` |
| `save_json(name, obj)` | writes `outputs/<name>.json` |
| `OUTPUT_DIR` | `"outputs"`; write `outputs/<name>.png` yourself for images |
| `scratch/` | scratch directory, deleted after the run |

Only `outputs/` is kept: flat files named `[A-Za-z0-9][A-Za-z0-9_-]*.(parquet|json|png)`. Anything
else is skipped with a note. No network, no environment, no other files, no subprocesses.

Tool call: `execute_python(code, inputs: {name: artifact_id}, purpose)`. `code` is at most 8,000
characters, at most 8 inputs. Artifact ids are validated against `art-<20 hex>`.

Trusted code (`python_tool.py`) then:

1. Resolves each id in the run's artifact store. The artifact must belong to the run (its
   provenance `query_id` starts with `<run_id>-`); an unknown id and another run's id give the same
   `not_found`. Inputs over 500,000 rows or 200 MiB are refused with advice to aggregate first.
2. Runs the sandbox, mapping failures to tool errors: `python_error` (traceback tail, repairable),
   `python_timeout`, `python_oom`, `python_output_too_large`, `python_policy_violation`,
   `sandbox_unavailable` (retryable).
3. Converts outputs. Parquet is re-read with polars and stored through the artifact store as a new
   artifact (`art-...`, provenance dialect `python`, `tables` = the input ids, the code's digest);
   over 100,000 rows it is cut and flagged `truncated`. JSON up to 256 KiB is kept as a blob
   (`file-...`) and inlined when under 1,500 characters. A PNG is validated (magic and header) and
   kept as a blob when a `blob_dir` is configured. Invalid files are skipped, not fatal.
4. Returns to the model: capped `stdout`/`stderr` (middle elided), and per output the name, kind,
   artifact id, row count, schema, first 5 rows and a note. Never the full data.

Policy (`PolicyGateway`): allowed for the `investigator` and `verifier` agents in the `execute` and
`verify` phases only (not explore or plan: explore with SQL first). `python_call_budget(n)` is a
gateway hook limiting calls per run (default 10); pass it in `PolicyGateway(..., hooks=[...])`.
Output rows count against the run's row budget. The result observation for history compaction is
`python_observation(result.data)`.

Events: the `tool_call` event stores the code only as `code_chars` and `code_sha256`; the
`tool_result` event stores stdout/stderr only as length and digest and omits previews and inline
JSON; a `python_error` event drops the message (a traceback can quote the code). The redaction is
a `ToolSpec.redact_event` hook applied by the gateway, which stores a placeholder if it fails.
The `EventSink`'s secret redaction still runs on top.

## Threat model

Assume the model, steered by prompt injection from data it read, writes hostile code. Assets:
credentials and files on the host, other runs' data, the network, host availability.

### `LocalSubprocessSandbox`: NOT isolation

It refuses to start unless `DW_ALLOW_UNSAFE_LOCAL_SANDBOX=1`. What it does: a child
`python -I` with an empty environment, its own process group (killed as a whole), a temp working
dir deleted afterwards, rlimits (CPU, open files, file size, core; no address-space limit, which breaks polars),
a parent-side watchdog (wall clock, resident memory, output size, stream floods), and in the child
an audit hook that blocks network calls, subprocess/exec/system/kill, `ctypes`, symlinks, opens and
directory operations outside the staged directories, plus wrappers that apply the same path rules
to polars' native readers and writers. The import guard decides by who asks: a library in
site-packages (numpy and scipy import `ctypes` while loading) may, code from the model never may,
whether it uses `import`, `__import__`, `importlib.import_module`, an alias or a stdlib helper.
Any violation fails the run, even if the code caught the
exception.

It does NOT protect against:

* A determined attacker. Same OS user, same kernel, same file system. Audit hooks and patched
  functions can be bypassed through interpreter internals, `__import__` games before the hook
  runs, native extensions, polars features it does not know to guard, `/proc` tricks, or file
  descriptors inherited or opened by trusted code. Treat every check as a tripwire, not a wall.
* Reading what the interpreter's own roots contain (the Python prefix, site-packages, system
  time-zone data), and anything reachable through a native library that opens files itself.
* A fork bomb beyond the small fork budget on platforms without per-user process limits; memory is
  capped only by polling resident size (no address-space rlimit), so a fast allocation can
  overshoot before it is killed; only the main process's memory is measured, not forked
  children's.
* CPU or disk abuse below the limits, or a covert channel through timing.
* Kernel or interpreter vulnerabilities.
* Another user on the machine: the temp directory is mode 0700, nothing more.

Use it only on a machine you trust, with data you could show to the model anyway. The environment
is scrubbed so API keys are not inherited, but a hostile process running as you can still read
`~/.aws` or `.env` through any bypass.

### What stays true for every backend

* The model only ever supplies code and artifact ids. Trusted code resolves ids, stages files and
  converts outputs; sandbox output is untrusted input to that conversion (a malicious Parquet file
  is parsed by polars in the app process, so a parser bug there is in scope for the Docker
  backend's design, which should convert outputs in a second sandboxed step or a restricted reader).
* No credentials are put in the sandbox environment, and inputs are bounded aggregates or samples.
* Output volume is bounded before it reaches the model, the artifact store or the event log.

## Enabling it in the API

`SANDBOX_BACKEND=docker` (default `none`) gives every run a `DockerSandbox` over the configured
artifact store; `SANDBOX_IMAGE` overrides `dataworker-sandbox:latest`. The CLI reads the same two variables. With `none`,
`execute_python` is not registered, so no agent is offered it. The Docker backend needs the host's Docker daemon, so run
the API on the host (not inside the Compose `api` container, which has no Docker socket by design).

## Python repair loop (`PIPELINE_PYTHON_REPAIR`, default off)

Off: nothing changes (no AST gate, no repair, same errors as before). On, `execute_python` and the
statistics tools get a bounded repair path. Code: `dataworker/sandbox/classify.py` (classes and the
AST gate), `dataworker/repair/python_repair.py` (the loop), wiring in `pipeline/fanout_wiring.py`
and `pipeline/verifier_wiring.py`. Settings: `PIPELINE_PYTHON_REPAIR=1`,
`PIPELINE_PYTHON_REPAIR_MAX_ATTEMPTS` (default 2).

**Where it runs.** `enable_python_repair(gateway, repairer)` returns a copy of the gateway whose
`call` re-runs a failed `execute_python` or stats call with a corrected one. Every attempt is a
real gateway call: allowlist, argument schema, per-tool and per-run call budgets, the cancel and
scan hooks, `tool_call`/`tool_result` events, and it is charged to the run. The investigator (or
verifier) receives only the final outcome: the successful result (with a `repair_note`) or the
last error (hint adds how many attempts failed). The repair model comes from the pipeline's model
factory (caller `investigator.python_repair`), so its calls go through the LLM queue and the cost
meter's `admit`; `CostBudgetExceeded`, a model error, or the loop's own token/time budget end the
repair and return the last real error.

**Classes and strategy** (`classify_python_failure`):

| Class | Typical cause | Strategy |
|-------|---------------|----------|
| `syntax_error` | SyntaxError, IndentationError | repair: fix syntax only |
| `reference_error` | NameError, AttributeError, KeyError, missing column, unknown stats column | repair: use schema names |
| `dtype_shape` | polars SchemaError/ComputeError/ShapeError, TypeError, ValueError | repair: explicit casts |
| `import_not_allowed` | module missing or outside the allowlist (pandas) | repair: polars + stdlib |
| `output_too_large` | stdout flood, too many/large files | repair: print and save less |
| `runtime_other` | any other exception | repair: minimal fix |
| `policy_violation` | forbidden module/call/introspection (AST gate or sandbox) | **never retried** |
| `timeout` | wall or CPU limit | **never retried**; hint: aggregate or sample the input first |
| `memory_limit` | OOM | **never retried**; hint: aggregate or sample, fewer columns |
| `empty_input` | an input artifact has 0 rows | not repairable: fix the upstream query |
| `invalid_data` | stats tool rejected the data (too few rows, too many categories) | not repairable |
| `backend_unavailable`, `cancelled` | not the code's fault | not repairable |

Gateway-level rejections (bad arguments, budgets, not allowed) are not failures of the code and
are never repaired.

**What the repair model sees:** the code (or the stats tool arguments), the class and strategy, a
trimmed error (host paths replaced by `<path>`, `Masker` and secret redaction applied, quoted data
values hidden, middle elided to 1,500 characters), and the schema (column names and dtypes, never
rows) of the input artifacts of this run. It must return the whole program in one fenced block (or
the arguments as JSON; `artifact_id` is pinned to the original).

**What it cannot do:**

* Every candidate and every original program goes through the AST gate (`check_code`) before it
  is run: it refuses forbidden modules (`os`, `sys`, `subprocess`, `socket`, `pathlib`, ...), a
  module outside the allowlist (polars and a stdlib subset), `eval`/`exec`/`open`/`__import__`,
  dynamic `getattr`, dunder attribute access and relative imports. A rejected candidate is not
  run and does not become a tool call; the loop ends (`gate_rejected`). The handler runs the
  same gate again, so a program that skipped the repairer is checked too. The gate is a
  pre-filter: the sandbox backend remains the boundary.
* A candidate identical to a program already tried ends the loop (`repeated`).
* At most `max_attempts` repairs per failing call, plus whatever the per-run tool budget leaves.

**Events:** each attempt is a `tool_result` event with `node="python_repair"` and payload
`kind="repair_attempt"`, `tool`, `index`, `class`, `error_code`, `outcome` (`success`, `failed`,
`not_repairable`, `gate_rejected`, `repeated`, `no_candidate`, `budget`, `model_error`,
`refused`), `tokens` and, for the gate, `gate_class`. No code or error text is stored.
Tests: `tests/repair/test_python_repair.py`.
