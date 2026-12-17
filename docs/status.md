# Status

What exists, what the default run actually uses, and what has been seen working. Derived from the
code on `master` and from the design notes; where a note and the code disagree, the code wins and
the table says so. Check the commit date of this page before relying on it.

Columns:

- **Implemented**: code exists.
- **Default pipeline**: used by `build_pipeline` as configured by the real runtimes
  (`dataworker/api/runtime.py`, `dataworker/cli/runtime.py`). "opt-in" means a parameter or a
  separate entry point enables it and neither runtime does.
- **Offline tests**: covered by unit tests with fakes (`pytest -m "not integration"`), unless noted.
- **Real LLM + Spark**: seen working against a real model and Spark in a way recorded in the repo.
  "No record" means nothing in the repo shows it; it may still work.

The only real-model evidence in the repo is (a) the naive-solver baseline in
`benchmarks/results/baseline_v0.md` (real model, Spark over JDBC, 15 tasks x 3 runs) and (b) a
manual first run of the full pipeline described in [pipeline.md](pipeline.md) (the ~129 s planner
call; its date and code version are not recorded, so the rows below only credit it for the
parts that note describes). No pipeline-solver benchmark result is committed.

| Capability | Implemented | Default pipeline | Offline tests | Real LLM + Spark |
|---|---|---|---|---|
| Spark connectors, files (Parquet/CSV) | yes | yes (when a files connector is used) | integration job in CI (real Spark, no LLM) | No record |
| Spark connector, JDBC to PostgreSQL (read-only role) | yes | yes | integration job in CI | yes (baseline, Olist) |
| SQL guard (AST validator, deny list) | yes | yes, via SafeExecutor | yes | yes (the baseline ran through the connector) |
| SafeExecutor: timeout, row cap, Parquet artifacts | yes | yes | yes | yes (baseline, first manual run) |
| SafeExecutor EXPLAIN cost gate | yes | no, `cost_gate` is never passed by `build_pipeline` | yes | No record |
| LLM wrapper (retry, usage, timeout) | yes | yes | yes | yes |
| LLM call queue | yes | yes, `PipelineConfig.llm_max_concurrency` (4); `build_pipeline` routes its models through one shared queue ([llm-queue-and-cost.md](llm-queue-and-cost.md)) | yes | No record |
| Scan budget (bytes per query/run) | yes, as a PolicyGateway hook | yes for fan-out investigators (`scan_budget_bytes`, 50 GiB); not on the single-agent path | yes (fake connectors, real files) | no; Spark byte metrics not wired, so actual bytes are absent |
| Run cost/token budgets (steps, tokens, seconds, retries) | yes | yes (`BudgetConfig` in both runtimes) | yes | yes (manual run), not benchmarked |
| Orchestrator (LangGraph phases, cancel, resume) | yes | yes | yes | yes (manual run) |
| Single-agent execute: link, Text-to-SQL, repair, execute | yes | yes (the default) | yes | yes (manual run; the baseline used the naive solver, not this path) |
| Clarification flow | yes | yes in API and CLI runtimes (`clarification=True`); eval defaults to non-interactive assume | yes | partial: baseline t12 was run with the naive solver, which has no clarification |
| Planning (plan tree, replan) | yes | yes | yes | yes (manual run) |
| Schema linking v1 (BM25) | yes | yes | yes | yes (manual run) |
| Schema retrieval v2 | yes | no, runtimes build the v1 `SchemaLinker` | yes (offline recall/precision floors; numbers in [schema-retrieval-v2.md](schema-retrieval-v2.md)) | No record |
| Context builder and compaction | yes | no, used by investigator briefs and memory prompts only | yes | No record |
| Investigator (ReAct subgraph) | yes | opt-in: `PipelineConfig.fanout` ([pipeline.md](pipeline.md)); `max_sql_calls` enforced | yes (scripted model) | No record |
| Orchestrator fan-out (parallel investigators) | yes | opt-in: `build_pipeline(config=PipelineConfig(fanout=True))`, CLI `--fanout`, `PIPELINE_FANOUT` ([orchestrator-fanout.md](orchestrator-fanout.md)) | yes, end to end offline incl. budget exhaustion, cancel, failure isolation | No record |
| Shared SQL result cache (run-scoped) | yes | with fan-out (`shared_cache`) | yes (thread race tests) | No record |
| Single vs fan-out comparison | yes, `python -m dataworker.eval.compare_modes` | n/a | yes (offline, simulated latency) | No record (`--real` never run) |
| agent_run tree, `/runs/{id}/agents`, Trace tab | yes | filled with fan-out; empty for single-agent runs | yes | No record |
| Verification L1 (deterministic) | yes | yes, always | yes | No record (the manual run may predate the wiring) |
| Verification L2 (LLM critic) | yes | no, `critic=None`; neither runtime passes one | yes (scripted model) | No record |
| Verification L3 (report audit) | yes | yes, appended to the report as caveats and a claim-coverage line | yes | No record (the manual run may predate the wiring) |
| Workspace memory store, gate, manager | yes | opt-in: `PipelineConfig.memory` (Postgres store in both runtimes); off by default | yes (in-memory store); a Postgres store exists | No record |
| Memory review API (`/memory`) | yes | API: mounted, off until `MEMORY_ADMIN_TOKEN` is set | yes | No record |
| Reflect phase, memory retrieval in prompts | yes | opt-in: `PipelineConfig.reflect` / `--reflect`; off by default | yes | No record |
| Tools registry and PolicyGateway | yes | with fan-out: one `build_registry` toolset per investigator (`toolset`, per-tool call budgets) | yes | No record |
| Statistics tools, data catalog/profiling | yes | statistics tools only via the gateway; profiling feeds retrieval v2 only | yes | No record |
| Python sandbox | yes, local-process backend and fake | no, only through the `execute_python` tool | yes (contract tests; the local backend is not a security boundary) | No record |
| Sandbox Docker backend | no, planned ([sandbox.md](sandbox.md)) | no | no | no |
| Run events, checkpoints, cancel, resume | yes | yes | yes (Postgres parts in CI) | yes (manual run) |
| HTTP API and SSE | yes | yes | yes | No record of a real-model run through the API |
| Web console (static, Trace tab, charts, evidence links) | yes | served by the API at `/` | JS contract and rendering tests where present; `--demo-fake` smoke | with `--demo-fake` and `?mock=1` only |
| Replay (store, engine, guards, API) | yes | n/a (separate mode, `DEMO_REPLAY_ONLY=1`) | yes | n/a (no engine involved); two small sample fixtures in `demo/fixtures/` |
| Export of a run as a replay fixture | yes | CLI `export-fixture` | yes | No record |
| Eval harness: gold set, naive and pipeline solvers, statistics, compare | yes | n/a | yes | naive solver: yes, v0 set only (93.3%, 42/45); pipeline solver: no committed result |
| Gold suite v1 (43 tasks) | yes | n/a | yes (cross-checks are integration/olist) | No committed baseline on the 43 tasks |
| LLM judge for report quality | yes, off by default | n/a | yes | No record |

## In progress

Other branches are adding code under `dataworker/tools/` and `dataworker/verification/` while this
page is written. Those two areas are described only as documented at `master`; anything they add is
**in progress** and not reflected above.

## Known gaps worth knowing before you rely on it

- The report is assembled deterministically from results; a model does not write narrative.
- The default path is single-agent: steps run one at a time. Fan-out, memory and reflect are opt-in
  and have only been run offline with scripted models; `verifier_agent` builds the isolated verifier
  agent (offline-tested only).
- Explore lists tables only; profiling and value probes are not part of the default run.
- Artifacts are local files; resuming on another machine will not find them.
- Retrieval, linking and few-shot are Olist-specific (descriptions, metric definitions).
- Small gold sets give wide confidence intervals; see the statistics caveats in [eval.md](eval.md).
- [verification.md](verification.md) still lists wiring the verifier into the pipeline as not done;
  [pipeline.md](pipeline.md) and the code show it is wired (L1 and L3 by default). The code is
  the source for this table.
