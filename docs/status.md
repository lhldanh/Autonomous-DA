# Status

What exists, what the real runtimes switch on by default, and what has been seen working with a
real model. Derived from the code on `master` (December 2026); where a note and the code disagree,
the code wins. Flag tables and defaults: [core-agent.md](core-agent.md).

Columns:

- **Implemented**: code exists.
- **Default in runtimes**: the API (`dataworker/api/runtime.py`) and CLI (`dataworker/cli/runtime.py`)
  both build `PipelineConfig.from_settings` (defaults plus `PIPELINE_*` env). "off" means the
  `PipelineConfig` default is false and it runs only when `PIPELINE_<FLAG>=true` (or a CLI flag
  where one exists) is set. The sandbox is chosen by `SANDBOX_BACKEND` (default `none`).
- **Offline tests**: unit tests with fakes (`uv run pytest -m "not integration"`); the directory is named.
- **Real-LLM evidence**: [real-runs.md](real-runs.md). 41 real runs with `gpt-6-luna`: 5 + 18 on
  Olist (PostgreSQL), 14 on Olist with synthesis, 4 on NYC taxi 2023 (38.3M rows). Flags
  ("all core flags on"): `fanout`, `orchestrator_tools`, `verifier_agent`, `critic`, `plan_critique`,
  `stuck_detection`, `scratchpad`, `tool_retrieval`, Docker sandbox, CLI `python -m dataworker.cli run -y`;
  `synthesis` from batch b4; `memory`, `reflect`, `brief_memory` in b5 and b6. No eval suite was
  run on the real model with this pipeline. "No record" means nothing in the repo shows it.

## Core run

| Capability | Implemented | Default in runtimes | Offline tests | Real-LLM evidence |
|---|---|---|---|---|
| Orchestrator (LangGraph phases, budgets, cancel, resume, checkpoints) | yes | on | `tests/orchestrator`, `tests/runs`, `tests/events` | all 41 runs |
| Planning (plan tree, replan) and plan critique | yes | planning on; `plan_critique` off | `tests/planning` | all 41 runs (flag on) |
| Clarification before an ambiguous metric | yes | on (`clarification=True` in both) | `tests/clarify` | No record |
| Text-to-SQL, schema linking (BM25), repair loop | yes | on | `tests/text2sql`, `tests/repair`, `tests/retrieval` | all 41 runs |
| Hybrid retrieval (keyword + vector) | yes | off (`retrieval_mode=keyword`) | `tests/retrieval` | No record |
| SQL guard, SafeExecutor (timeout, row cap, artifacts) | yes | on | `tests/sql`, `tests/execution` | all 41 runs |
| EXPLAIN cost gate | yes | no; `build_pipeline` passes no gate | `tests/execution` | No record |
| Spark connectors: files, JDBC | yes | on | `tests/connectors`; CI `integration` job (real Spark) | Olist via JDBC, taxi via Parquet |
| LLM wrapper, call queue, price table | yes | on (`llm_max_concurrency` 4) | `tests/llm` | on; no price for `gpt-6-luna`, so no dollar cost |
| Token, step and time budgets | yes | on | `tests/orchestrator` | median 174k tokens, 173 s on Olist (b4-b6, b8) |
| Scan budget (`scan_budget_bytes`, 50 GiB) | yes | on, fan-out path | `tests/tools` | No record of bytes (no Spark byte metrics) |
| Context builder and compaction | yes | on for briefs and memory prompts | `tests/context` | all fan-out runs |

## Agents, tools, statistics

| Capability | Implemented | Default in runtimes | Offline tests | Real-LLM evidence |
|---|---|---|---|---|
| Fan-out of investigators (ReAct) | yes | off (`fanout`, CLI `--fanout`) | `tests/investigator`, `tests/orchestrator` | all 41 runs (flag on) |
| Orchestrator tools, stuck detection, scratchpad, tool retrieval | yes | off | `tests/orchestrator`, `tests/pipeline`, `tests/tools` | all 41 runs (flags on) |
| Tool registry and PolicyGateway | yes | `toolset` on, `shared_cache` on | `tests/tools` | all 41 runs |
| Statistics tools (tests, CIs, effect sizes, multiple-testing) | yes, through the gateway | with the toolset | `tests/stats` | used in the runs (planner prompt fix in b3, a 95% CI verifier defect in b5-b6); no dedicated stats evaluation |
| Data catalog and profiling | yes | profiling feeds retrieval only | `tests/catalog` | No record |
| agent_run tree, Trace tab | yes | on (filled with fan-out) | `tests/agents` | all fan-out runs |

## Verification and answer

| Capability | Implemented | Default in runtimes | Offline tests | Real-LLM evidence |
|---|---|---|---|---|
| L1 deterministic checks, L3 report audit | yes | on (`verify_step`, `verify_finding`, `verify_report`) | `tests/verification` | all 41 runs; defects fixed in b1-b3 |
| L2 LLM critic | yes | off (`critic`, CLI `--critic`) | `tests/verification` | all 41 runs (flag on) |
| Isolated verifier agent, prompt `verifier-v3` | yes | off (`verifier_agent`, CLI `--verifier-agent`) | `tests/verification/test_agent.py` | all 41 runs (flag on); real-runs.md does not record the prompt version per batch |
| Synthesis (grounded `## Answer`) | yes | off (`synthesis`, CLI `--synthesis`) | `tests/synthesis` | b4-b8, 18 runs (14 Olist, 4 taxi); the 14 Olist runs all completed |

## Sandbox, memory, observability

| Capability | Implemented | Default in runtimes | Offline tests | Real-LLM evidence |
|---|---|---|---|---|
| Python sandbox, Docker backend | yes ([sandbox.md](sandbox.md)) | off (`SANDBOX_BACKEND=none`; then `execute_python` is not offered) | `tests/sandbox` (Docker tests need the daemon and image, else skipped) | all 41 runs with `SANDBOX_BACKEND=docker` |
| Workspace memory (store, gate, review API `/memory`) | yes | off (`memory`); `/memory` mounted, inactive until `MEMORY_ADMIN_TOKEN` | `tests/memory` | b5, b6 (`memory`, `brief_memory` on); a memory veto defect found there |
| Reflect phase | yes | off (`reflect`, CLI `--reflect`) | `tests/memory` | b5, b6 |
| Observability (OpenTelemetry spans, no payloads) | yes | no-op unless `OTEL_ENABLED=1`; no exporter is wired by default | `tests/observability` | No record |
| Run events, SSE, artifacts | yes | on | `tests/api`, `tests/events` | CLI runs only; No record of a real run through the API (a defect with empty artifact lists was found and fixed) |

## Interfaces, demo, eval

| Capability | Implemented | Default in runtimes | Offline tests | Real-LLM evidence |
|---|---|---|---|---|
| HTTP API, data source upload | yes | on | `tests/api`, `tests/datasources` | No record |
| Web console | yes | served at `/` from `web/dist` (build it first) | Vitest under `web/src` (the `web` CI job), `tests/api/test_web_contract.py` | n/a |
| Replay demo, `export-fixture` | yes | separate mode, `DEMO_REPLAY_ONLY=1` | `tests/replay` | n/a (no engine); `demo/fixtures` holds two scripted samples, not real runs |
| Eval harness, gold suite v1 (43 tasks), LLM judge | yes | n/a | `tests/eval` | naive solver on the v0 set only (42 of 45, `benchmarks/results/baseline_v0.md`); no pipeline-solver result committed |

## Known gaps

- Real runs were checked by hand against direct SQL (4 spot checks: 3 equal to direct SQL, 1 differs
  because of a different population, 7,826 vs 7,661); there is no real-model benchmark of the pipeline.
- Repeats of one question gave the same numbers but not the same confidence label.
- Retrieval, linking and few-shot are Olist-specific; the taxi runs rely on its descriptions file.
- Artifacts are local files; resuming on another machine will not find them.
- Small gold sets give wide confidence intervals ([eval.md](eval.md)).
