# Documentation map

Start with [core-agent.md](core-agent.md) (phases, agent roles, every flag and event kind in one place),
[architecture.md](architecture.md) (how the parts fit) and [status.md](status.md) (what
is really wired and measured). The project overview is the [README](../README.md).

## Overview

- [real-runs.md](real-runs.md): runs with the real model, outcomes, defects they exposed
- [core-agent.md](core-agent.md): phase diagram, one orchestrated run, agent roles, generated flag and event-kind tables
- [architecture.md](architecture.md): end-to-end data flow and component roles
- [status.md](status.md): capability table: implemented, default in the runtimes, offline tests, real-model evidence

## Run path: orchestrator, pipeline, planning

- [orchestrator.md](orchestrator.md): LangGraph state machine, phases, budgets
- [pipeline.md](pipeline.md): `build_pipeline`, the CLI, first real run, demo fixtures
- [orchestrator-fanout.md](orchestrator-fanout.md): opt-in parallel investigators
- [planning.md](planning.md): plan tree, hypotheses, steps, replanning
- [clarification.md](clarification.md): asking before guessing an ambiguous metric
- [run-events.md](run-events.md): event tables, checkpoints, cancel and resume
- [persistence.md](persistence.md): durable findings ledger and what a resume restores

## Agents and tools

- [investigator.md](investigator.md): ReAct investigator subgraph
- [agent-runs.md](agent-runs.md): agent_run tree and investigator briefs
- [tools.md](tools.md): tool registry and policy gateway
- [observability.md](observability.md): OpenTelemetry spans and local Langfuse, run page trace link
- [sandbox.md](sandbox.md): Python execution sandbox and its threat model
- [stats-and-catalog.md](stats-and-catalog.md): statistics tools and the data catalog

## Text-to-SQL, data and safety

- [text2sql-context.md](text2sql-context.md): schema linking, semantic layer, few-shot, prompts
- [schema-retrieval-v2.md](schema-retrieval-v2.md): profile-aware schema retrieval and its numbers
- [hybrid-retrieval.md](hybrid-retrieval.md): keyword + vector (RRF) retrieval for schema and memory, pgvector
- [repair-loop.md](repair-loop.md): SQL repair and escalation
- [sql-safety.md](sql-safety.md): SQL guard, SafeExecutor and the four defence layers
- [olist.md](olist.md): the Olist dataset, licence, loading into PostgreSQL
- [spark-cluster.md](spark-cluster.md): standalone Spark master and two workers in Compose, taxi runs through it
- [compose.md](compose.md): API image, Compose services, volumes, health checks
- [nyc-taxi.md](nyc-taxi.md): NYC Yellow Taxi year as a partitioned scale benchmark, scan metrics, Spark settings

## Context, verification and memory

- [context.md](context.md): context builder and compaction
- [verification.md](verification.md): L1 deterministic checks, L2 critic, L3 report audit
- [memory.md](memory.md): gated workspace memory, access rules, staleness, threat model
- [reflect.md](reflect.md): Reflect phase and memory retrieval in prompts
- [synthesis.md](synthesis.md): the grounded `## Answer` section of the report (`PIPELINE_SYNTHESIS`)

## LLM runtime and cost

- [llm-queue-and-cost.md](llm-queue-and-cost.md): LLM call queue and scan budget

## Interfaces and demo

- [api.md](api.md): HTTP API, SSE, memory review API, configuration
- [web-ui.md](web-ui.md): Vite + React run console, trace tab, charts, memory review, mock and replay modes
- [replay.md](replay.md): replay-only public demo and its guardrails
- [deploy-replay.md](deploy-replay.md): slim replay image, Hugging Face Space deploy, free-tier limits

## Evaluation

- [eval.md](eval.md): reported results, scoring rules, runner and optional LLM judge
- [gold-suite.md](gold-suite.md): the 43-task suite v1 and its coverage
