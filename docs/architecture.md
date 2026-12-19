# Architecture

This page describes the system as documented at the time of writing, including parts that are not
wired into the default run. What is wired and what has been run on a real model is in
[status.md](status.md). Dashed edges and the "Opt-in" box in the diagram are modules that exist but are not connected to
the default pipeline.

## End-to-end data flow

```mermaid
flowchart TB
    subgraph Client
        WEB["Web console: static, SSE"]
        CLI[CLI]
        REPLAYUI[Replay viewer]
    end

    subgraph API["API (FastAPI)"]
        RUNS["/runs, /events SSE, /answer, /cancel"]
        MEMAPI["/memory review"]
        RPL["/demo replay sessions"]
    end

    WEB --> RUNS
    CLI --> PIPE
    RUNS --> PIPE
    REPLAYUI --> RPL
    RPL --> FIX[(demo/fixtures)]

    subgraph ORCH["Orchestrator (LangGraph, deterministic phases)"]
        direction LR
        UND[understand] --> CLA[clarify]
        CLA --> EXP[explore]
        EXP --> PLAN[plan]
        PLAN --> EXE[execute]
        EXE --> VER[verify]
        VER -->|retry_execute| EXE
        VER -->|replan| PLAN
        VER --> REP[report]
        REP --> REF[reflect]
    end

    PIPE["build_pipeline (default single-agent run)"] --> ORCH

    subgraph T2S["Execute step (default)"]
        LINK["schema linking, semantic layer, few-shot"] --> GEN[Text-to-SQL prompt]
        GEN --> LLM["LLM wrapper: retry, usage, timeout"]
        LLM --> REPAIR[repair loop]
        REPAIR --> GUARD["SQL guard: AST validator, deny list"]
        GUARD --> SAFE["SafeExecutor: timeout, row cap, optional cost gate"]
    end
    EXE --> T2S
    PLAN --> LLM

    SAFE --> CONN["Connector (read-only)"]
    CONN --> SPARK[Spark SQL]
    SPARK --> FILES[(Parquet / CSV)]
    SPARK --> PG[(PostgreSQL via JDBC, role analyst_ro)]
    SAFE --> ART[(Artifact store: Parquet results)]

    subgraph VERIF[Verification]
        L1[L1 deterministic checks]
        L2[L2 LLM critic]
        L3[L3 report audit]
    end
    VER --> L1
    VER -.-> L2
    REP --> L3
    L1 --> ART
    L3 --> ART

    subgraph OPT["Opt-in, not in the default pipeline"]
        FAN["Fan-out: parallel investigators"]
        INV["Investigator ReAct subgraph"]
        GW["PolicyGateway + tool registry"]
        SBX["Python sandbox"]
        Q["LLM call queue"]
        SCAN["Scan budget hook"]
        MEM["Workspace memory + MemoryManager"]
    end
    EXE -.-> FAN
    FAN -.-> INV
    INV -.-> GW
    GW -.-> SAFE
    GW -.-> SBX
    GW -.-> SCAN
    LLM -.-> Q
    PLAN -.-> MEM
    GEN -.-> MEM
    REF -.-> MEM
    MEMAPI --> MEM

    subgraph OBS["Events and state (PostgreSQL, schema app)"]
        EVT[(run events)]
        PLANDB[(plan tree)]
        AGT[(agent_run tree)]
        CKPT[(LangGraph checkpoints)]
    end
    ORCH --> EVT
    ORCH --> PLANDB
    ORCH --> CKPT
    FAN -.-> AGT
    EVT --> RUNS

    subgraph EVAL[Eval harness]
        GOLD[(gold tasks)] --> SOLVER[naive / pipeline solver]
        SOLVER --> SCORE[execution accuracy, CIs, compare]
    end
    SOLVER --> PIPE
    SOLVER --> LLM
    SOLVER --> CONN
    SCORE --> RES[(benchmarks/results)]
    EVT -->|export-fixture| FIX
```

## Components

Each entry names the code and the document with the details.

- **Connectors and Spark** (`dataworker/connectors/`): a `Connector` interface with a files
  implementation (Parquet/CSV) and a JDBC implementation, both on one Spark session. They expose a
  catalog (tables, columns, types) and run a validated query; there is no write path. Query
  timeout and cancel use Spark job groups (`spark_base.py`). See [sql-safety.md](sql-safety.md),
  [olist.md](olist.md).
- **SQL guard** (`dataworker/sql/`, `connectors/sql_guard.py`): sqlglot-based AST validation
  (single SELECT, catalog tables and columns only, no path reads) plus a function deny list.
  Layer 2 and 3 of four; the DB role is the real boundary. [sql-safety.md](sql-safety.md).
- **SafeExecutor and artifacts** (`dataworker/execution/`): validates, applies an optional EXPLAIN
  cost gate, runs with timeout and cancel, caps rows, writes the full result as a Parquet artifact
  and returns an id, a summary and a short head. The model never sees more than that.
- **LLM wrapper** (`dataworker/llm/`): one `ManagedChatModel` over an OpenAI-compatible endpoint
  with retry, timeouts, usage recording and an optional shared call queue.
  [llm-queue-and-cost.md](llm-queue-and-cost.md).
- **Orchestrator** (`dataworker/orchestrator/`): a LangGraph state machine with the phases above,
  budgets (steps, tokens, seconds, retries), cancel and a verify-to-plan/execute loop. State stays
  small; the plan, findings and results live in our own tables. [orchestrator.md](orchestrator.md),
  [pipeline.md](pipeline.md).
- **Investigators and fan-out** (`dataworker/investigator/`, `agents/`, `orchestrator/fanout.py`):
  a ReAct subgraph with a bounded tool loop and its own context, run in a thread pool per ready
  plan step with carved sub-budgets. Opt-in. [investigator.md](investigator.md),
  [agent-runs.md](agent-runs.md), [orchestrator-fanout.md](orchestrator-fanout.md).
- **Planning** (`dataworker/planning/`): hypotheses and steps in a plan tree with revisions and
  replan triggers. [planning.md](planning.md). Ambiguous metrics go through
  [clarification.md](clarification.md).
- **Text-to-SQL context** (`dataworker/text2sql/`, `context/`, `repair/`): schema linking
  (lexical v1, profile-aware v2), semantic layer of metric definitions, few-shot store, prompts, a
  repair loop that escalates to replan, and a token-budgeted context builder.
  [text2sql-context.md](text2sql-context.md), [schema-retrieval-v2.md](schema-retrieval-v2.md),
  [repair-loop.md](repair-loop.md), [context.md](context.md).
- **Verification L1-L3** (`dataworker/verification/`): L1 deterministic checks on each finding
  (empty or truncated result, time window, claimed number present, join fan-out), L2 LLM critic,
  L3 audit of the report's figures against stored results. [verification.md](verification.md).
- **Memory and Reflect** (`dataworker/memory/`): per-workspace memory where agents only propose
  and `MemoryManager` is the sole writer behind a deterministic gate; human approval by default;
  Reflect proposes candidates after a run and approved ones are quoted, untrusted, into later
  prompts. [memory.md](memory.md), [reflect.md](reflect.md).
- **Tools and PolicyGateway** (`dataworker/tools/`): typed tool specs, per-phase and per-agent
  allowlists, budgets and hooks enforced in code, below the prompt. [tools.md](tools.md),
  [stats-and-catalog.md](stats-and-catalog.md).
- **Sandbox** (`dataworker/sandbox/`): contract and backends for model-written Python; today a
  local-process backend and a fake, Docker planned. [sandbox.md](sandbox.md).
- **API and SSE** (`dataworker/api/`): run lifecycle, an SSE event stream with resume by
  `Last-Event-ID`, artifacts and agents endpoints, the `/memory` review API, rate limits and a
  replay-only mode. [api.md](api.md), [run-events.md](run-events.md).
- **Web console** (`web/`): a Vite + React + TypeScript app; the API serves its build (`web/dist`)
  at `/`. Submit, trace tree, report, charts, evidence links, memory review; `?mock=1` runs
  without a backend. [web-ui.md](web-ui.md).
- **Replay** (`dataworker/replay/`): validated recorded runs (exported by `cli export-fixture`)
  replayed with timing and guardrails; no engine is involved. [replay.md](replay.md).
- **Eval harness** (`dataworker/eval/`, `benchmarks/`): gold tasks with reference SQL, naive and
  pipeline solvers, execution accuracy, multi-run statistics, paired comparison, optional LLM judge.
  [eval.md](eval.md), [gold-suite.md](gold-suite.md).
