# DataWorker

DataWorker turns a question into a Spark SQL analysis and a report you can audit. It resolves ambiguous metrics, plans the work, executes read-only queries and checks the findings against stored results. Each report includes the SQL that ran, the assumptions behind it and references to the evidence.

**[Evaluation](#evaluation) · [Try the demo](#try-the-demo) · [Architecture](#architecture) · [Run a live analysis](#run-a-live-analysis) · [Documentation](docs/index.md)**

## Evaluation

**93.8% execution accuracy on Olist**, up **6.2 percentage points** over a single-prompt Text-to-SQL baseline. Each solver ran three trials on the same 43 questions under identical scoring rules.

| Solver | Correct | Accuracy | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|---:|
| **DataWorker pipeline** | **121 / 129** | **93.8%** | 95.3% | 93.0% | 93.0% |
| Single-prompt baseline | 113 / 129 | 87.6% | 86.1% | 86.1% | 90.7% |

[PR #48](https://github.com/lhldanh/Autonomous-DA/pull/48) reports this comparison. The [evaluation notes](docs/eval.md#reported-results) distinguish it from earlier runs and document the scoring changes.

The [43-task suite](docs/gold-suite.md) covers multi-table joins, window functions, cohort retention and ambiguous business metrics. The evaluator compares actual result tables with reference answers, respecting numeric tolerances, ordering and accepted interpretations. A separate optional judge reviews report quality.

| Additional evaluation | Result |
|---|---|
| [Verification on injected errors](benchmarks/reports/fault_ablation_offline.md) | Deterministic checks detected **14 of 26** faults. Adding the report audit raised detection to **16 of 26**, with **2 false positives in 65** benign variations. |
| [Spark scan benchmark](docs/nyc-taxi.md) | On **38.3 million** NYC taxi trips, a June filter opened **1 of 12** monthly files, covering 67.9 MB of the 785.4 MB dataset. |

## Try the demo

Use Python 3.12 with uv and Node.js 22.12+ (22.x) or 24+. The local demo runs the pipeline with SQLite and a scripted model, so it needs no API key, Java or database server.

```bash
uv sync --frozen --all-groups
npm --prefix web ci
npm --prefix web run build
uv run python -m dataworker.api --demo-fake
```

Open [the console](http://127.0.0.1:7860) and ask **“What was the total revenue in 2017?”** Choose a definition, follow the trace and inspect the SQL in the report.

Why ask for a definition? In the [Olist reference task](benchmarks/olist/tasks/t12_total_revenue_2017.json), delivered orders placed in 2017 total **BRL 5,962,902.01** in merchandise alone and **BRL 6,921,535.24** including freight. Both queries can run successfully. The definition determines which result answers the question.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> C[Resolve metrics]
    C --> P[Plan]
    P --> X[Execute]
    X --> V{Verify}
    V -->|Retry step| X
    V -->|Revise plan| P
    V -->|Pass| R[Report]
    X --> S[Spark SQL]
    S --> A[(Parquet evidence)]
    A --> V
    A --> R
```

- **Planning.** LangGraph manages checkpoints, clarification and retry budgets. The planner produces a validated set of hypotheses and dependent steps.
- **Execution.** Steps run sequentially by default. Optional ReAct investigators explore independent hypotheses in parallel, with per-agent tool permissions and budgets.
- **Verification.** Rules check query results and reported figures. An optional critic reviews the evidence, and a verifier can recompute a claim in an isolated context.
- **Traceability.** PostgreSQL stores run events and plan revisions. Parquet artifacts retain query results with provenance. The React console streams progress and exposes the evidence behind each finding.

[Core agent and configuration](docs/core-agent.md) · [Data flow](docs/architecture.md) · [Verification](docs/verification.md) · [Run traces](docs/observability.md)

## Run a live analysis

Install Java 17 and Docker Compose. Put the [Olist CSV files](docs/olist.md) in `data/olist/`. Copy `.env.example` to `.env` and set `LLM_MODEL` and `LLM_API_KEY`. For an OpenAI-compatible endpoint, also set `LLM_BASE_URL`.

```bash
uv sync --frozen --all-groups --extra spark --extra llm
docker compose -f infra/compose.yaml up -d --wait postgres
uv run --no-sync alembic upgrade head
uv run --no-sync python -m dataworker.catalog.olist_loader --data-dir data/olist
uv run --no-sync python -m dataworker.cli run \
  "Which product categories had the highest revenue in 2017?" --yes --trace
```

To investigate several hypotheses in parallel, add `--fanout`. To recompute findings and generate a concise answer, add `--verifier-agent --synthesis`. See the [CLI guide](docs/pipeline.md) for additional options.

### Run the Olist evaluation

With the same data and model configuration, run both solvers and compare results by task. These commands make live model calls. The seed controls task ordering.

```bash
uv run --no-sync python -m dataworker.eval --solver naive --runs 3 --seed 0 --name local_naive
uv run --no-sync python -m dataworker.eval --solver pipeline --runs 3 --seed 0 --name local_pipeline
uv run --no-sync python -m dataworker.eval compare \
  benchmarks/results/local_naive.json benchmarks/results/local_pipeline.json
```

For a quick offline check of the pipeline and the verification benchmark, run the following after installing the development dependencies.

```bash
uv run --no-sync pytest -q tests/pipeline/test_end_to_end.py tests/eval/test_fault_ablation.py
```

## License

[MIT](LICENSE). The [Olist dataset](docs/olist.md) is distributed separately under CC BY-NC-SA 4.0.
